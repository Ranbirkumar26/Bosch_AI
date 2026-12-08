"""Agent 2 bridge: runs the per-rack Anomaly Detector (agents/anomaly_detector, from Harshal6516/Bosch-hackathon) on full
BGL and hands its alerts to this system in the team's Finding contract (training/common.py).
    python agents/agent2_bridge.py            # needs Agent 1's data/processed/*.parquet (see MERGE.md)
Writes
  outputs/E_bgl_rack_findings.jsonl   one Finding per alert (dataset bgl, level window, unit "<rack>|<window start>")
  outputs/E_bgl_rack_metrics.json     n, n_pos, pr_auc on the TEST period -> the Evaluator's skill weight
  outputs/E_bgl_rack_signals.json     alerts with their evidence lines, for the Correlation Agent
Unsupervised: BGL labels are read ONLY to compute the test metrics, never by the detector.
score = share of normal training windows with a lower z (same ECDF calibration as common.ecdf_scorer).
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from agents.anomaly_detector.config import Config  # noqa: E402
from agents.anomaly_detector.detect import prepare  # noqa: E402
from agents.anomaly_detector.run import run as run_agent2  # noqa: E402
from common import Finding, write_findings  # noqa: E402

DATA, A2_OUT, OUT = ROOT / "data" / "processed", ROOT / "data" / "anomaly_rack", ROOT / "outputs"
NAME = "E_bgl_rack"


def naive(ts: str) -> str:
    """'2005-06-05T06:30:00Z' -> '2005-06-05 06:30:00' (this system keeps UTC without a zone label)."""
    return ts.replace("T", " ").replace("Z", "").split("+")[0]


def main():
    r = run_agent2({"data_dir": str(DATA), "out_dir": str(A2_OUT)})
    alerts = r["anomalies"]
    cfg = Config()
    _, split = prepare(pl.read_parquet(DATA / "windows_5m_rack.parquet"), cfg)

    scores = pl.read_parquet(A2_OUT / "scores.parquet").with_columns(pl.col("ts").cast(pl.Datetime("ns", "UTC")))
    gated = pl.when(pl.col("is_load_spike")).then(0.0).otherwise(pl.col("z_max").fill_null(0.0)).fill_nan(0.0)
    normal = np.sort(scores.filter(pl.col("ts") < split).select(gated.alias("s"))["s"].to_numpy())
    calib = lambda z: float(np.searchsorted(normal, z, side="right") / len(normal))

    # evidence text for every cited line (log_id = "L-<line number in BGL.log>")
    ids = sorted({int(x[2:]) for a in alerts for x in a["evidence_log_ids"]})
    lines = (pl.scan_parquet(DATA / "logs.parquet").filter(pl.col("line_no").is_in(ids))
             .select("line_no", "ts", "node", "level", "component", "message").collect())
    text = {r_["line_no"]: r_ for r_ in lines.iter_rows(named=True)}

    findings, signals = [], []
    for a in alerts:
        nums = [int(x[2:]) for x in a["evidence_log_ids"]]
        note = f"{a['signal']} |z|={a['score']}"                      # format the Evaluator's strength() reads
        ev = [{"line": n, "text": f"{text[n]['component']} {text[n]['level']} {text[n]['message']}"[:200], "note": note}
              for n in nums if n in text]
        findings.append(Finding(
            agent=NAME, dataset="bgl", level="window", unit_id=f"{a['service']}|{naive(a['window']['start'])}",
            score=calib(a["score"]), is_anomaly=True, threshold=a["threshold"]["z_hard"], file="BGL.log",
            line_start=min(nums) if nums else None, line_end=max(nums) if nums else None,
            ts_start=naive(a["window"]["start"]), ts_end=naive(a["window"]["end"]), evidence=ev,
            model=f"robust z per rack, {a['detector_version']}, {a['level']}"))
        signals.append({"id": a["anomaly_id"], "rack": a["service"], "level": a["level"], "signal": a["signal"],
                        "start": naive(a["window"]["start"]), "end": naive(a["window"]["end"]),
                        "observed": a["observed"], "baseline": a["baseline"], "z": a["score"],
                        "blast_radius": a.get("blast_radius", []), "top_templates": [t["text"] for t in a["top_templates"]],
                        "lines": [{"file": "BGL.log", "lineStart": e["line"], "lineEnd": e["line"],
                                   "timestamp": str(text[e["line"]]["ts"].replace(tzinfo=None)),
                                   "service": text[e["line"]]["component"], "severity": text[e["line"]]["level"],
                                   "text": e["text"]} for e in ev],
                        "test_period": a["window"]["start"] >= split.strftime("%Y-%m-%dT%H:%M:%SZ")})
    OUT.mkdir(exist_ok=True)
    write_findings(NAME, findings)
    (OUT / f"{NAME}_signals.json").write_text(json.dumps(signals, default=str), encoding="utf-8")

    # test-period metrics in the Evaluator's terms: window = rack x 5 min, positive = holds a labelled alert line
    alerts_per_win = (pl.scan_parquet(DATA / "logs.parquet").filter(pl.col("parse_ok") & pl.col("is_alert"))
                      .group_by("rack", pl.col("ts").dt.truncate("5m")).len().collect())
    t = scores.filter(pl.col("ts") >= split).select("rack", "ts", gated.alias("s")) \
        .join(alerts_per_win, on=["rack", "ts"], how="left")
    y, s = t["len"].fill_null(0).to_numpy() > 0, t["s"].to_numpy()
    from sklearn.metrics import average_precision_score
    flagged = s >= cfg.z_hard
    tp = int((flagged & y).sum())
    m = {"name": NAME, "dataset": "bgl", "level": "window", "n": int(len(y)), "n_pos": int(y.sum()),
         "pr_auc": float(average_precision_score(y, s)),
         "precision": tp / max(int(flagged.sum()), 1), "recall": tp / max(int(y.sum()), 1),
         "split": f"test = from {split} (last 30% of time); threshold z >= {cfg.z_hard} chosen on training",
         "by_failure_moment": r["scorecard"].get("by_failure_moment", {}).get("full")}
    m["f1"] = 2 * m["precision"] * m["recall"] / max(m["precision"] + m["recall"], 1e-12)
    (OUT / f"{NAME}_metrics.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    base = m["n_pos"] / m["n"]
    print(f"{len(findings)} alerts ({sum(a['level'] == 'serious' for a in alerts)} serious); test PR-AUC {m['pr_auc']:.3f}, "
          f"skill {(m['pr_auc'] - base) / (1 - base):.3f}")


if __name__ == "__main__":
    main()
