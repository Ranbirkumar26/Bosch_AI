"""Agent 2 entry point: run(state) -> dict.

    python -m agents.anomaly_detector.run --data data/processed --out data/outputs [--rebuild]
"""
import argparse
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from statistics import mean

import numpy as np
import polars as pl

from evaluation.evaluate import evaluate, evaluate_moments

from .config import SIGNALS, VERSION, Config
from .detect import add_rare_templates, alert_moments, budget_loop, fuse, prepare, robust_z, to_events
from .evidence import build_anomalies
from .wording import common_template_ids

INPUTS = ["windows_5m_rack.parquet", "logs.parquet"]
OPTIONAL = ["templates.parquet", "failure_episodes.parquet"]  # templates: to join reworded messages


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _cached(data: Path, out: Path, key: dict):
    """Step 0: reuse results if they are newer than the inputs and made with the same settings."""
    meta = out / "meta.json"
    if not meta.exists() or _read(meta) != key:
        return None
    inputs = [data / f for f in INPUTS + OPTIONAL if (data / f).exists()]
    if any(p.stat().st_mtime > meta.stat().st_mtime for p in inputs):
        return None
    return {"anomalies": _read(out / "anomalies.json"), "suppressed": _read(out / "suppressed.json"),
            "detection_decisions": _read(out / "detection_decisions.json"),
            "scorecard": _read(out / "scorecard.json")}


def _avg(runs):
    return {k: (round(mean(r[k] for r in runs if r[k] is not None), 3) if any(r[k] is not None for r in runs) else None)
            for k in runs[0]}


def _by_moment(rows, pool, episodes, split, end, cfg):
    """Main view: failure moments. Two random baselines: same number of rack alerts, and our own alerts
    shifted in time (keeps the same number of alert moments, racks and clustering)."""
    def score(ev):
        return evaluate_moments(ev, episodes, split, end)
    out = {name: score(ev) for name, ev in rows.items()}
    full = rows["full"].filter(pl.col("alert_time") >= split)
    rng = np.random.default_rng(42)
    out["random_same_count"] = _avg([score(pool[rng.choice(pool.height, size=min(full.height, pool.height),
                                                            replace=False)]) for _ in range(10)])
    span = end - split
    shifted = []
    for k in range(1, 11):
        off = timedelta(days=k * span.days / 11)
        moved = [split + (t - split + off) % span for t in full["alert_time"]]
        shifted.append(score(full.select("rack").with_columns(pl.Series("alert_time", moved))))
    out["random_time_shifted"] = _avg(shifted)
    for base in ("random_same_count", "random_time_shifted"):
        p, rp = out["full"]["precision"], out[base]["precision"]
        out[f"precision_lift_vs_{base}"] = round(p / rp, 2) if p is not None and rp else None
    return out


def _scorecard(scored, events, episodes, split, z, cfg) -> dict:
    """Every row uses the same test period and lead window. by_failure_moment is the main view."""
    end = scored["ts"].max() + timedelta(minutes=cfg.window_min)

    def score(ev):
        return evaluate(ev, episodes, split, end)

    no_rare = [s for s in SIGNALS if s != "rare_templates"]
    train = scored.filter(pl.col("ts") < split)
    naive_thr = max(train["errors"].quantile(0.995), 2)
    naive = to_events(scored.with_columns((pl.col("errors") > naive_thr).alias("flag"),
                                          pl.lit(False).alias("serious")), cfg)
    pool = scored.filter((pl.col("ts") >= split) & pl.col("z_log_total").is_not_null()).select(
        "rack", (pl.col("ts") + timedelta(minutes=cfg.window_min)).alias("alert_time"))
    card = {
        "z_hard_used": z,
        "by_failure_moment": _by_moment(
            {"full": events, "serious": events.filter(pl.col("level") == "serious"),
             "watch": events.filter(pl.col("level") == "watch"), "naive_error_count": naive},
            pool, episodes, split, end, cfg),
        "by_rack_episode": "rows below; one failure on 64 racks counts 64 times here",
        "full": score(events),
        "robust_z_no_rare_no_gate": score(to_events(fuse(scored, z, cfg, no_rare, gate=False), cfg)),
        "plus_load_spike_gate": score(to_events(fuse(scored, z, cfg, no_rare), cfg)),
        "naive_error_count": score(naive),
    }
    card["by_level"] = {lv: score(events.filter(pl.col("level") == lv)) for lv in ("serious", "watch")}
    # Random alerts, same number as ours, averaged over 10 runs.
    n = min(card["full"]["events_test"], pool.height)
    rng = np.random.default_rng(42)
    runs = [score(pool[rng.choice(pool.height, size=n, replace=False)]) for _ in range(10)]
    card["random_same_count"] = _avg(runs)
    for kind in ("any_rack", "same_rack"):
        p, rp = card["full"][f"precision_{kind}"], card["random_same_count"][f"precision_{kind}"]
        card[f"precision_lift_vs_random_{kind}"] = round(p / rp, 2) if p is not None and rp else None
    return card


def run(state: dict) -> dict:
    data = Path(state.get("data_dir", "data/processed"))
    out = Path(state.get("out_dir", "data/outputs"))
    cfg = state.get("config") or Config()
    for f in INPUTS:
        if not (data / f).exists():
            raise FileNotFoundError(f"Agent 2 needs {data / f} (from Agent 1)")
    key = {"version": VERSION, "data_dir": str(data.resolve()), "config": json.loads(json.dumps(asdict(cfg)))}
    if not state.get("rebuild"):
        cached = _cached(data, out, key)
        if cached:
            return cached
    out.mkdir(parents=True, exist_ok=True)

    w, split = prepare(pl.read_parquet(data / "windows_5m_rack.parquet"), cfg)
    logs = pl.scan_parquet(data / "logs.parquet")
    tpl = data / "templates.parquet"
    common = common_template_ids(logs, split, cfg.rare_min_train_count,
                                 pl.read_parquet(tpl).select("template_id", "template") if tpl.exists() else None)
    w = add_rare_templates(w, logs, common, cfg)
    w = robust_z(w, cfg)

    z, decisions = budget_loop(w, split, cfg)
    scored = fuse(w, z, cfg)
    events = to_events(scored, cfg)

    # Tuning diagnostics, training period only.
    warm = scored.filter((pl.col("ts") < split) & pl.col("z_log_total").is_not_null())
    if warm.height:
        share = (warm["z_max"] >= cfg.z_hard).mean()
        decisions.append(f"MAD floor check: {share:.2%} of training windows have z_max >= {cfg.z_hard:g} (aim 0.1-1%)")
    tr, te = (scored.filter(f)["rare_templates"].mean() or 0 for f in (pl.col("ts") < split, pl.col("ts") >= split))
    decisions.append(f"drift check: rare lines per window, train {tr:.3f} vs test {te:.3f}")

    test_days = max((scored["ts"].max() - split).total_seconds() / 86400, 1.0)
    test_ev = events.filter(pl.col("alert_time") >= split)
    decisions.append(f"test period: {alert_moments(test_ev, cfg) / test_days:.1f} alert moments/day, "
                     f"{test_ev.height / test_days:.1f} rack events/day")

    anomalies = build_anomalies(events, scored, data, common, z, cfg)
    suppressed = (scored.filter(pl.col("is_load_spike")).sort("z_log_total", descending=True).head(500)
                  .select("rack", pl.col("ts").dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "total", "errors",
                          pl.col("error_ratio").round(4), pl.col("z_log_total").round(2), pl.col("z_max").round(2))
                  .to_dicts())

    card = {}
    episodes = data / "failure_episodes.parquet"
    if episodes.exists():
        card = _scorecard(scored, events, pl.read_parquet(episodes), split, z, cfg)

    scored.write_parquet(out / "scores.parquet", compression="zstd")
    _write(out / "anomalies.json", anomalies)
    _write(out / "suppressed.json", suppressed)
    _write(out / "detection_decisions.json", decisions)
    _write(out / "scorecard.json", card)
    _write(out / "meta.json", key)  # written last: marks the cache as complete
    return {"anomalies": anomalies, "suppressed": suppressed, "detection_decisions": decisions, "scorecard": card}


def main():
    ap = argparse.ArgumentParser(description="Agent 2: anomaly detection")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/outputs")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--train-frac", type=float, default=0.7)
    a = ap.parse_args()
    r = run({"data_dir": a.data, "out_dir": a.out, "rebuild": a.rebuild, "config": Config(train_fraction=a.train_frac)})
    print(f"{len(r['anomalies'])} anomalies, {len(r['suppressed'])} suppressed load-spike windows -> {a.out}")
    print("\n".join(r["detection_decisions"]))
    print(json.dumps(r["scorecard"], indent=2))


if __name__ == "__main__":
    main()
