"""Fair BGL comparison of the three team repos: same data (full BGL), same test period, same evaluator.

    uv run --no-project --with polars --with numpy python analysis/compare_teams.py

The other teams' BGL rules are RE-IMPLEMENTED here from their code (read, not run):
- Bosch_AI agents/log_agent.py detect(): ONE baseline for the whole file, 1-hour windows, robust z of raw error
  counts (48 previous hours), error spike / warning spike / early warning (rising 3 windows) / new error pattern.
  Each finding names one server (the node with most evidence lines) -> its rack.
  Their own run used only the first 400,000 BGL lines; here it runs on all 4.7 M so the test period is covered.
- Killerhunks logpulse/model.py LogPulseModel: learn on the training period, flag a line if its message is unseen
  (template AND 5-token family) and FATAL/ERROR, or a step on a node is slower than its learned gate
  (6 robust deviations AND >= 2 s AND >= 25% slower); plus "rate spike" lines (elevated lines in an hour above
  the learned limit). Flagged lines are grouped per rack and 5 minutes into alerts.
  Their own run used the 2,000-line sample (learn on 1,000 lines, score on 1,000).
Writes outputs/team_comparison/{comparison.json, report.md}.
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.anomaly_detector.config import Config  # noqa: E402
from agents.anomaly_detector.detect import prepare  # noqa: E402
from evaluation.evaluate import evaluate_moments  # noqa: E402

DATA, OUTPUTS, OUT = ROOT / "data" / "processed", ROOT / "data" / "anomaly_rack", ROOT / "outputs" / "team_comparison"
ERR, ELEV = ["FATAL", "ERROR"], ["FATAL", "ERROR", "WARNING"]


def logs() -> pl.DataFrame:
    tpl = pl.read_parquet(DATA / "templates.parquet").select(pl.col("template_id").cast(pl.String),
                                                              pl.col("template").cast(pl.String))
    return (pl.scan_parquet(DATA / "logs.parquet")
            .filter(pl.col("parse_ok") & (pl.col("rack") != "UNKNOWN"))
            .select("ts", "rack", "node", "level", pl.col("template_id").cast(pl.String), "line_no")
            .collect().join(tpl, on="template_id", how="left").sort("ts", "line_no"))


# ------------------------------------------------------------------ ours
def ours() -> pl.DataFrame:
    a = json.loads((OUTPUTS / "anomalies.json").read_text(encoding="utf-8"))
    a = a["anomalies"] if isinstance(a, dict) else a
    return pl.DataFrame({"rack": [r["service"] for r in a],
                         "alert_time": [r["window"]["start"] for r in a],
                         "level": [r.get("level", "") for r in a]}).with_columns(
        (pl.col("alert_time").str.to_datetime(time_zone="UTC") + timedelta(minutes=5)).cast(pl.Datetime("ns", "UTC")))


# ------------------------------------------------------------------ Bosch_AI rules
def _robust_z(x: np.ndarray, window=48, minp=6):
    s = pl.Series(x, dtype=pl.Float64)
    past = s.shift(1)
    med = past.rolling_median(window, min_samples=minp)
    mad = (past - med).abs().rolling_median(window, min_samples=minp)
    scale = np.maximum(1.4826 * mad.to_numpy(), np.sqrt(np.clip(med.to_numpy(), 0, None)) + 1)
    z = (x - med.to_numpy()) / scale
    return np.nan_to_num(z), np.nan_to_num(med.to_numpy())


def bosch(L: pl.DataFrame) -> pl.DataFrame:
    d = L.with_columns(pl.col("ts").dt.truncate("1h").alias("win"),
                       pl.col("level").is_in(ERR).alias("err"), (pl.col("level") == "WARNING").alias("warn"))
    first = d.group_by("template_id").agg(pl.col("win").min().alias("first_win"))
    d = d.join(first, on="template_id")
    hours = pl.DataFrame({"win": pl.datetime_range(d["win"].min(), d["win"].max(), "1h", eager=True,
                                                   time_zone="UTC").cast(d.schema["win"])})
    c = hours.join(d.group_by("win").agg(pl.col("err").sum().alias("errors"), pl.col("warn").sum().alias("warns")),
                   on="win", how="left").fill_null(0).sort("win")
    e, b = c["errors"].to_numpy().astype(float), (c["errors"] + c["warns"]).to_numpy().astype(float)
    ze, _ = _robust_z(e)
    zb, base_b = _robust_z(b)
    b1, b2 = np.roll(b, 1), np.roll(b, 2)
    b1[:1], b2[:2] = np.nan, np.nan
    rising = (b >= b1) & (b1 >= b2) & (b > b2)
    spike = (ze >= 4) & (e >= 5)
    wspike = ~spike & (zb >= 4) & (b >= 5)
    early = ~spike & ~wspike & rising & (b >= np.maximum(3, 1.5 * base_b)) & (zb >= 1.5)
    warmup = c["win"][int(len(c) * 0.2)]
    c = c.with_columns(pl.Series("spike", spike), pl.Series("wspike", wspike), pl.Series("early", early))

    bad = d.filter(pl.col("err") | pl.col("warn"))
    top = lambda f: f.group_by("win", "node", "rack").len().sort("len", descending=True).unique("win", keep="first")
    parts = []
    for kind, rows in (("error_spike", d.filter(pl.col("err")).join(c.filter("spike").select("win"), on="win")),
                       ("warning_spike", bad.join(c.filter("wspike").select("win"), on="win")),
                       ("early_warning", bad.join(c.filter("early").select("win"), on="win")),
                       ("new_error_pattern", bad.filter((pl.col("first_win") == pl.col("win")) & (pl.col("win") > warmup)))):
        parts.append(top(rows).select("rack", "win", pl.lit(kind).alias("kind")))
    return pl.concat(parts).select("rack", (pl.col("win") + timedelta(hours=1)).alias("alert_time"), "kind")


# ------------------------------------------------------------------ Killerhunks rules
def _family(t: pl.Expr) -> pl.Expr:
    return (t.fill_null("").str.split(" ").list.eval(pl.element().filter((pl.element() != "") &
                                                                         ~pl.element().str.starts_with("<")))
            .list.head(5).list.join(" "))


def killer(L: pl.DataFrame, split) -> pl.DataFrame:
    d = L.with_columns(_family(pl.col("template")).alias("fam"))
    d = d.sort("node", "ts", "line_no").with_columns(
        pl.col("template_id").shift(1).over("node").alias("prev"),
        (pl.col("ts") - pl.col("ts").shift(1).over("node")).dt.total_milliseconds().over("node").alias("gap_ms"))
    d = d.with_columns((pl.col("gap_ms") / 1000).alias("gap"))
    tr = d.filter(pl.col("ts") < split)
    known, fams = set(tr["template_id"].unique()), set(tr["fam"].unique())
    # step-timing gates, learned on training only, transitions with >= 30 samples
    st = tr.drop_nulls(["prev", "gap"]).select("prev", "template_id", "gap")
    med = st.group_by("prev", "template_id").agg(pl.len().alias("n"), pl.col("gap").median().alias("med"),
                                                 pl.col("gap").std().alias("sd")).filter(pl.col("n") >= 30)
    mad = st.join(med, on=["prev", "template_id"]).group_by("prev", "template_id").agg(
        (pl.col("gap") - pl.col("med")).abs().median().alias("mad"))
    lim = med.join(mad, on=["prev", "template_id"]).with_columns(
        pl.when(pl.col("mad") > 0).then(1.4826 * pl.col("mad")).otherwise(pl.col("sd").fill_null(1e-9)).alias("scale")
    ).select("prev", "template_id", pl.max_horizontal(pl.col("med") + 6 * pl.col("scale"),
                                                      pl.col("med") + pl.max_horizontal(pl.lit(2.0), 0.25 * pl.col("med"))
                                                      ).alias("limit"))
    # hourly rate-spike limit (their _unmasked_scale, simplified: MAD, else IQR, else trimmed std)
    hw = tr.group_by(pl.col("ts").dt.truncate("1h")).agg(pl.col("level").is_in(ELEV).sum().alias("el"))["el"].to_numpy()
    m = float(np.median(hw)); mad_h = float(np.median(np.abs(hw - m)))
    q = np.quantile(hw, [0.25, 0.75])
    sc = 1.4826 * mad_h if mad_h > 0 else ((q[1] - q[0]) / 1.349 if q[1] > q[0] else float(np.std(hw[hw <= np.quantile(hw, .9)]) or 1))
    el_limit = max(m + 3 * sc, m + 4)

    te = d.filter(pl.col("ts") >= split).join(lim, on=["prev", "template_id"], how="left")
    te = te.with_columns(
        (pl.col("level").is_in(ELEV).sum().over(pl.col("ts").dt.truncate("1h"))).alias("win_el"))
    te = te.with_columns(
        (pl.col("gap") > pl.col("limit")).fill_null(False).alias("slow"),
        (~pl.col("template_id").is_in(list(known)) & ~pl.col("fam").is_in(list(fams)) & pl.col("level").is_in(ERR)).alias("unseen"),
        ((pl.col("win_el") > el_limit) & (pl.col("win_el") >= 4) & pl.col("level").is_in(ELEV)).alias("rate"))

    def alerts(mask):
        return (te.filter(mask).group_by("rack", pl.col("ts").dt.truncate("5m").alias("w")).len()
                .select("rack", (pl.col("w") + timedelta(minutes=5)).alias("alert_time")))
    stats = {"slow_step_lines": int(te["slow"].sum()), "unseen_lines": int(te["unseen"].sum()),
             "rate_spike_lines": int(te["rate"].sum()), "rate_limit_per_hour": round(el_limit, 1)}
    return alerts(pl.col("slow") | pl.col("unseen")), alerts(pl.col("slow") | pl.col("unseen") | pl.col("rate")), stats


# ------------------------------------------------------------------ scoring
def score(ev, eps, split, end, window_min):
    ev = ev.select("rack", pl.col("alert_time").cast(pl.Datetime("ns", "UTC")))
    real = evaluate_moments(ev, eps, split, end, window_min=window_min)
    span, runs = end - split, []
    full = ev.filter(pl.col("alert_time") >= split)
    for k in range(1, 11):                                    # same alerts moved in time: the "random" row
        off = timedelta(days=k * span.days / 11)
        moved = [split + (t - split + off) % span for t in full["alert_time"]]
        runs.append(evaluate_moments(full.select("rack").with_columns(pl.Series("alert_time", moved)),
                                     eps, split, end, window_min=window_min))
    rp = np.mean([r["precision"] or 0 for r in runs])
    real["random_precision"] = round(float(rp), 3)
    real["random_detected"] = round(float(np.mean([r["detected_recall"] or 0 for r in runs])), 3)
    real["lift_vs_random"] = round(real["precision"] / rp, 1) if real["precision"] and rp else None
    return real


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    grid, split = prepare(pl.read_parquet(DATA / "windows_5m_rack.parquet"), cfg)
    end = grid["ts"].max() + timedelta(minutes=cfg.window_min)
    eps = pl.read_parquet(DATA / "failure_episodes.parquet")
    L = logs()
    first400k = L.sort("line_no").head(400_000)["ts"].max()
    o = ours()
    b = bosch(L)
    k_main, k_all, k_stats = killer(L, split)
    rows = {
        "Ours: Agent 2, all alerts": score(o, eps, split, end, 5),
        "Ours: Agent 2, serious only": score(o.filter(pl.col("level") == "serious"), eps, split, end, 5),
        "Bosch_AI rules (1 h, whole file)": score(b, eps, split, end, 60),
        "Bosch_AI rules, error spikes only": score(b.filter(pl.col("kind") == "error_spike"), eps, split, end, 60),
        "Bosch_AI rules, strict (5-min alert window)": score(b, eps, split, end, 5),
        "Killerhunks rules (unseen + slow step)": score(k_main, eps, split, end, 5),
        "Killerhunks rules + rate spikes": score(k_all, eps, split, end, 5),
    }
    res = {"test_period": [str(split), str(end)], "bosch_400k_lines_end_at": str(first400k),
           "bosch_kinds_in_test": b.filter(pl.col("alert_time") >= split)["kind"].value_counts().to_dicts(),
           "killer_line_counts_in_test": k_stats, "rows": rows}
    (OUT / "comparison.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    md = ["# BGL: three teams' detectors, same data, same evaluator (generated by analysis/compare_teams.py)\n",
          f"Full BGL, test period {str(split)[:16]} to {str(end)[:16]} (last 30%), unit = failure moment, "
          "an alert is right if it is on a failing rack from 60 minutes before until the failure ends. "
          "'Random' = the same alerts moved to other times (10 shifts).\n",
          "| Detector | Alerts/day | Alert moments/day | Detected | Early | Precision | Random precision | Lift |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        md.append(f"| {name} | {r['alerts_per_day']} | {r['alert_moments_per_day']} | {r['detected_recall']:.0%} | "
                  f"{r['early_recall']:.0%} | {r['precision']:.0%} | {r['random_precision']:.0%} | {r['lift_vs_random']}x |")
    md += ["", f"- Bosch_AI's own run used the first 400,000 lines, which end at {str(first400k)[:10]}: "
               "before this test period starts, so their published BGL detection numbers are on different data.",
           "- Bosch_AI alerts are hourly and name one server (node with most evidence lines), so they get a 60-minute "
           "alert window; ours and Killerhunks' get 5 minutes.",
           f"- Killerhunks test-period flagged lines: {k_stats}.",
           "- Re-implementations of their rules from their code, not their programs; small differences are possible "
           "(Agent 1's templates instead of their Drain3 run)."]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
