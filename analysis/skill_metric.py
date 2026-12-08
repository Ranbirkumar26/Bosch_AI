"""Agent 2 in Bosch_AI's evaluator "skill" measure, so it can be weighed next to their models.

    uv run --no-project --with polars --with numpy --with scikit-learn python analysis/skill_metric.py

Their measure (agents/evaluator.py skill()): skill = (PR-AUC - base rate) / (1 - base rate), on the model's own test set,
PR-AUC = sklearn average_precision_score. Their evaluator ignores any model with skill < 0.10.
Agent 2's score = z_max of the rack's 5-minute window (0 if the load-spike gate suppressed it). Labels are used only here.
Three units:
  line   : every BGL line gets its window's score; label = the line is an alert line. This is model D's unit and test set
           (last 20% of lines, by line order); D is SUPERVISED on these labels, Agent 2 never sees them.
  window : rack x 5 min; label = the window holds at least one alert line.
  early  : rack x 5 min, only windows with NO alert yet; label = an alert line on that rack in the next 60 minutes.
Writes outputs/team_comparison/skill.json.
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.anomaly_detector.config import Config  # noqa: E402
from agents.anomaly_detector.detect import prepare  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "outputs" / "team_comparison"


def skill(y, s) -> dict:
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    base = float(y.mean())
    ap = float(average_precision_score(y, s)) if y.sum() else None
    return {"n": int(len(y)), "n_pos": int(y.sum()), "base_rate": round(base, 4), "pr_auc": round(ap, 4),
            "skill": round(max(0.0, (ap - base) / (1 - base)), 4), "passes_their_gate_0.10": (ap - base) / (1 - base) >= 0.10}


def main():
    cfg = Config()
    _, split = prepare(pl.read_parquet(DATA / "processed" / "windows_5m_rack.parquet"), cfg)
    sc = pl.read_parquet(DATA / "anomaly_rack" / "scores.parquet").select(
        "rack", pl.col("ts").cast(pl.Datetime("ns", "UTC")),
        pl.when(pl.col("is_load_spike")).then(0.0).otherwise(pl.col("z_max").fill_null(0.0)).fill_nan(0.0).alias("score"))
    logs = pl.scan_parquet(DATA / "processed" / "logs.parquet").filter(pl.col("parse_ok")).select(
        "line_no", "rack", pl.col("ts").dt.truncate("5m").alias("ts"), "is_alert").collect()

    # line level, on model D's test set (last 20% of lines) and on our test period
    n = logs.height
    lines = logs.sort("line_no").join(sc, on=["rack", "ts"], how="left").with_columns(pl.col("score").fill_null(0.0))
    d_test = lines.tail(n - int(n * 0.8))
    ours_test = lines.filter(pl.col("ts") >= split)

    # window level
    alerts = logs.group_by("rack", "ts").agg(pl.col("is_alert").sum().alias("alerts"))
    w = sc.join(alerts, on=["rack", "ts"], how="left").with_columns(pl.col("alerts").fill_null(0)).sort("rack", "ts")
    # next 60 minutes on the same rack: windows t+5 .. t+60
    w = w.with_columns(pl.col("alerts").reverse().rolling_sum(12, min_samples=1).reverse().shift(-1).over("rack")
                       .fill_null(0).alias("next_hour"))
    wt = w.filter(pl.col("ts") >= split)
    quiet = wt.filter(pl.col("alerts") == 0)

    # onset: windows on a rack that is NOT inside a labelled episode; label = an episode STARTS there within 60 min
    eps = pl.read_parquet(DATA / "processed" / "failure_episodes.parquet").select(
        pl.col("main_rack").alias("rack"), pl.col("start").cast(pl.Datetime("ns", "UTC")),
        pl.col("end").cast(pl.Datetime("ns", "UTC")))
    pairs = wt.select("rack", "ts").join(eps, on="rack", how="inner")
    inside = pairs.filter((pl.col("ts") + timedelta(minutes=5) > pl.col("start")) & (pl.col("ts") <= pl.col("end"))) \
        .select("rack", "ts").unique()
    soon = pairs.filter((pl.col("start") >= pl.col("ts") + timedelta(minutes=5)) &
                        (pl.col("start") < pl.col("ts") + timedelta(minutes=65))).select("rack", "ts").unique() \
        .with_columns(pl.lit(True).alias("onset_next_hour"))
    onset = wt.join(inside, on=["rack", "ts"], how="anti").join(soon, on=["rack", "ts"], how="left") \
        .with_columns(pl.col("onset_next_hour").fill_null(False))

    res = {
        "measure": "skill = (PR-AUC - base rate) / (1 - base rate); Bosch_AI evaluator ignores models with skill < 0.10",
        "agent2_score": "z_max of the rack's 5-minute window, 0 when the load-spike gate suppressed it",
        "line_level_on_D_test_set": {"from_line": int(d_test["line_no"][0]), "from_time": str(d_test["ts"].min()),
                                     **skill(d_test["is_alert"], d_test["score"])},
        "line_level_on_our_test_period": skill(ours_test["is_alert"], ours_test["score"]),
        "window_level_our_test_period": skill(wt["alerts"] > 0, wt["score"]),
        "early_next_60_min_quiet_windows": skill(quiet["next_hour"] > 0, quiet["score"]),
        "early_episode_onset_next_60_min": skill(onset["onset_next_hour"], onset["score"]),
        "their_reference_numbers": {
            "D_bgl_line (supervised on line labels)": "F1 0.91 reported in DEMO.md; PR-AUC not published in the repo",
            "BGL prediction (midplane x hour, next 3 h)": "PR-AUC 0.064 vs base 0.012 -> skill 0.053 (from DEMO.md)",
            "B_openstack_ts": "F1 0.10, fails their gate (DEMO.md)"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "skill.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
