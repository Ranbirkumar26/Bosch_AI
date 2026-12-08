"""Failure episodes = bursts of dataset-labelled alert lines.

Alert lines are grouped into an episode while consecutive alerts are < gap_min minutes apart.
Evaluation measures lead time against the episode START only, so a detector cannot score by
simply seeing the alert/FATAL lines of the failure itself.

scope="rack"   : one episode stream per rack (default; matches rack-level prediction)
scope="global" : alerts of all racks merged (fewer, longer episodes). Check both counts!
"""
from __future__ import annotations

import pandas as pd

COLUMNS = ["episode_id", "rack", "n_racks", "category", "n_categories", "n_alert_lines",
           "start_epoch", "end_epoch", "start", "end", "duration_min", "first_line_no", "sample_line_nos"]


def build_episodes(table: pd.DataFrame, gap_min: int = 30, scope: str = "rack") -> pd.DataFrame:
    a = table.loc[table["is_alert"] & table["ts_epoch"].notna(),
                  ["ts_epoch", "rack", "alert_tag", "line_no"]].copy()
    if a.empty:
        return pd.DataFrame(columns=COLUMNS)
    gap = gap_min * 60.0
    if scope == "rack":
        a = a.sort_values(["rack", "ts_epoch"], kind="stable")
        new = (a["rack"] != a["rack"].shift()) | (a["ts_epoch"].diff() > gap)
    elif scope == "global":
        a = a.sort_values("ts_epoch", kind="stable")
        new = a["ts_epoch"].diff() > gap
        new.iloc[0] = True
    else:
        raise ValueError("scope must be 'rack' or 'global'")
    a["ep"] = new.cumsum()
    eps = a.groupby("ep").agg(
        start_epoch=("ts_epoch", "min"), end_epoch=("ts_epoch", "max"),
        n_alert_lines=("line_no", "size"), first_line_no=("line_no", "min"),
        sample_line_nos=("line_no", lambda s: s.head(5).tolist()),
        rack=("rack", lambda s: s.mode().iat[0]), n_racks=("rack", "nunique"),
        category=("alert_tag", lambda s: s.mode().iat[0]), n_categories=("alert_tag", "nunique"),
    ).sort_values("start_epoch").reset_index(drop=True)
    eps.insert(0, "episode_id", [f"EP-{i + 1:04d}" for i in range(len(eps))])
    eps["start"] = pd.to_datetime(eps["start_epoch"], unit="s", utc=True).dt.round("us")
    eps["end"] = pd.to_datetime(eps["end_epoch"], unit="s", utc=True).dt.round("us")
    eps["duration_min"] = (eps["end_epoch"] - eps["start_epoch"]) / 60.0
    return eps[COLUMNS]


def episode_overview(eps: pd.DataFrame) -> dict:
    if eps.empty:
        return {"n_episodes": 0}
    return {
        "n_episodes": int(len(eps)),
        "median_duration_min": round(float(eps["duration_min"].median()), 1),
        "p90_duration_min": round(float(eps["duration_min"].quantile(0.9)), 1),
        "median_alert_lines": float(eps["n_alert_lines"].median()),
        "racks_with_episodes": int(eps["rack"].nunique()),
        "by_category": {k: int(v) for k, v in eps["category"].value_counts().head(10).items()},
    }
