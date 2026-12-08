"""Hand-off contract: the Parquet files other agents read from data/processed/.

    logs.parquet              one row per log line
    windows_5m_rack.parquet   one row per 5-minute window per rack (empty windows are omitted)
    windows_1m_global.parquet same columns, 1-minute windows, rack == "ALL"
    failure_episodes.parquet  EVALUATION ONLY (episodes built from the dataset's alert labels)
    profile.json              dataset summary + the episode / baseline choices
    templates.parquet / .csv  template_id -> template text, counts, example message

Column names are fixed on purpose: change them here only, never downstream.
`label` / `is_alert` are in logs.parquet for evaluation and must not be used as detector inputs.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from handoff.episodes import build_episodes, episode_overview

log = logging.getLogger(__name__)
CONTRACT_VERSION = "1.0"

LOG_COLUMNS = ["log_id", "ts", "rack", "template_id", "message", "is_error", "parse_ok",
               "line_no", "unix_ts", "label", "is_alert", "level", "type", "component", "node", "midplane", "is_repeat"]
WINDOW_COLUMNS = ["ts", "rack", "total", "errors", "unique_templates", "new_templates", "alerts",
                  "error_ratio", "hour", "weekday", "top_error_component"]


def to_tid(x):
    """internal event id E88 -> contract template id T88 (null stays null)."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else "T" + str(x)[1:]


def from_tid(x):
    return None if pd.isna(x) else "E" + str(x)[1:]
EPISODE_COLUMNS = ["episode_id", "start", "end", "alert_lines", "main_rack", "main_category", "sample_log_ids"]

# internal table name -> contract name
_LOG_RENAME = {"tid": "template_id", "severity": "level", "alert_tag": "label"}


def _need_pyarrow() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # the hand-off format is Parquet, so this is a hard requirement
        raise RuntimeError("Writing the Parquet hand-off files needs pyarrow:  pip install pyarrow") from exc


def logs_frame(table: pd.DataFrame) -> pd.DataFrame:
    t = table
    return pd.DataFrame({
        "log_id": "L-" + t["line_no"].astype(str),
        "ts": pd.to_datetime(t["ts_epoch"], unit="s", utc=True).dt.round("us"),
        "rack": t["rack"].astype(str),
        "node": t["node"],
        "midplane": t["midplane"] if "midplane" in t else None,
        "type": t["log_type"] if "log_type" in t else None,
        "component": t["component"],
        "level": t["severity"],
        "template_id": t["tid"].astype("object").map(to_tid),
        "is_error": t["is_error"].astype(bool),
        "is_alert": t["is_alert"].astype(bool),
        "label": t["alert_tag"],
        "message": t["message"],
        "parse_ok": t["parse_ok"].astype(bool),
        "is_repeat": t["is_repeat"].astype(bool),
        "line_no": t["line_no"].astype("int64"),
        "unix_ts": t["ts_epoch"],
    })[LOG_COLUMNS]


def windows_frame(table: pd.DataFrame, freq_min: int = 5, by_rack: bool = True) -> pd.DataFrame:
    """Per (rack, window) counts. new_templates = templates whose FIRST occurrence in the whole log is here."""
    ok = table[table["parse_ok"] & table["ts_epoch"].notna()]
    step = freq_min * 60
    ts = ok["ts_epoch"].to_numpy()
    codes = pd.Categorical(ok["tid"]).codes
    first = pd.DataFrame({"c": codes, "t": ts}).groupby("c")["t"].idxmin().to_numpy()
    is_new = np.zeros(len(ok), dtype=np.int64)
    is_new[first] = 1
    df = pd.DataFrame({
        "rack": ok["rack"].astype(str).to_numpy() if by_rack else np.full(len(ok), "ALL", dtype=object),
        "w": np.floor(ts / step) * step,
        "tid": codes,
        "err": ok["is_error"].to_numpy().astype(np.int64),
        "alert": ok["is_alert"].to_numpy().astype(np.int64),
        "new": is_new,
    })
    out = df.groupby(["rack", "w"], sort=True).agg(
        total=("tid", "size"), errors=("err", "sum"), unique_templates=("tid", "nunique"),
        new_templates=("new", "sum"), alerts=("alert", "sum")).reset_index()
    out["ts"] = pd.to_datetime(out["w"], unit="s", utc=True)
    out["error_ratio"] = out["errors"] / out["total"]
    out["hour"] = out["ts"].dt.hour.astype("int64")
    out["weekday"] = out["ts"].dt.weekday.astype("int64")  # Monday = 0
    err = pd.DataFrame({"rack": df["rack"], "w": df["w"], "comp": ok["component"].to_numpy()})[df["err"].to_numpy() == 1]
    if len(err):
        top = err.groupby(["rack", "w"])["comp"].agg(lambda c: c.value_counts().index[0]).rename("top_error_component")
        out = out.merge(top.reset_index(), on=["rack", "w"], how="left")
    else:
        out["top_error_component"] = None
    for c in ("total", "errors", "unique_templates", "new_templates", "alerts"):
        out[c] = out[c].astype("int64")
    return out[WINDOW_COLUMNS]


def episodes_frame(eps: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "episode_id": eps["episode_id"].str.replace("EP-", "").astype("int64"), "start": eps["start"], "end": eps["end"],
        "alert_lines": eps["n_alert_lines"].astype("int64"),
        "main_rack": eps["rack"], "main_category": eps["category"],
        "sample_log_ids": eps["sample_line_nos"].map(lambda l: [f"L-{int(n)}" for n in l]),
        "n_racks": eps["n_racks"].astype("int64"), "duration_min": eps["duration_min"],
    })
    return out


def daily_cycle(table: pd.DataFrame) -> Dict:
    """Heuristic: how uneven is log volume across the 24 hours of the day (UTC)?"""
    ok = table[table["parse_ok"] & table["ts_epoch"].notna()]
    counts = np.bincount(((ok["ts_epoch"].to_numpy() // 3600) % 24).astype(int), minlength=24)
    strength = float((counts.max() - counts.min()) / max(counts.mean(), 1e-9))
    return {"has_daily_cycle": bool(strength > 0.5), "strength": round(strength, 3),
            "rule": "(max - min) / mean of volume by hour of day (UTC) > 0.5",
            "hourly_share_utc": [round(float(c) / max(counts.sum(), 1), 4) for c in counts]}


def alert_share(table: pd.DataFrame) -> Dict:
    """Per rack: share of ALL alert lines, alert lines, total lines (helps decide what to do with UNKNOWN)."""
    g = table.groupby(table["rack"].astype(str)).agg(lines=("is_alert", "size"), alerts=("is_alert", "sum"))
    g["share_of_all_alerts"] = (g["alerts"] / max(int(g["alerts"].sum()), 1)).round(4)
    g["alert_rate"] = (g["alerts"] / g["lines"]).round(4)
    return {r: {k: (int(v) if k in ("lines", "alerts") else float(v)) for k, v in row.items()} for r, row in g.iterrows()}


def write_contract(table: pd.DataFrame, templates: pd.DataFrame, profile: Dict, out_dir,
                   gap_min: int = 30, scope: str = "rack", freq_min: int = 5) -> Path:
    _need_pyarrow()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    logs_frame(table).to_parquet(out / "logs.parquet", index=False)
    windows_frame(table, freq_min, True).to_parquet(out / f"windows_{freq_min}m_rack.parquet", index=False)
    windows_frame(table, 1, False).to_parquet(out / "windows_1m_global.parquet", index=False)

    eps = build_episodes(table, gap_min, scope)
    episodes_frame(eps).to_parquet(out / "failure_episodes.parquet", index=False)

    tpl = templates.rename(columns={"event_id": "template_id", "event_template": "template"})
    tpl["template_id"] = tpl["template_id"].map(to_tid)
    tpl.to_parquet(out / "templates.parquet", index=False)
    tpl.to_csv(out / "templates.csv", index=False)

    dc = daily_cycle(table)
    prof = dict(profile)
    prof.update({
        "contract_version": CONTRACT_VERSION,
        "episode_gap_min": gap_min, "episode_scope": scope, "episodes": episode_overview(eps),
        "daily_cycle": dc["has_daily_cycle"], "daily_cycle_detail": dc,
        "alert_share_by_rack": alert_share(table),
        "window_minutes": freq_min,
        "definitions": {
            "rack": "first part of the BGL node name (R02-M1-N0-... -> R02); 'UNKNOWN' when absent",
            "errors": "lines whose level is ERROR/SEVERE/FATAL/FAILURE (SEVERE->ERROR, FAILURE->FATAL are assumptions)",
            "new_templates": "templates whose first occurrence in the WHOLE log falls in this window",
            "is_repeat": "same timestamp, node and masked message as an earlier line (flagged, never removed)",
            "ts": "window start (windows files) / line time (logs file), UTC",
            "alerts / is_alert / label": "dataset labels - evaluation only, never detector inputs",
        },
        "files": ["logs.parquet", f"windows_{freq_min}m_rack.parquet", "windows_1m_global.parquet",
                  "failure_episodes.parquet", "templates.parquet", "profile.json"],
    })
    (out / "profile.json").write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")
    log.info("wrote hand-off files to %s", out)
    return out


def read_contract_table(out_dir) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """logs.parquet -> the internal table layout used by the hand-off code."""
    out = Path(out_dir)
    path = out / "logs.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python run.py parse ...` first.")
    t = pd.read_parquet(path).rename(columns={v: k for k, v in _LOG_RENAME.items()})
    t = t.rename(columns={"unix_ts": "ts_epoch", "type": "log_type"})
    t["tid"] = t["tid"].map(from_tid).astype("category")
    t["ts"] = pd.to_datetime(t["ts_epoch"], unit="s", utc=True)
    tpl = pd.read_csv(out / "templates.csv").rename(columns={"template_id": "event_id", "template": "event_template"})
    tpl["event_id"] = tpl["event_id"].map(from_tid)
    profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    return t, tpl, profile
