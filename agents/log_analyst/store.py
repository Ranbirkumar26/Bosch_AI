"""DuckDB query layer over the hand-off Parquet files (data/processed/ by default).

    from store import get_logs, get_window_metrics, top_templates, get_episode
    get_logs("R02", "2005-06-10 12:00", "2005-06-10 13:00", limit=5)
    get_window_metrics("R02", "2005-06-10", "2005-06-11")
    top_templates("R02", "2005-06-10 12:00", "2005-06-10 13:00")
    get_episode(7)

Set LOGPULSE_PROCESSED to point somewhere else. Times are UTC. Queries are parameterised.
Labels (is_alert/label) are NOT returned by get_logs: evidence for detectors must not carry them.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _dir() -> Path:
    return Path(os.environ.get("LOGPULSE_PROCESSED", "data/processed"))


@lru_cache(maxsize=4)
def _con(data_dir: str):
    import duckdb  # pip install duckdb

    d = Path(data_dir)
    con = duckdb.connect()
    for view, fname in (("logs", "logs.parquet"), ("windows", "windows_5m_rack.parquet"),
                        ("windows_1m", "windows_1m_global.parquet"), ("episodes", "failure_episodes.parquet"),
                        ("templates", "templates.parquet")):
        if (d / fname).exists():
            con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{(d / fname).as_posix()}')")
    return con


def _q(sql: str, params: list) -> pd.DataFrame:
    return _con(str(_dir())).execute(sql, params).df()


def _t(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).to_pydatetime()


def get_logs(rack: Optional[str], start, end, template_id: Optional[str] = None, limit: int = 20,
             errors_only: bool = False) -> List[Dict]:
    """Log lines of one rack (or all racks if rack is None) in [start, end), oldest first."""
    sql = ("SELECT log_id, ts, rack, node, component, level, template_id, is_error, message FROM logs "
           "WHERE parse_ok AND ts >= ? AND ts < ?")
    params: list = [_t(start), _t(end)]
    if rack:
        sql += " AND rack = ?"; params.append(rack)
    if template_id:
        sql += " AND template_id = ?"; params.append(template_id)
    if errors_only:
        sql += " AND is_error"
    sql += " ORDER BY ts, line_no LIMIT ?"; params.append(int(limit))
    return _q(sql, params).to_dict("records")


def get_window_metrics(rack: str, start, end) -> pd.DataFrame:
    """5-minute windows of a rack in [start, end). Empty windows are not stored; fill them in the caller."""
    return _q("SELECT ts, rack, total, errors, unique_templates, new_templates, error_ratio FROM windows "
              "WHERE rack = ? AND ts >= ? AND ts < ? ORDER BY ts", [rack, _t(start), _t(end)])


def top_templates(rack: Optional[str], start, end, k: int = 3) -> List[Dict]:
    sql = ("SELECT l.template_id, t.template, count(*) AS n, sum(CASE WHEN l.is_error THEN 1 ELSE 0 END) AS errors, "
           "any_value(l.message) AS example FROM logs l LEFT JOIN templates t USING (template_id) "
           "WHERE l.parse_ok AND l.ts >= ? AND l.ts < ?")
    params: list = [_t(start), _t(end)]
    if rack:
        sql += " AND l.rack = ?"; params.append(rack)
    sql += " GROUP BY l.template_id, t.template ORDER BY n DESC LIMIT ?"; params.append(int(k))
    return _q(sql, params).to_dict("records")


def get_episode(episode_id: int) -> Optional[Dict]:
    df = _q("SELECT * FROM episodes WHERE episode_id = ?", [int(episode_id)])
    return None if df.empty else df.iloc[0].to_dict()
