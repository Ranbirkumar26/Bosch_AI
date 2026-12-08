"""Steps 7-8: turn events into anomaly records with proof (log IDs and top templates)."""
import tempfile
from datetime import timedelta
from pathlib import Path

import duckdb
import polars as pl

from .config import SIGNALS, VERSION, Config


def _iso(t) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _lookup(logs: Path, events: pl.DataFrame, signals: list, common: pl.DataFrame):
    """One pass over the logs for all events. Events of one rack never overlap, so an ASOF join works."""
    tops, ids = {}, {}
    if not events.height:
        return tops, ids
    with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as con:
        events.select("rack", pl.col("start").alias("s"), pl.col("end").alias("e")).with_row_index("i", offset=1) \
              .with_columns(pl.Series("novel", [x != "error_ratio" for x in signals])) \
              .write_parquet(Path(tmp) / "ev.parquet")
        con.execute(f"CREATE TEMP TABLE ev AS SELECT * FROM read_parquet('{(Path(tmp) / 'ev.parquet').as_posix()}')")
        src = f"read_parquet('{logs.as_posix()}')"
        # Rare = not common in training; same definition as the detector.
        common.select(pl.col("template_id").cast(pl.String)).write_parquet(Path(tmp) / "common.parquet")
        con.execute(f"CREATE TEMP TABLE common AS SELECT * FROM read_parquet('{(Path(tmp) / 'common.parquet').as_posix()}')")
        con.execute(f"""CREATE TEMP TABLE hit AS
            SELECT ev.i, ev.novel, l.template_id, l.message, l.log_id, l.is_error, l.ts, l.line_no
            FROM (SELECT * FROM {src} WHERE parse_ok) l ASOF JOIN ev ON l.rack = ev.rack AND l.ts >= ev.s
            WHERE l.ts < ev.e""")
        for i, t, n, m in con.execute(
                "SELECT i, template_id, count(*) AS n, min(message) FROM hit GROUP BY i, template_id "
                "QUALIFY row_number() OVER (PARTITION BY i ORDER BY count(*) DESC, template_id) <= 3 "
                "ORDER BY i, n DESC, template_id").fetchall():
            tops.setdefault(i, []).append({"template_id": t, "count": n, "text": m})
        for i, log_id in con.execute(
                "SELECT i, log_id FROM (SELECT i, log_id, row_number() OVER (PARTITION BY i ORDER BY "
                "(novel AND template_id NOT IN (SELECT template_id FROM common)) DESC, is_error DESC, ts, line_no) AS k "
                "FROM hit) WHERE k <= 5 ORDER BY i, k").fetchall():
            ids.setdefault(i, []).append(log_id)
    return tops, ids


def build_anomalies(events: pl.DataFrame, scored: pl.DataFrame, data: Path, common: pl.DataFrame, z_hard: float,
                    cfg: Config) -> list[dict]:
    by_rack = {p["rack"][0]: p for p in scored.filter(pl.col("flag")).partition_by("rack")}
    gap = timedelta(minutes=cfg.merge_gap_min)
    starts = events.select("start", "rack")

    picked = []
    for e in events.iter_rows(named=True):
        rows = by_rack[e["rack"]].filter((pl.col("ts") >= e["start"]) & (pl.col("ts") < e["end"]))
        signal = max(SIGNALS, key=lambda c: rows[f"z_{c}"].max() or 0)
        picked.append((signal, rows.row(rows[f"z_{signal}"].arg_max(), named=True)))
    tops, ids = _lookup(Path(data) / "logs.parquet", events, [s for s, _ in picked], common)

    out = []
    for i, e in enumerate(events.iter_rows(named=True), 1):
        signal, peak = picked[i - 1]
        near = starts.filter((pl.col("start") >= e["start"] - gap) & (pl.col("start") <= e["start"] + gap))
        out.append({
            "anomaly_id": f"AN-{i:04d}", "service": e["rack"], "level": e["level"],
            "window": {"start": _iso(e["start"]), "end": _iso(e["end"])},
            "signal": signal, "observed": round(float(peak[signal]), 4),
            "baseline": round(float(peak[f"{signal}_baseline"]), 4),
            "score": round(float(e["score"]), 2), "method": "robust_zscore", "contributions": {},
            "is_load_spike": False,
            "top_templates": tops.get(i, []),
            "evidence_log_ids": ids.get(i, []), "evidence_status": "ok" if ids.get(i) else "none",
            # Racks with an event starting within +/- 10 min. Retrospective: may include later ones.
            "blast_radius": sorted(near["rack"].unique().to_list()),
            "detector_version": VERSION, "threshold": {"z_hard": z_hard, "z_soft": cfg.z_soft},
        })
    return out
