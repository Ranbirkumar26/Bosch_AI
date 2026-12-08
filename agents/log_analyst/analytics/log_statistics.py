"""Descriptive log statistics and charts (NO anomaly decisions: that is Agent 2).

Everything here is counting: totals, distributions, top-N, events per time window.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SEVERITY_ORDER = ["DEBUG", "INFO", "WARNING", "ERROR", "FATAL", "UNKNOWN"]


def _valid(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["parse_status"] != "failed") & df["timestamp"].notna()]


def window_counts(df: pd.DataFrame, freq: str = "5min", fill_gaps: bool = True,
                  max_windows: int = 2_000_000) -> pd.DataFrame:
    """Per-window descriptive features (one row per time window, UTC)."""
    sev_cols = [f"n_{s.lower()}" for s in SEVERITY_ORDER]
    cols = (["window_start", "total_events"] + sev_cols +
            ["error_events", "warning_events", "error_ratio", "unique_templates", "new_templates",
             "unique_components", "unique_sources", "abnormal_labeled_events"])
    d = _valid(df)
    if d.empty:
        return pd.DataFrame(columns=cols)

    w = d["timestamp"].dt.floor(freq)
    g = d.groupby(w)
    out = pd.DataFrame({"total_events": g.size()})
    sev = pd.crosstab(w, d["severity"]).reindex(columns=SEVERITY_ORDER, fill_value=0)
    for s in SEVERITY_ORDER:
        out[f"n_{s.lower()}"] = sev[s]
    out["unique_templates"] = g["event_id"].nunique()
    out["unique_components"] = g["component"].nunique()
    out["unique_sources"] = g["source"].nunique()
    out["abnormal_labeled_events"] = (d["label"] == "abnormal").groupby(w).sum().astype(int)
    first_seen = d.groupby("event_id")["timestamp"].min().dt.floor(freq).value_counts()
    out["new_templates"] = first_seen.reindex(out.index).fillna(0).astype(int)

    if fill_gaps:
        idx = pd.date_range(out.index.min(), out.index.max(), freq=freq)
        if len(idx) <= max_windows:
            out = out.reindex(idx, fill_value=0)
        else:
            log.warning("%d windows > max_windows; not filling gaps", len(idx))
    out["error_events"] = out["n_error"] + out["n_fatal"]
    out["warning_events"] = out["n_warning"]
    out["error_ratio"] = (out["error_events"] / out["total_events"].replace(0, np.nan)).fillna(0.0)
    out.index.name = "window_start"
    return out.reset_index()[cols]


def template_window_matrix(df: pd.DataFrame, freq: str = "5min", top_k: int = 30) -> pd.DataFrame:
    """Windows x top-K templates count matrix (input for sequence/frequency models)."""
    d = _valid(df)
    if d.empty:
        return pd.DataFrame()
    top = d["event_id"].value_counts().head(top_k).index
    d = d[d["event_id"].isin(top)]
    w = d["timestamp"].dt.floor(freq)
    m = pd.crosstab(w, d["event_id"])
    m = m[[c for c in top if c in m.columns]]
    idx = pd.date_range(m.index.min(), m.index.max(), freq=freq)
    if len(idx) <= 2_000_000:
        m = m.reindex(idx, fill_value=0)
    m.index.name = "window_start"
    return m.reset_index()


def compute_summary(df: pd.DataFrame, templates: pd.DataFrame, windows: pd.DataFrame,
                    dataset: str, source_path: str, window: str, meta: Optional[dict] = None) -> Dict:
    total = int(len(df))
    status = df["parse_status"].value_counts().to_dict()
    ok = df[df["parse_status"] != "failed"]
    ts = ok["timestamp"].dropna()
    span = {"start": None, "end": None, "duration_hours": None}
    if len(ts):
        span = {"start": ts.min().isoformat(), "end": ts.max().isoformat(),
                "duration_hours": round((ts.max() - ts.min()).total_seconds() / 3600, 2)}
    sev = ok["severity"].value_counts()
    labels = ok["label"].value_counts(dropna=True).to_dict()
    summary = {
        "dataset": dataset,
        "source_path": str(source_path),
        "window": window,
        "total_records": total,
        "parsed_success": int(status.get("success", 0)),
        "parsed_partial": int(status.get("partial", 0)),
        "parse_failed": int(status.get("failed", 0)),
        "parse_failure_rate": round(status.get("failed", 0) / total, 6) if total else 0.0,
        "time_span": span,
        "timestamp_quality": ok["ts_quality"].value_counts().to_dict(),
        "severity_distribution": {k: int(v) for k, v in sev.items()},
        "error_count": int(sev.get("ERROR", 0) + sev.get("FATAL", 0)),
        "warning_count": int(sev.get("WARNING", 0)),
        "n_templates": int(templates["event_id"].nunique()) if len(templates) else 0,
        "top_templates": [
            {"event_id": r.event_id, "template": r.event_template, "count": int(r.count), "pct": round(r.pct, 2)}
            for r in templates.head(10).itertuples()
        ],
        "top_components": {k: int(v) for k, v in ok["component"].value_counts().head(10).items()},
        "top_sources": {k: int(v) for k, v in ok["source"].value_counts().head(10).items()},
        "duplicate_lines_flagged": int(df["is_duplicate"].sum()) if "is_duplicate" in df else 0,
        "dataset_labels": {k: int(v) for k, v in labels.items()},
        "lines_with_encoding_errors": int(df["raw_message"].str.contains("�", regex=False).sum()),
        "events_per_window": {},
    }
    if len(windows):
        tw = windows["total_events"]
        busiest = windows.loc[tw.idxmax()]
        summary["events_per_window"] = {
            "n_windows": int(len(windows)), "mean": round(float(tw.mean()), 2),
            "median": float(tw.median()), "max": int(tw.max()),
            "busiest_window": busiest["window_start"].isoformat(),
        }
    if meta:
        summary["run"] = meta
    return summary


def summary_text(s: Dict) -> str:
    """Plain-English summary (for the Advisor agent / humans)."""
    span = s["time_span"]
    lines = [
        f"Dataset {s['dataset'].upper()}: {s['total_records']:,} log lines read; "
        f"{s['parsed_success']:,} fully parsed, {s['parsed_partial']:,} partially parsed, "
        f"{s['parse_failed']:,} failed ({100 * s['parse_failure_rate']:.3f}%).",
    ]
    if span["start"]:
        lines.append(f"Time span: {span['start']} to {span['end']} ({span['duration_hours']} hours, UTC).")
    sev = ", ".join(f"{k} {v:,}" for k, v in s["severity_distribution"].items())
    lines.append(f"Severity: {sev}. Errors+fatal: {s['error_count']:,}; warnings: {s['warning_count']:,}.")
    lines.append(f"{s['n_templates']} event templates. Most frequent:")
    for t in s["top_templates"][:5]:
        lines.append(f"  - {t['event_id']} ({t['count']:,} lines, {t['pct']}%): {t['template']}")
    comps = ", ".join(f"{k} ({v:,})" for k, v in list(s["top_components"].items())[:5])
    lines.append(f"Top components: {comps}.")
    if s["dataset_labels"]:
        lines.append(f"Labels provided by the dataset: {s['dataset_labels']}.")
    if s["duplicate_lines_flagged"]:
        lines.append(f"{s['duplicate_lines_flagged']:,} exact duplicate lines were flagged (not removed).")
    return "\n".join(lines)


def make_plots(df: pd.DataFrame, templates: pd.DataFrame, windows: pd.DataFrame, out_dir, top_n: int = 10) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    ok = df[df["parse_status"] != "failed"]

    sev = ok["severity"].value_counts().reindex(SEVERITY_ORDER).dropna()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(sev.index, sev.values, color="#4C78A8")
    ax.set_yscale("log"); ax.set_title("Severity distribution (log scale)"); ax.set_ylabel("log lines")
    paths.append(_save(fig, out / "severity_distribution.png"))

    top = templates.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([f"{r.event_id}: {r.event_template[:55]}" for r in top.itertuples()], top["count"], color="#59A14F")
    ax.set_xscale("log"); ax.set_title(f"Top {top_n} event templates"); ax.set_xlabel("count (log)")
    paths.append(_save(fig, out / "top_templates.png"))

    comp = ok["component"].value_counts().head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(comp.index.astype(str), comp.values, color="#F28E2B")
    ax.set_xscale("log"); ax.set_title("Most frequent components")
    paths.append(_save(fig, out / "top_components.png"))

    if len(windows):
        fig, ax = plt.subplots(figsize=(10, 3.8))
        series = [(s, windows[f"n_{s.lower()}"].to_numpy()) for s in SEVERITY_ORDER if windows[f"n_{s.lower()}"].sum() > 0]
        ax.stackplot(windows["window_start"], [v for _, v in series], labels=[s for s, _ in series])
        ax.legend(loc="upper right", fontsize=8); ax.set_title(f"Events per {summary_window(windows)} window by severity")
        fig.autofmt_xdate()
        paths.append(_save(fig, out / "events_over_time.png"))
    return paths


def summary_window(windows: pd.DataFrame) -> str:
    if len(windows) < 2:
        return "time"
    return str(windows["window_start"].iloc[1] - windows["window_start"].iloc[0])


def _save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
