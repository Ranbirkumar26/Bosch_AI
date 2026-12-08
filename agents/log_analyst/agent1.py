"""Agent 1 public interface.

    from agent1 import run_agent1
    result = run_agent1("data/raw/BGL.log", dataset="bgl", max_lines=200_000, out_dir="outputs/bgl")
    result.events                 # Agent 2 / 3: structured events (DataFrame, schema in common/schema.py)
    result.templates              # Agent 2: event frequency table
    result.window_features()      # Agent 4: per-window aggregates
    result.template_matrix()      # Agent 4: window x template counts
    result.summary_text()         # Agent 5: human-readable summary
    result.evidence(severity="FATAL", limit=5)   # Agent 5: raw log lines as evidence

This full-schema path keeps every column (raw text, parameters ...) in memory, so use it for slices
up to a few hundred thousand lines. For the full 4.7M-line BGL file use handoff/data_prep.py (the run.py parse command)
(slim, streaming) - it reuses the same parsers and template extractor.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

from analytics import log_statistics as stats
from config.dataset_configs import get_config
from ingestion.log_loader import detect_dataset, iter_event_frames
from processing import cleaner
from processing.event_extractor import (TemplateExtractor, TemplateRegistry, annotate_events,
                                        build_template_table)

log = logging.getLogger(__name__)


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


@dataclass
class Agent1Result:
    dataset: str
    source_path: str
    events: pd.DataFrame
    templates: pd.DataFrame
    summary: dict
    window: str
    backend: str
    registry: TemplateRegistry
    _windows: Optional[pd.DataFrame] = field(default=None, repr=False)

    # ---- views for the other agents ------------------------------------------------------
    def window_features(self, freq: Optional[str] = None) -> pd.DataFrame:
        if freq is None or freq == self.window:
            if self._windows is None:
                self._windows = stats.window_counts(self.events, self.window)
            return self._windows
        return stats.window_counts(self.events, freq)

    def template_matrix(self, freq: Optional[str] = None, top_k: int = 30) -> pd.DataFrame:
        return stats.template_window_matrix(self.events, freq or self.window, top_k)

    def failures(self) -> pd.DataFrame:
        return self.events[self.events["parse_status"] != "success"]

    def get_events(self, severity=None, component=None, event_id=None, start=None, end=None,
                   limit: Optional[int] = None) -> pd.DataFrame:
        d = self.events
        if severity:
            d = d[d["severity"].isin([severity] if isinstance(severity, str) else severity)]
        if component:
            d = d[d["component"] == component]
        if event_id:
            d = d[d["event_id"] == event_id]
        if start is not None:
            d = d[d["timestamp"] >= _utc(start)]
        if end is not None:
            d = d[d["timestamp"] < _utc(end)]
        return d.head(limit) if limit else d

    def evidence(self, limit: int = 5, **filters) -> List[dict]:
        rows = self.get_events(limit=limit, **filters)
        return [{"log_id": f"L-{r.line_no}", "line_no": int(r.line_no),
                 "timestamp": None if pd.isna(r.timestamp) else r.timestamp.isoformat(),
                 "severity": r.severity, "component": r.component, "event_id": r.event_id,
                 "raw_message": r.raw_message} for r in rows.itertuples()]

    def summary_text(self) -> str:
        return stats.summary_text(self.summary)

    # ---- export ----------------------------------------------------------------------------
    def export(self, out_dir, plots: bool = True) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ev = self.events
        flat = ev.copy()
        flat["timestamp"] = flat["timestamp"].map(lambda t: None if pd.isna(t) else t.isoformat())
        for col in ("parameters", "fields"):
            flat[col] = flat[col].map(lambda d: json.dumps(d, ensure_ascii=False))
        flat.to_csv(out / "events.csv", index=False)
        ev.to_json(out / "events.jsonl", orient="records", lines=True, date_format="iso",
                   date_unit="us", force_ascii=False)
        self.templates.to_csv(out / "templates.csv", index=False)
        self.window_features().to_csv(out / "window_features.csv", index=False)
        self.template_matrix().to_csv(out / "template_window_matrix.csv", index=False)
        self.failures().to_csv(out / "parse_failures.csv", index=False)
        (out / "summary.json").write_text(json.dumps(self.summary, indent=2, default=str), encoding="utf-8")
        (out / "summary.txt").write_text(self.summary_text(), encoding="utf-8")
        self.registry.save(out / "templates_registry.json")
        if plots:
            stats.make_plots(self.events, self.templates, self.window_features(), out / "plots")
        return out


def run_agent1(path, dataset: Optional[str] = None, out_dir=None, max_lines: Optional[int] = None,
               skip_lines: int = 0, window: str = "5min", chunk_size: int = 100_000,
               drop_duplicates: bool = False, registry_path=None, backend: str = "auto",
               sim_th: float = 0.5, plots: bool = True) -> Agent1Result:
    ds = dataset or detect_dataset(path)
    cfg = get_config(ds)
    frames = list(iter_event_frames(path, ds, chunk_size, skip_lines, max_lines))
    if not frames:
        raise ValueError(f"{path}: no lines read")
    events = pd.concat(frames, ignore_index=True)
    log.info("parsed %d lines", len(events))

    events["is_duplicate"] = cleaner.mark_duplicates(events)
    registry = TemplateRegistry.load(registry_path) if registry_path else TemplateRegistry()
    extractor = TemplateExtractor(backend=backend, sim_th=sim_th, registry=registry)
    events, extractor = annotate_events(events, cfg, extractor)
    if drop_duplicates:
        events = cleaner.drop_flagged_duplicates(events)

    templates = build_template_table(events)
    windows = stats.window_counts(events, window)
    summary = stats.compute_summary(events, templates, windows, ds, str(path), window,
                                    meta={"max_lines": max_lines, "skip_lines": skip_lines,
                                          "template_backend": extractor.backend_name,
                                          "duplicates_dropped": bool(drop_duplicates)})
    result = Agent1Result(ds, str(path), events, templates, summary, window, extractor.backend_name,
                          extractor.registry, windows)
    if out_dir:
        result.export(out_dir, plots=plots)
    return result
