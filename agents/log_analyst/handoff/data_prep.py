"""Slim, streaming BGL preparation for the hand-off files (works on the full 4.7M-line file).

Why a separate path from agent1.run_agent1? Keeping raw text + dict columns for 4.7M rows needs
many GB of RAM. Here each chunk is parsed with the SAME parser, reduced to a few compact columns,
and messages are replaced by an integer code of their MASKED form. Drain/MiniDrain then runs only on
the unique masked messages. Raw text is re-read from the source file only for the few lines we cite
as evidence (ingestion.log_loader.fetch_lines).

Output table columns (one row per log line, labels kept for EVALUATION ONLY):
  line_no, ts_epoch, node, rack, component, severity, is_error,
  is_alert, alert_tag, parse_ok, code, tid (event id), ts
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config.dataset_configs import get_config
from ingestion.log_loader import iter_event_frames
from processing.event_extractor import Masker, TemplateExtractor, TemplateRegistry

log = logging.getLogger(__name__)
_RACK = r"^(R[0-9A-Z]{2})"
ERROR_LEVELS = {"ERROR", "FATAL"}  # canonical levels (SEVERE -> ERROR, FAILURE -> FATAL)


def build_bgl_table(path, max_lines: Optional[int] = None, skip_lines: int = 0, chunk_size: int = 200_000,
                    backend: str = "auto", sim_th: float = 0.5, registry_path=None
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    cfg = get_config("bgl")
    masker = Masker(cfg)
    code_of: Dict[str, int] = {}
    first_msg: Dict[int, str] = {}
    parts = []
    total_lines = 0
    for frame in iter_event_frames(path, "bgl", chunk_size, skip_lines, max_lines):
        total_lines += len(frame)
        msgs = frame["message"].fillna("")
        masked = msgs.map(masker)
        codes = masked.map(lambda m: code_of.setdefault(m, len(code_of))).astype("int32")
        firsts = pd.DataFrame({"c": codes.to_numpy(), "m": msgs.to_numpy()}).drop_duplicates("c")
        for c, m in zip(firsts["c"].tolist(), firsts["m"].tolist()):
            first_msg.setdefault(c, m)
        parts.append(pd.DataFrame({
            "line_no": frame["line_no"].astype("int64").to_numpy(),
            "ts_epoch": frame["timestamp_epoch"].to_numpy(),
            "node": frame["source"].to_numpy(),
            "rack": frame["source"].str.extract(_RACK)[0].fillna("UNKNOWN").to_numpy(),
            "component": frame["component"].to_numpy(),
            "log_type": frame["fields"].map(lambda d: d.get("log_type") if isinstance(d, dict) else None).to_numpy(),
            "midplane": frame["fields"].map(lambda d: d.get("midplane") if isinstance(d, dict) else None).to_numpy(),
            "severity": frame["severity"].to_numpy(),
            "is_alert": (frame["label"] == "abnormal").to_numpy(),
            "alert_tag": frame["label_detail"].to_numpy(),
            "parse_ok": (frame["parse_status"] != "failed").to_numpy(),
            "message": msgs.where(frame["parse_status"] != "failed", frame["raw_message"]).to_numpy(),
            "code": codes.to_numpy(),
        }))
        log.info("parsed %d lines, %d unique masked messages so far", total_lines, len(code_of))
    if not parts:
        raise ValueError(f"{path}: no lines read")
    table = pd.concat(parts, ignore_index=True)
    del parts

    masked_list = sorted(code_of, key=code_of.get)  # index == code
    registry = TemplateRegistry.load(registry_path) if registry_path and Path(registry_path).exists() else TemplateRegistry()
    extractor = TemplateExtractor(backend=backend, sim_th=sim_th, registry=registry)
    extractor.fit(masked_list)
    assigned = [extractor.assign(m) for m in masked_list]
    eid_of_code = np.array([a[0] for a in assigned], dtype=object)
    tpl_of_eid: Dict[str, str] = {}
    example_of_eid: Dict[str, str] = {}
    for code, (eid, tpl) in enumerate(assigned):
        tpl_of_eid.setdefault(eid, tpl)
        example_of_eid.setdefault(eid, first_msg.get(code, ""))

    table["tid"] = pd.Categorical(eid_of_code[table["code"].to_numpy()])
    table.loc[~table["parse_ok"], "tid"] = np.nan
    table["is_error"] = table["severity"].isin(ERROR_LEVELS)
    table["is_repeat"] = table.duplicated(["ts_epoch", "node", "code"]) & table["parse_ok"]
    table["ts"] = pd.to_datetime(table["ts_epoch"], unit="s", utc=True)

    g = table.groupby("tid", observed=True).agg(count=("code", "size"), alert_count=("is_alert", "sum"))
    templates = g.reset_index().rename(columns={"tid": "event_id"})
    templates["event_template"] = templates["event_id"].map(tpl_of_eid)
    templates["alert_share"] = templates["alert_count"] / templates["count"]
    templates["example_message"] = templates["event_id"].map(example_of_eid)
    templates = templates.sort_values("count", ascending=False).reset_index(drop=True)

    ok = table[table["parse_ok"] & table["ts_epoch"].notna()]
    span_days = (ok["ts_epoch"].max() - ok["ts_epoch"].min()) / 86400 if len(ok) else 0
    profile = {
        "source_path": str(path),
        "lines_read": int(total_lines),
        "parse_failures": int((~table["parse_ok"]).sum()),
        "parse_failure_rate": float((~table["parse_ok"]).mean()),
        "span_days": round(float(span_days), 2),
        "start": None if ok.empty else str(ok["ts"].min()),
        "end": None if ok.empty else str(ok["ts"].max()),
        "alert_lines": int(table["is_alert"].sum()),
        "alert_pct": round(100 * float(table["is_alert"].mean()), 3),
        "alert_tags": {k: int(v) for k, v in table.loc[table["is_alert"], "alert_tag"].value_counts().head(15).items()},
        "n_racks": int((table["rack"].nunique() - (1 if (table["rack"] == "UNKNOWN").any() else 0))),
        "unknown_rack_lines": int((table["rack"] == "UNKNOWN").sum()),
        "severity_counts": {k: int(v) for k, v in table["severity"].value_counts().items()},
        "unique_masked_messages": int(len(masked_list)),
        "n_templates": int(len(templates)),
        "template_backend": extractor.backend_name,
        "exact_duplicate_lines_flagged": int(table["is_repeat"].sum()),
        "duplicates_removed": False,
    }
    if registry_path:
        extractor.registry.save(registry_path)
    log.info("profile: %s", json.dumps({k: profile[k] for k in ("lines_read", "span_days", "alert_pct", "n_templates")}))
    return table, templates, profile


# --------------------------------------------------------------------------------------------
def save_table(table: pd.DataFrame, templates: pd.DataFrame, profile: Dict, out_dir,
               gap_min: int = 30, scope: str = "rack", freq_min: int = 5) -> Path:
    """Write the hand-off files (logs / windows / failure_episodes / profile) - see handoff/contract.py."""
    from handoff.contract import write_contract

    return write_contract(table, templates, profile, out_dir, gap_min, scope, freq_min)
