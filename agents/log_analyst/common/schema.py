"""The shared event schema produced by Agent 1 and consumed by Agents 2-5.

One row == one input log line. Nothing is dropped: lines that cannot be parsed
are kept with parse_status="failed" and their raw text.

Parsed vs inferred
------------------
* PARSED   : read directly from the line by regex (timestamp, component, severity_raw,
             source, `fields`, label).
* NORMALISED: deterministic rewrite of a parsed value (severity, timestamp_epoch).
* INFERRED : produced by an algorithm (event_id, event_template, `parameters`).
"""
from __future__ import annotations

from typing import Any, Dict

EVENT_COLUMNS = [
    "dataset",
    "line_no",
    "source_file",
    "timestamp_epoch",  # float seconds since epoch (UTC); NaN when missing
    "ts_quality",  # epoch | assumed_utc | missing
    "source",  # host / node / log file that emitted the line
    "component",  # service / subsystem name
    "severity",  # normalised: DEBUG INFO WARNING ERROR FATAL UNKNOWN
    "severity_raw",  # exactly as written in the log
    "process_id",
    "session_id",  # dataset-specific grouping id (BGL: node, OpenStack: instance uuid)
    "event_id",  # INFERRED: stable id of the event template (E1, E2, ...)
    "event_template",  # INFERRED: template with <*> placeholders
    "message",  # PARSED: free-text part of the line
    "parameters",  # INFERRED: {"p1": ..., "p2": ...} values that filled the <*> slots
    "fields",  # PARSED: dataset-specific named values (request_id, response_time_s, ...)
    "raw_message",  # the complete original line (newline stripped only)
    "label",  # dataset-provided label: normal | abnormal | None  (never invented)
    "label_scope",  # line | file | None
    "label_detail",  # original label text (e.g. BGL alert category)
    "parse_status",  # success | partial | failed
    "parse_error",
    "is_duplicate",  # True for exact repeats of an earlier identical line (flag only)
]


def new_record(dataset: str, line_no: int, raw: str, source_file: str | None) -> Dict[str, Any]:
    """A fully-populated record with safe defaults."""
    return {
        "dataset": dataset,
        "line_no": line_no,
        "source_file": source_file,
        "timestamp_epoch": float("nan"),
        "ts_quality": "missing",
        "source": None,
        "component": None,
        "severity": "UNKNOWN",
        "severity_raw": None,
        "process_id": None,
        "session_id": None,
        "event_id": None,
        "event_template": None,
        "message": None,
        "parameters": {},
        "fields": {},
        "raw_message": raw,
        "label": None,
        "label_scope": None,
        "label_detail": None,
        "parse_status": "failed",
        "parse_error": None,
        "is_duplicate": False,
    }
