"""Configuration-driven dataset definitions for LogPulse Agent 1.

Everything that differs between log formats lives here (line regex, how to
build a timestamp, severity vocabulary, label rules, extra masking rules).
Adding Hadoop later means adding one more DatasetConfig plus a small parser
subclass; no pipeline code changes.

All field layouts below were checked against the real 2k sample files in the
LogHub repository (BGL_2k.log, OpenStack_2k.log) and the LogHub structured CSVs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

# --------------------------------------------------------------------------
# Masking rules used before template mining. Each regex replaces *variable*
# substrings with the wildcard "<*>" so that Drain groups messages that only
# differ in IDs, IPs or numbers. Patterns never span whitespace, so the token
# count of a message is unchanged by masking.
# --------------------------------------------------------------------------
COMMON_MASKS: Tuple[str, ...] = (
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",  # UUID
    r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b",  # IPv4 with optional :port
    r"\b0x[0-9a-fA-F]+\b",  # hex literal
    r"\b[0-9a-f]{32}\b",  # 32-char hex ids (OpenStack tenant/user ids)
    r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])",  # stand-alone integers / decimals
)

# --------------------------------------------------------------------------
# Severity vocabulary -> canonical levels.
# The raw value is ALWAYS kept in `severity_raw`.
# ASSUMPTIONS (not stated by the datasets): SEVERE -> ERROR, FAILURE -> FATAL.
# --------------------------------------------------------------------------
SEVERITY_MAP = {
    "DEBUG": "DEBUG",
    "TRACE": "DEBUG",
    "INFO": "INFO",
    "NOTICE": "INFO",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "ERROR": "ERROR",
    "ERR": "ERROR",
    "SEVERE": "ERROR",
    "CRITICAL": "FATAL",
    "FATAL": "FATAL",
    "FAILURE": "FATAL",
}


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    description: str
    line_regex: str  # must expose named groups: level, component, content (+ dataset specific)
    timestamp: dict  # recipe understood by processing.normalizer.build_timestamp
    severity_map: dict
    extra_masks: Tuple[str, ...] = ()
    # (regex on the *file name*, label) pairs; scope is "file". Only used when a
    # dataset's labels are defined per file (e.g. OpenStack abnormal vs normal files).
    label_by_filename: Tuple[Tuple[str, str], ...] = ()


BGL = DatasetConfig(
    name="bgl",
    description="Blue Gene/L supercomputer log (LogHub BGL). Per-line alert label in first column.",
    # <label> <unix epoch> <date> <node> <timestamp string> <node> <type> <component> <level> <content>
    line_regex=(
        r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\d{4}\.\d{2}\.\d{2}) (?P<node>\S+) "
        r"(?P<time>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+) (?P<node_repeat>\S+) "
        r"(?P<type>\S+) (?P<component>\S+) (?P<level>\S+)(?: (?P<content>.*))?$"
    ),
    # unix epoch is authoritative (UTC). The string timestamp is local time
    # (it is 7h behind the epoch in the sample), so we only use its microseconds.
    timestamp={"kind": "epoch+fraction", "epoch_group": "epoch", "string_group": "time"},
    severity_map=SEVERITY_MAP,
    extra_masks=(
        # BG/L hardware locations such as R02-M1-N0-C:J12-U11 or R23-M0-NA-C:J05-U01
        r"\bR[0-9A-Z]{2}-M\d(?:-[A-Z0-9]+)*(?::J\d+-U\d+)?\b",
    ),
)

OPENSTACK = DatasetConfig(
    name="openstack",
    description="OpenStack (nova/neutron/...) infrastructure log (LogHub OpenStack).",
    # <log record file> <date> <time> <pid> <LEVEL> <component> [<request ids>] <content>
    line_regex=(
        r"^(?P<logfile>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}\.\d+) "
        r"(?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>\S+) "
        r"(?:\[(?P<addr>[^\]]*)\] )?(?P<content>.*)$"
    ),
    # The logs carry no time zone. We treat them as UTC and mark ts_quality accordingly.
    timestamp={
        "kind": "date+time",
        "date_group": "date",
        "time_group": "time",
        "date_fmt": "%Y-%m-%d",
        "assumed_tz": "UTC",
    },
    severity_map=SEVERITY_MAP,
    # Comma-separated client IP lists ("10.11.10.1,10.11.10.2") must become ONE wildcard.
    extra_masks=(r"\b\d{1,3}(?:\.\d{1,3}){3}(?:,\d{1,3}(?:\.\d{1,3}){3})+\b",),
    # File names taken from AIT-AECID's openstack_parse.py (LogHub version of the dataset).
    label_by_filename=(
        (r"openstack_abnormal", "abnormal"),
        (r"openstack_normal", "normal"),
    ),
)

DATASETS = {cfg.name: cfg for cfg in (BGL, OPENSTACK)}


def get_config(name: str) -> DatasetConfig:
    key = (name or "").strip().lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Supported: {sorted(DATASETS)}")
    return DATASETS[key]
