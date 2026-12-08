"""Normalisation: severity vocabulary and timestamps -> one standard form.

Timestamps become float epoch seconds in UTC. A `ts_quality` flag says how much
to trust them:
  epoch       taken from a real unix epoch column in the log (BGL)
  assumed_utc the log has no time zone; we assumed UTC (OpenStack)
  missing     could not be parsed (record is kept, timestamp is NaN)
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

_MIN_EPOCH = 0
_MAX_EPOCH = 4_102_444_800  # year 2100: anything bigger is certainly not a log time
_FRACTION_RE = re.compile(r"[.,](\d+)$")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})(?:[.,](\d+))?$")
_date_cache: Dict[Tuple[str, str], float] = {}


def normalize_severity(raw: Optional[str], mapping: dict) -> str:
    """Map a raw severity to the canonical vocabulary; unknown -> UNKNOWN."""
    if not raw:
        return "UNKNOWN"
    return mapping.get(raw.strip().upper(), "UNKNOWN")


def _fraction(digits: str) -> float:
    return float("0." + digits)


def _midnight_epoch(date_text: str, fmt: str) -> float:
    key = (date_text, fmt)
    if key not in _date_cache:
        dt = datetime.strptime(date_text, fmt).replace(tzinfo=timezone.utc)
        _date_cache[key] = dt.timestamp()
    return _date_cache[key]


def build_timestamp(spec: dict, groups: dict) -> Tuple[float, str, Optional[str]]:
    """Return (epoch_seconds, ts_quality, error). epoch is NaN on failure."""
    kind = spec["kind"]
    try:
        if kind == "epoch+fraction":
            epoch = int(groups[spec["epoch_group"]])
            if not (_MIN_EPOCH <= epoch <= _MAX_EPOCH):
                return math.nan, "missing", f"epoch out of range: {epoch}"
            frac = 0.0
            m = _FRACTION_RE.search(groups.get(spec.get("string_group")) or "")
            if m:
                frac = _fraction(m.group(1))
            return round(epoch + frac, 6), "epoch", None

        if kind == "date+time":
            date_text = groups[spec["date_group"]]
            tm = _TIME_RE.match(groups[spec["time_group"]])
            if not tm:
                return math.nan, "missing", f"bad time: {groups[spec['time_group']]!r}"
            hh, mm, ss = int(tm.group(1)), int(tm.group(2)), int(tm.group(3))
            if hh > 23 or mm > 59 or ss > 60:
                return math.nan, "missing", f"time out of range: {hh}:{mm}:{ss}"
            frac = _fraction(tm.group(4)) if tm.group(4) else 0.0
            base = _midnight_epoch(date_text, spec["date_fmt"])
            return round(base + hh * 3600 + mm * 60 + ss + frac, 6), "assumed_utc", None

        return math.nan, "missing", f"unknown timestamp kind: {kind}"
    except (ValueError, KeyError, TypeError) as exc:
        return math.nan, "missing", f"timestamp error: {exc}"
