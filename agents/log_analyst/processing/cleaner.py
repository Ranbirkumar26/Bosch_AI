"""Cleaning helpers. They never delete information from `raw_message`.

* clean_line         : fix encoding/whitespace noise on the text we PARSE.
* collapse_whitespace: single spaces, used before template mining.
* mark_duplicates    : FLAGS exact repeated lines (is_duplicate); dropping is optional.
"""
from __future__ import annotations

import re

import pandas as pd

# Control characters except TAB; BOM; NUL.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")


def clean_line(raw: str) -> str:
    """Strip BOM / control characters / surrounding whitespace for parsing."""
    if raw is None:
        return ""
    text = raw.replace("﻿", "")
    text = _CONTROL_RE.sub("", text)
    return text.strip()


def collapse_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text).strip() if text else ""


def mark_duplicates(df: pd.DataFrame) -> pd.Series:
    """True for a line that is byte-identical (whole raw line) to an earlier one.

    Failed/blank lines are excluded: many blank lines are identical and are not
    "duplicate events". Only the 2nd, 3rd... copies are flagged.
    """
    ok = df["parse_status"] != "failed"
    dup = pd.Series(False, index=df.index)
    dup[ok] = df.loc[ok].duplicated(subset=["raw_message"], keep="first")
    return dup


def drop_flagged_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[~df["is_duplicate"]].reset_index(drop=True)
