"""Log ingestion: stream a file, pick the right parser, yield DataFrame chunks.

* Works on .log/.txt/.csv-style text files and .gz files.
* Streams line by line (constant memory) and builds frames in chunks.
* Bad bytes are replaced (not fatal) and counted by the caller via U+FFFD.
* `skip_lines` / `max_lines` let you work on a slice of a huge file.
"""
from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pandas as pd

from common.schema import EVENT_COLUMNS
from config.dataset_configs import DATASETS
from parsers import get_parser
from processing import cleaner

log = logging.getLogger(__name__)


def open_text(path):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace", newline="")
    return open(p, "r", encoding="utf-8", errors="replace", newline="")


def iter_lines(path, skip_lines: int = 0, max_lines: Optional[int] = None) -> Iterator[Tuple[int, str]]:
    """Yield (1-based line number, line without newline)."""
    with open_text(path) as fh:
        for n, line in enumerate(fh, start=1):
            if n <= skip_lines:
                continue
            if max_lines is not None and n > skip_lines + max_lines:
                break
            yield n, line.rstrip("\r\n")


def detect_dataset(path, sample_lines: int = 200, min_ratio: float = 0.8) -> str:
    """Try every dataset regex on the first lines; the best match wins."""
    lines: List[str] = []
    for _, line in iter_lines(path):
        cleaned = cleaner.clean_line(line)
        if cleaned:
            lines.append(cleaned)
        if len(lines) >= sample_lines:
            break
    if not lines:
        raise ValueError(f"{path}: file is empty, cannot detect dataset")
    best_name, best_ratio = None, 0.0
    for name, cfg in DATASETS.items():
        rx = re.compile(cfg.line_regex)
        ratio = sum(bool(rx.match(l)) for l in lines) / len(lines)
        if ratio > best_ratio:
            best_name, best_ratio = name, ratio
    if best_name is None or best_ratio < min_ratio:
        raise ValueError(
            f"{path}: no supported dataset matched (best={best_name}, ratio={best_ratio:.2f}). "
            f"Pass dataset explicitly. Supported: {sorted(DATASETS)}"
        )
    log.info("Detected dataset %s (%.0f%% of sample lines match)", best_name, 100 * best_ratio)
    return best_name


def records_to_frame(records: List[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records, columns=EVENT_COLUMNS)
    ts = pd.to_datetime(df["timestamp_epoch"], unit="s", utc=True).dt.round("us")  # drop float noise
    df.insert(2, "timestamp", ts)
    return df


def iter_event_frames(
    path,
    dataset: Optional[str] = None,
    chunk_size: int = 100_000,
    skip_lines: int = 0,
    max_lines: Optional[int] = None,
) -> Iterator[pd.DataFrame]:
    ds = dataset or detect_dataset(path)
    parser = get_parser(ds, source_file=str(path))
    batch: List[dict] = []
    for n, line in iter_lines(path, skip_lines, max_lines):
        batch.append(parser.parse_line(line, n))
        if len(batch) >= chunk_size:
            yield records_to_frame(batch)
            batch = []
    if batch:
        yield records_to_frame(batch)


def fetch_lines(path, line_nos) -> dict:
    """Return {line_no: raw line} for the requested line numbers (one streaming pass)."""
    wanted = set(int(n) for n in line_nos)
    found: dict = {}
    if not wanted:
        return found
    last = max(wanted)
    for n, line in iter_lines(path):
        if n in wanted:
            found[n] = line
        if n >= last:
            break
    return found
