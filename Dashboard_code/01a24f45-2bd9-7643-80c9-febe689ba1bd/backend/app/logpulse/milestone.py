from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from backend.app.logpulse.schemas import (
    ArchitectureTier,
    CountPoint,
    MilestoneDashboard,
    MilestoneDataset,
    MilestoneSummary,
    ParserSample,
    PipelineTool,
    TrendBucket,
    WarningEventTemplate,
)

MilestoneDatasetId = Literal["hdfs", "openstack", "bgl"]

ROOT = Path(__file__).resolve().parents[3]
LOGHUB_ROOT = ROOT / "data" / "external" / "loghub"


@dataclass(frozen=True)
class DatasetFiles:
    dataset_id: MilestoneDatasetId
    name: str
    folder: str
    raw_filename: str
    structured_filename: str

    @property
    def raw_path(self) -> Path:
        return LOGHUB_ROOT / self.folder / self.raw_filename

    @property
    def structured_path(self) -> Path:
        return LOGHUB_ROOT / self.folder / self.structured_filename


DATASETS: dict[MilestoneDatasetId, DatasetFiles] = {
    "hdfs": DatasetFiles("hdfs", "HDFS", "HDFS", "HDFS_2k.log", "HDFS_2k.log_structured.csv"),
    "openstack": DatasetFiles(
        "openstack",
        "OpenStack",
        "OpenStack",
        "OpenStack_2k.log",
        "OpenStack_2k.log_structured.csv",
    ),
    "bgl": DatasetFiles("bgl", "BGL", "BGL", "BGL_2k.log", "BGL_2k.log_structured.csv"),
}

WARNING_LEVELS = {"WARN", "WARNING", "ERROR", "ERR", "CRITICAL", "FATAL", "SEVERE", "ALERT", "EMERG"}
INFO_LEVELS = {"INFO", "INFORMATION", "NOTICE"}


def build_milestone_dashboard(dataset_id: MilestoneDatasetId) -> MilestoneDashboard:
    files = DATASETS[dataset_id]
    raw_lines = _read_raw_lines(files.raw_path)
    rows = _read_structured_rows(files.structured_path)
    if not raw_lines or not rows:
        raise FileNotFoundError(f"Missing LogHub sample files for {files.name}.")

    enriched_rows = [_enrich_row(dataset_id, row, index) for index, row in enumerate(rows)]
    components = Counter(row["service_component"] for row in enriched_rows)
    info_count = sum(1 for row in enriched_rows if row["level"] in INFO_LEVELS)
    warning_error_count = sum(1 for row in enriched_rows if _is_warning_error(row["level"]))
    timestamps = [row["timestamp_value"] for row in enriched_rows if row["timestamp_value"] is not None]
    start_time = min(timestamps) if timestamps else None
    end_time = max(timestamps) if timestamps else None

    return MilestoneDashboard(
        dataset=MilestoneDataset(
            id=dataset_id,
            name=files.name,
            rawFilename=files.raw_filename,
            structuredFilename=files.structured_filename,
        ),
        summary=MilestoneSummary(
            totalLogLines=len(raw_lines),
            timeRangeCovered=_format_time_range(start_time, end_time),
            startTime=_format_timestamp(start_time),
            endTime=_format_timestamp(end_time),
            uniqueServicesComponents=len(components),
            infoCount=info_count,
            warningErrorCount=warning_error_count,
            infoWarningErrorRatio=_format_ratio(info_count, warning_error_count),
        ),
        rawStructuredSamples=_build_samples(raw_lines, enriched_rows),
        keyServices=[CountPoint(name=name, count=count) for name, count in components.most_common(8)],
        topWarningErrorEvents=_top_warning_error_events(enriched_rows),
        trends=_build_trends(enriched_rows),
        architecture=_architecture_tiers(),
        productionToolchain=_production_toolchain(),
    )


def _read_raw_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return [line.rstrip("\n") for line in handle]


def _read_structured_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle))


def _enrich_row(dataset_id: MilestoneDatasetId, row: dict[str, str], index: int) -> dict[str, object]:
    timestamp_text, timestamp_value = _timestamp_for_row(dataset_id, row)
    return {
        **row,
        "line_id": _int_or_default(row.get("LineId"), index + 1),
        "level": (row.get("Level") or "").upper(),
        "timestamp_text": timestamp_text,
        "timestamp_value": timestamp_value,
        "service_component": _service_component(dataset_id, row),
    }


def _timestamp_for_row(dataset_id: MilestoneDatasetId, row: dict[str, str]) -> tuple[str, datetime | None]:
    if dataset_id == "hdfs":
        date_text = row.get("Date", "")
        time_text = row.get("Time", "")
        try:
            value = datetime.strptime(f"{date_text}{time_text}", "%y%m%d%H%M%S")
            return value.strftime("%Y-%m-%d %H:%M:%S"), value
        except ValueError:
            return f"{date_text} {time_text}".strip(), None

    if dataset_id == "openstack":
        date_text = row.get("Date", "")
        time_text = row.get("Time", "")
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                value = datetime.strptime(f"{date_text} {time_text}", fmt)
                return value.strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip("."), value
            except ValueError:
                pass
        return f"{date_text} {time_text}".strip(), None

    time_text = row.get("Time", "")
    try:
        value = datetime.strptime(time_text, "%Y-%m-%d-%H.%M.%S.%f")
        return value.strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip("."), value
    except ValueError:
        return time_text, None


def _service_component(dataset_id: MilestoneDatasetId, row: dict[str, str]) -> str:
    if dataset_id == "bgl":
        return row.get("Node") or row.get("Component") or "unknown"
    return row.get("Component") or row.get("Type") or "unknown"


def _build_samples(raw_lines: list[str], rows: list[dict[str, object]]) -> list[ParserSample]:
    samples: list[ParserSample] = []
    for index, row in enumerate(rows[:5]):
        line_id = int(row["line_id"])
        raw = raw_lines[line_id - 1] if 0 <= line_id - 1 < len(raw_lines) else raw_lines[index]
        samples.append(
            ParserSample(
                lineId=line_id,
                raw=raw,
                timestamp=str(row["timestamp_text"]),
                component=str(row.get("Component") or row.get("service_component") or "unknown"),
                eventId=str(row.get("EventId") or "unknown"),
                content=str(row.get("Content") or ""),
                level=str(row.get("Level") or row.get("level") or "unknown"),
            )
        )
    return samples


def _top_warning_error_events(rows: list[dict[str, object]]) -> list[WarningEventTemplate]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        level = str(row["level"])
        if not _is_warning_error(level):
            continue
        key = (str(row.get("EventId") or "unknown"), str(row.get("EventTemplate") or "unknown"))
        grouped[key].append(level)

    ranked = sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True)[:5]
    return [
        WarningEventTemplate(
            eventId=event_id,
            eventTemplate=template,
            count=len(levels),
            levelMix=_level_mix(levels),
        )
        for (event_id, template), levels in ranked
    ]


def _build_trends(rows: list[dict[str, object]], bucket_count: int = 24) -> list[TrendBucket]:
    timestamps = [row["timestamp_value"] for row in rows if row["timestamp_value"] is not None]
    if not timestamps:
        return _row_order_trends(rows, bucket_count)

    start = min(timestamps)
    end = max(timestamps)
    span = (end - start).total_seconds()
    if span <= 0:
        return _row_order_trends(rows, bucket_count)

    buckets = [{"volume": 0, "warningError": 0} for _ in range(bucket_count)]
    for row in rows:
        timestamp = row["timestamp_value"]
        if timestamp is None:
            continue
        position = min(bucket_count - 1, int(((timestamp - start).total_seconds() / span) * bucket_count))
        buckets[position]["volume"] += 1
        if _is_warning_error(str(row["level"])):
            buckets[position]["warningError"] += 1

    step = span / bucket_count
    return [
        TrendBucket(
            bucket=index + 1,
            label=_compact_time_label(start + timedelta(seconds=step * index)),
            volume=bucket["volume"],
            warningError=bucket["warningError"],
        )
        for index, bucket in enumerate(buckets)
    ]


def _row_order_trends(rows: list[dict[str, object]], bucket_count: int) -> list[TrendBucket]:
    bucket_size = max(1, math.ceil(len(rows) / bucket_count))
    trends: list[TrendBucket] = []
    for index in range(0, len(rows), bucket_size):
        chunk = rows[index : index + bucket_size]
        trends.append(
            TrendBucket(
                bucket=len(trends) + 1,
                label=f"L{index + 1}",
                volume=len(chunk),
                warningError=sum(1 for row in chunk if _is_warning_error(str(row["level"]))),
            )
        )
    return trends[:bucket_count]


def _format_time_range(start: datetime | None, end: datetime | None) -> str:
    if not start or not end:
        return "Unknown"
    elapsed = end - start
    total_seconds = max(0, int(elapsed.total_seconds()))
    if total_seconds < 60:
        return f"{total_seconds}s"
    if total_seconds < 3600:
        return f"{total_seconds // 60}m {total_seconds % 60}s"
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    if hours < 24:
        return f"{hours}h {minutes}m"
    days, day_remainder = divmod(hours, 24)
    return f"{days}d {day_remainder}h"


def _format_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _compact_time_label(value: datetime) -> str:
    return value.strftime("%H:%M:%S")


def _format_ratio(info_count: int, warning_error_count: int) -> str:
    total = info_count + warning_error_count
    if total == 0:
        return "0% info / 0% warn-error"
    info_pct = (info_count / total) * 100
    warn_pct = (warning_error_count / total) * 100
    return f"{info_pct:.1f}% info / {warn_pct:.1f}% warn-error"


def _level_mix(levels: list[str]) -> str:
    counts = Counter(levels)
    return ", ".join(f"{level} {count}" for level, count in counts.most_common())


def _is_warning_error(level: str) -> bool:
    return level.upper() in WARNING_LEVELS


def _int_or_default(value: str | None, default: int) -> int:
    try:
        return int(value or "")
    except ValueError:
        return default


def _architecture_tiers() -> list[ArchitectureTier]:
    return [
        ArchitectureTier(
            name="Book",
            scope="Dataset-level context",
            agents=["Ingest", "Parser", "Evaluator"],
            output="Dataset summary, global baselines, dataset health",
        ),
        ArchitectureTier(
            name="Page",
            scope="Window-level behavior",
            agents=["Sequence model", "Trend model"],
            output="Service bursts, volume shifts, error clusters",
        ),
        ArchitectureTier(
            name="Line",
            scope="Line-level evidence",
            agents=["Template matcher", "Line localizer"],
            output="LineStart, lineEnd, event template evidence",
        ),
    ]


def _production_toolchain() -> list[PipelineTool]:
    return [
        PipelineTool(
            name="Vector",
            stage="Collection and transforms",
            role="Parses raw logs, masks sensitive fields, enriches records, and ships structured events into Kafka.",
            output="Parsed and masked log events ready for streaming",
        ),
        PipelineTool(
            name="Kafka",
            stage="Streaming backbone",
            role="Handles high-volume log firehose, replay, partitioning, and decoupled consumers for ingestion and analytics.",
            output="Durable log stream with replay and consumer groups",
        ),
        PipelineTool(
            name="Elasticsearch",
            stage="Search and storage",
            role="Indexes structured logs for filtering, aggregations, dashboards, and retrieval over historical incidents.",
            output="Searchable logs and retrieval-ready incident documents",
        ),
        PipelineTool(
            name="RAG",
            stage="Natural language analysis",
            role="Uses retrieved Elasticsearch evidence to answer questions, explain incidents, and cite source log lines.",
            output="Evidence-cited answers, incident summaries, and analyst queries",
        ),
    ]
