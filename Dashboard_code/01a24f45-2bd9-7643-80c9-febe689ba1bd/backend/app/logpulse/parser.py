from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable

from backend.app.logpulse.schemas import ParsedLogLine, Severity

SEVERITY_RE = re.compile(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|ERR|CRITICAL|FATAL)\b", re.I)
ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z)?\b"
)
BGL_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+\b")
COMPONENT_RE = re.compile(r"\b(?:nova|neutron|cinder|keystone|glance|hdfs|datanode|namenode|kernel|compute)[-\w:./]*\b", re.I)
SESSION_RE = re.compile(r"\b(?:req-[a-z0-9-]+|blk_-?\d+|session[_:-]?[a-z0-9-]+|trace[_:-]?[a-z0-9-]+)\b", re.I)
METRIC_RE = re.compile(r"\b(cpu|memory|latency|response_time|disk|iops)[_ -]?(?:pct|ms|utilization|used)?[=: ]+([0-9]+(?:\.[0-9]+)?)", re.I)


def parse_log_text(content: str) -> list[ParsedLogLine]:
    if not content.strip():
        return []
    if _looks_like_jsonl(content):
        return list(_parse_jsonl(content))
    if _looks_like_csv(content):
        return list(_parse_csv(content))
    return list(_parse_raw_lines(content.splitlines()))


def normalize_template(message: str) -> str:
    value = message.lower()
    value = re.sub(r"\b\d{4}-\d{2}-\d{2}[ t-]\d{2}[:.]\d{2}[:.]\d{2}(?:[.,]\d+)?z?\b", "<ts>", value)
    value = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", value)
    value = re.sub(r"\b[0-9a-f]{8,}\b", "<hex>", value)
    value = re.sub(r"\b(?:req-[a-z0-9-]+|blk_-?\d+|session[_:-]?[a-z0-9-]+|trace[_:-]?[a-z0-9-]+)\b", "<session>", value)
    value = re.sub(r"/[a-z0-9_./-]+", "<path>", value)
    value = re.sub(r"\b\d+(?:\.\d+)?\b", "<num>", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value or "<empty>"


def _looks_like_jsonl(content: str) -> bool:
    first = _first_non_empty_line(content)
    return bool(first and first.startswith("{"))


def _looks_like_csv(content: str) -> bool:
    first = _first_non_empty_line(content)
    if not first or "," not in first:
        return False
    lowered = first.lower()
    return "message" in lowered or "timestamp" in lowered or "level" in lowered


def _first_non_empty_line(content: str) -> str | None:
    for line in content.splitlines():
        if line.strip():
            return line.strip()
    return None


def _parse_jsonl(content: str) -> Iterable[ParsedLogLine]:
    for idx, raw in enumerate(content.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            yield _parse_raw_line(idx, raw)
            continue
        yield _from_mapping(idx, raw, payload)


def _parse_csv(content: str) -> Iterable[ParsedLogLine]:
    reader = csv.DictReader(io.StringIO(content))
    for idx, row in enumerate(reader, start=2):
        raw = ",".join(row.get(key, "") or "" for key in reader.fieldnames or [])
        yield _from_mapping(idx, raw, row)


def _from_mapping(idx: int, raw: str, row: dict[str, object]) -> ParsedLogLine:
    lower = {str(k).lower(): v for k, v in row.items()}
    message = str(
        lower.get("message")
        or lower.get("msg")
        or lower.get("event")
        or lower.get("log")
        or raw
    )
    severity = _normalize_severity(str(lower.get("level") or lower.get("severity") or ""))
    timestamp = _string_or_none(lower.get("timestamp") or lower.get("time") or lower.get("date"))
    service = _string_or_none(lower.get("service") or lower.get("source"))
    component = _string_or_none(lower.get("component") or lower.get("host") or lower.get("node"))
    session_id = _string_or_none(lower.get("session_id") or lower.get("trace_id") or lower.get("block_id"))
    metric_name = _string_or_none(lower.get("metric") or lower.get("metric_name"))
    metric_value = _float_or_none(lower.get("value") or lower.get("metric_value"))
    if not timestamp:
        timestamp = _extract_timestamp(raw)
    if not session_id:
        session_id = _extract_session(message) or _extract_session(raw)
    if not component:
        component = _extract_component(raw)
    return ParsedLogLine(
        original_line_no=idx,
        raw=raw,
        timestamp=timestamp,
        service=service,
        component=component,
        severity=severity,
        message=message,
        template=str(lower.get("template_id") or lower.get("template") or normalize_template(message)),
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
    )


def _parse_raw_lines(lines: list[str]) -> Iterable[ParsedLogLine]:
    for idx, raw in enumerate(lines, start=1):
        yield _parse_raw_line(idx, raw)


def _parse_raw_line(idx: int, raw: str) -> ParsedLogLine:
    severity = _normalize_severity(_match_text(SEVERITY_RE, raw))
    timestamp = _extract_timestamp(raw)
    component = _extract_component(raw)
    session_id = _extract_session(raw)
    metric_name, metric_value = _extract_metric(raw)
    message = raw.strip()
    return ParsedLogLine(
        original_line_no=idx,
        raw=raw,
        timestamp=timestamp,
        service=_service_from_text(raw),
        component=component,
        severity=severity,
        message=message,
        template=normalize_template(message),
        session_id=session_id,
        metric_name=metric_name,
        metric_value=metric_value,
    )


def _normalize_severity(value: str | None) -> Severity:
    normalized = (value or "").strip().lower()
    if normalized in {"fatal", "critical"}:
        return "critical"
    if normalized in {"error", "err"}:
        return "error"
    if normalized in {"warn", "warning"}:
        return "warning"
    if normalized == "debug":
        return "debug"
    return "info"


def _extract_timestamp(raw: str) -> str | None:
    return _match_text(ISO_TS_RE, raw) or _match_text(BGL_TS_RE, raw)


def _extract_component(raw: str) -> str | None:
    return _match_text(COMPONENT_RE, raw)


def _extract_session(raw: str) -> str | None:
    return _match_text(SESSION_RE, raw)


def _extract_metric(raw: str) -> tuple[str | None, float | None]:
    match = METRIC_RE.search(raw)
    if not match:
        return None, None
    return match.group(1).lower(), float(match.group(2))


def _service_from_text(raw: str) -> str | None:
    lowered = raw.lower()
    for service in ("nova", "neutron", "cinder", "keystone", "glance", "hdfs", "bgl"):
        if service in lowered:
            return service
    return None


def _match_text(pattern: re.Pattern[str], raw: str) -> str | None:
    match = pattern.search(raw)
    return match.group(0) if match else None


def _string_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float_or_none(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
