from __future__ import annotations

from collections import Counter, defaultdict

from backend.app.logpulse.schemas import (
    DatasetExploration,
    DatasetSummary,
    LogLineView,
    ParsedLogLine,
)


def explore_dataset(dataset: DatasetSummary, lines: list[ParsedLogLine]) -> DatasetExploration:
    services = Counter(line.service or "unknown" for line in lines)
    components = Counter(line.component or "unknown" for line in lines)
    severities = Counter(line.severity for line in lines)
    templates = Counter(line.template for line in lines)
    sessions = {line.session_id for line in lines if line.session_id}
    metrics: dict[str, list[float]] = defaultdict(list)
    for line in lines:
        if line.metric_name and line.metric_value is not None:
            metrics[line.metric_name].append(line.metric_value)

    fields = ["original_line_no", "raw", "severity", "message", "template"]
    optional_fields = {
        "timestamp": any(line.timestamp for line in lines),
        "service": any(line.service for line in lines),
        "component": any(line.component for line in lines),
        "session_id": any(line.session_id for line in lines),
        "metric_name": any(line.metric_name for line in lines),
        "metric_value": any(line.metric_value is not None for line in lines),
    }
    fields.extend(name for name, present in optional_fields.items() if present)

    return DatasetExploration(
        dataset=dataset,
        parsedLineCount=len(lines),
        fields=fields,
        services=_top_counts(services),
        components=_top_counts(components),
        severities=dict(severities),
        eventTemplates=_top_counts(templates, limit=12),
        metrics=[
            {
                "name": name,
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
            }
            for name, values in sorted(metrics.items())
        ],
        sessionCount=len(sessions),
        sampleLines=[
            LogLineView(
                originalLineNo=line.original_line_no,
                raw=line.raw,
                severity=line.severity,
            )
            for line in lines[:8]
        ],
    )


def _top_counts(counter: Counter[str], limit: int = 10) -> list[dict[str, int | str]]:
    return [{"name": name, "count": count} for name, count in counter.most_common(limit)]
