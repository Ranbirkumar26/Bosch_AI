from __future__ import annotations

import math
import statistics
import time
from collections import Counter, defaultdict
from itertools import count

from backend.app.logpulse.schemas import AgentRunResult, Evidence, ParsedLogLine

_evidence_seq = count(1)

WEIGHTS = {
    "signature": 1.2,
    "temporal": 1.0,
    "statistical": 0.85,
    "contextual": 0.65,
    "line": 1.1,
}

SEVERITY_SCORE = {
    "debug": 0.05,
    "info": 0.08,
    "warning": 0.45,
    "error": 0.78,
    "critical": 1.0,
}


def make_evidence(
    agent: str,
    kind: str,
    strength: float,
    quality: float,
    line_start: int,
    line_end: int,
    message: str,
    excerpt: str,
    source_dataset: str,
    model_name: str,
) -> Evidence:
    return Evidence(
        id=f"ev_{next(_evidence_seq)}",
        agent=agent,  # type: ignore[arg-type]
        kind=kind,  # type: ignore[arg-type]
        strength=max(0.0, min(1.0, strength)),
        quality=max(0.0, min(1.0, quality)),
        weight=WEIGHTS[kind],
        lineStart=max(1, line_start),
        lineEnd=max(line_start, line_end),
        message=message,
        excerpt=excerpt[:500],
        sourceDataset=source_dataset,
        modelName=model_name,
    )


class BaseAgent:
    name: str
    model_name: str
    training_mode = "dataset_fit"

    def run(self, lines: list[ParsedLogLine], dataset_source: str) -> AgentRunResult:
        started = time.perf_counter()
        evidence = self._run(lines, dataset_source)
        duration = int((time.perf_counter() - started) * 1000)
        warnings: list[str] = []
        if duration > 2500:
            warnings.append(f"{self.name} took {duration}ms")
        return AgentRunResult(
            agent=self.name,  # type: ignore[arg-type]
            modelName=self.model_name,
            trainingMode=self.training_mode,
            evidence=evidence,
            warnings=warnings,
        )

    def _run(self, lines: list[ParsedLogLine], dataset_source: str) -> list[Evidence]:
        raise NotImplementedError


class OpenStackSequenceAgent(BaseAgent):
    name = "openstack_sequence"
    model_name = "openstack-sequence-fast-v1"

    motifs = {
        "nova_boot_failure": [
            "request",
            "scheduler",
            "libvirt",
            "timeout",
            "instance_error",
        ],
        "neutron_port_failure": [
            "port",
            "binding",
            "dhcp",
            "failed",
        ],
        "rabbitmq_backpressure": [
            "rpc",
            "timeout",
            "unavailable",
        ],
    }

    def _run(self, lines: list[ParsedLogLine], dataset_source: str) -> list[Evidence]:
        evidence: list[Evidence] = []
        sessions: dict[str, list[ParsedLogLine]] = defaultdict(list)
        for line in lines:
            key = line.session_id or f"{line.component or line.service or 'unknown'}:{line.original_line_no // 50}"
            sessions[key].append(line)

        for session_lines in sessions.values():
            lowered = " ".join(line.raw.lower() for line in session_lines)
            for motif, terms in self.motifs.items():
                matched = [term for term in terms if term in lowered]
                severity_signal = max(SEVERITY_SCORE[line.severity] for line in session_lines)
                ratio = len(matched) / len(terms)
                if ratio >= 0.45 and severity_signal >= 0.45:
                    start = session_lines[0].original_line_no
                    end = session_lines[-1].original_line_no
                    excerpt = "\n".join(line.raw for line in session_lines[-6:])
                    evidence.append(
                        make_evidence(
                            self.name,
                            "signature",
                            0.35 + ratio * 0.55,
                            min(1.0, 0.5 + severity_signal * 0.4),
                            start,
                            end,
                            f"Matched {motif} sequence terms: {', '.join(matched)}.",
                            excerpt,
                            dataset_source,
                            self.model_name,
                        )
                    )
        return sorted(evidence, key=lambda item: item.strength * item.quality, reverse=True)[:12]


class OpenStackTimeSeriesAgent(BaseAgent):
    name = "openstack_timeseries"
    model_name = "openstack-timeseries-robust-v1"

    def _run(self, lines: list[ParsedLogLine], dataset_source: str) -> list[Evidence]:
        if not lines:
            return []
        window_size = max(10, min(40, len(lines) // 8 or 10))
        buckets: list[tuple[int, int, int, int, int]] = []
        for start in range(0, len(lines), window_size):
            chunk = lines[start : start + window_size]
            errors = sum(1 for line in chunk if line.severity in {"error", "critical"})
            warnings = sum(1 for line in chunk if line.severity == "warning")
            criticals = sum(1 for line in chunk if line.severity == "critical")
            buckets.append((start, chunk[0].original_line_no, chunk[-1].original_line_no, errors + warnings, criticals))
        scores = [score for _, _, _, score, _ in buckets]
        median = statistics.median(scores) if scores else 0
        mad = statistics.median([abs(score - median) for score in scores]) if scores else 0
        scale = max(1.0, 1.4826 * mad)
        evidence: list[Evidence] = []
        for start_idx, line_start, line_end, score, criticals in buckets:
            robust_z = abs(score - median) / scale
            if robust_z >= 2.2 or (criticals and score >= 2):
                chunk = lines[start_idx : start_idx + window_size]
                excerpt = "\n".join(line.raw for line in chunk if line.severity in {"warning", "error", "critical"})[:500]
                evidence.append(
                    make_evidence(
                        self.name,
                        "statistical",
                        min(1.0, robust_z / 5.0 + criticals * 0.2),
                        0.78 if line_end - line_start <= window_size else 0.62,
                        line_start,
                        line_end,
                        f"Severity burst z-score {robust_z:.2f} in window.",
                        excerpt or "\n".join(line.raw for line in chunk[:3]),
                        dataset_source,
                        self.model_name,
                    )
                )
        metric_evidence = self._metric_spike_evidence(lines, dataset_source)
        return sorted(evidence + metric_evidence, key=lambda item: item.strength * item.quality, reverse=True)[:12]

    def _metric_spike_evidence(self, lines: list[ParsedLogLine], dataset_source: str) -> list[Evidence]:
        values_by_metric: dict[str, list[ParsedLogLine]] = defaultdict(list)
        for line in lines:
            if line.metric_name and line.metric_value is not None:
                values_by_metric[line.metric_name].append(line)
        evidence: list[Evidence] = []
        for metric, metric_lines in values_by_metric.items():
            values = [line.metric_value or 0 for line in metric_lines]
            median = statistics.median(values)
            mad = statistics.median([abs(value - median) for value in values])
            scale = max(1.0, 1.4826 * mad)
            for line in metric_lines:
                z = abs((line.metric_value or 0) - median) / scale
                if z >= 3.0:
                    evidence.append(
                        make_evidence(
                            self.name,
                            "temporal",
                            min(1.0, z / 6.0),
                            0.8,
                            line.original_line_no,
                            line.original_line_no,
                            f"{metric} metric outlier z-score {z:.2f}.",
                            line.raw,
                            dataset_source,
                            self.model_name,
                        )
                    )
        return evidence


class HdfsSessionAgent(BaseAgent):
    name = "hdfs_session"
    model_name = "hdfs-session-fit-v1"

    def _run(self, lines: list[ParsedLogLine], dataset_source: str) -> list[Evidence]:
        sessions: dict[str, list[ParsedLogLine]] = defaultdict(list)
        for line in lines:
            if line.session_id and line.session_id.lower().startswith("blk_"):
                sessions[line.session_id].append(line)
        if not sessions:
            return []

        counts = [len(items) for items in sessions.values()]
        median_count = statistics.median(counts)
        mad_count = statistics.median(abs(count - median_count) for count in counts)
        scale = max(1.0, 1.4826 * mad_count)
        template_counts = Counter(line.template for line in lines)
        evidence: list[Evidence] = []
        for session_id, items in sessions.items():
            errors = sum(1 for line in items if line.severity in {"error", "critical"})
            warnings = sum(1 for line in items if line.severity == "warning")
            rare_templates = sum(1 for line in items if template_counts[line.template] <= 1)
            length_score = abs(len(items) - median_count) / scale
            score = min(1.0, 0.18 * length_score + 0.22 * errors + 0.12 * warnings + 0.12 * rare_templates)
            if score >= 0.45:
                evidence.append(
                    make_evidence(
                        self.name,
                        "contextual",
                        score,
                        0.84 if session_id else 0.62,
                        items[0].original_line_no,
                        items[-1].original_line_no,
                        f"HDFS session {session_id} has {errors} errors, {warnings} warnings and {rare_templates} rare templates.",
                        "\n".join(line.raw for line in items[-8:]),
                        dataset_source,
                        self.model_name,
                    )
                )
        return sorted(evidence, key=lambda item: item.strength * item.quality, reverse=True)[:12]


class BglLineAgent(BaseAgent):
    name = "bgl_line"
    model_name = "bgl-line-localizer-v1"

    def _run(self, lines: list[ParsedLogLine], dataset_source: str) -> list[Evidence]:
        if not lines:
            return []
        template_counts = Counter(line.template for line in lines)
        component_counts = Counter(line.component or "unknown" for line in lines)
        max_template = max(template_counts.values())
        max_component = max(component_counts.values())
        scored: list[tuple[float, ParsedLogLine, dict[str, float]]] = []
        for idx, line in enumerate(lines):
            template_rarity = 1.0 - (template_counts[line.template] / max_template)
            component_rarity = 1.0 - (component_counts[line.component or "unknown"] / max_component)
            severity = SEVERITY_SCORE[line.severity]
            neighbors = lines[max(0, idx - 2) : min(len(lines), idx + 3)]
            burst = sum(SEVERITY_SCORE[item.severity] for item in neighbors) / max(1, len(neighbors))
            keyword = 1.0 if any(term in line.raw.lower() for term in ("panic", "fatal", "corrupt", "exception", "failed", "timeout")) else 0.0
            score = (
                0.45 * template_rarity
                + 0.25 * severity
                + 0.15 * component_rarity
                + 0.10 * burst
                + 0.05 * keyword
            )
            scored.append(
                (
                    score,
                    line,
                    {
                        "template_rarity": template_rarity,
                        "severity_weight": severity,
                        "component_rarity": component_rarity,
                        "burst_context_score": burst,
                        "keyword_prior": keyword,
                    },
                )
            )
        threshold = max(0.45, _percentile([score for score, _, _ in scored], 0.92))
        evidence: list[Evidence] = []
        for score, line, signals in sorted(scored, key=lambda item: item[0], reverse=True)[:20]:
            if score < threshold and line.severity not in {"error", "critical"}:
                continue
            reason = (
                f"Line rarity score {score:.2f}; severity {line.severity}; "
                f"template rarity {signals['template_rarity']:.2f}."
            )
            evidence.append(
                make_evidence(
                    self.name,
                    "line",
                    min(1.0, score),
                    0.92 if line.severity in {"error", "critical"} else 0.72,
                    line.original_line_no,
                    line.original_line_no,
                    reason,
                    line.raw,
                    dataset_source,
                    self.model_name,
                )
            )
        return evidence[:15]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.floor((len(ordered) - 1) * pct)))
    return ordered[idx]
