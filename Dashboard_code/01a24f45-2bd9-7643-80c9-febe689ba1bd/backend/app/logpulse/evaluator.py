from __future__ import annotations

import math
import time
from collections import defaultdict

from backend.app.logpulse.agents import (
    BglLineAgent,
    HdfsSessionAgent,
    OpenStackSequenceAgent,
    OpenStackTimeSeriesAgent,
)
from backend.app.logpulse.llm import build_narrative
from backend.app.logpulse.schemas import (
    DatasetSummary,
    EvaluationResponse,
    EvaluationTrace,
    Evidence,
    Finding,
    LogLineView,
    ParsedLogLine,
    RiskPoint,
    TrendPoint,
)


class EvaluatorAgent:
    def __init__(self) -> None:
        self.agents = [
            OpenStackSequenceAgent(),
            OpenStackTimeSeriesAgent(),
            HdfsSessionAgent(),
            BglLineAgent(),
        ]

    def evaluate(
        self,
        evaluation_id: str,
        dataset: DatasetSummary,
        lines: list[ParsedLogLine],
        top_k: int,
        use_llm_narrative: bool = False,
    ) -> EvaluationResponse:
        started = time.perf_counter()
        run_results = [agent.run(lines, dataset.source) for agent in self.agents]
        evidence = [item for result in run_results for item in result.evidence]
        findings = self._build_findings(evidence, dataset.source, top_k)
        if use_llm_narrative:
            findings = [
                finding.model_copy(update={"explanation": build_narrative(finding)})
                for finding in findings
            ]
        trends = build_trends(lines)
        risks = build_risks(findings, trends)
        duration_ms = int((time.perf_counter() - started) * 1000)
        warnings = [warning for result in run_results for warning in result.warnings]
        if not evidence:
            warnings.append("No agent produced evidence above threshold.")
        summary = {
            "lineCount": dataset.lineCount,
            "findingCount": len(findings),
            "evidenceCount": len(evidence),
            "topSeverity": findings[0].severity if findings else "none",
            "confidence": round(findings[0].confidence if findings else 0.0, 3),
        }
        return EvaluationResponse(
            evaluationId=evaluation_id,
            dataset=dataset,
            status="completed",
            summary=summary,
            findings=findings,
            evidence=evidence,
            trace=EvaluationTrace(
                agentsRun=["openstack_sequence", "openstack_timeseries", "hdfs_session", "bgl_line"],
                durationMs=duration_ms,
                weightingVersion="day1-benchmark-fallback-v1",
                combination="weighted-evidence-logit",
                warnings=warnings,
            ),
            trends=trends,
            risks=risks,
            logLines=[
                LogLineView(
                    originalLineNo=line.original_line_no,
                    raw=line.raw,
                    severity=line.severity,
                )
                for line in lines[:5000]
            ],
        )

    def _build_findings(
        self,
        evidence: list[Evidence],
        source_dataset: str,
        top_k: int,
    ) -> list[Finding]:
        clusters = _cluster_evidence(evidence)
        findings: list[Finding] = []
        for idx, cluster in enumerate(clusters, start=1):
            agents = sorted({item.agent for item in cluster})
            line_start = min(item.lineStart for item in cluster)
            line_end = max(item.lineEnd for item in cluster)
            raw_score = sum(item.weight * item.strength * item.quality for item in cluster)
            agreement_bonus = 0.35 * max(0, len(agents) - 1)
            duplicate_penalty = max(0, len(cluster) - len({(item.agent, item.lineStart, item.lineEnd) for item in cluster})) * 0.12
            broad_span_penalty = 0.35 if line_end - line_start > 120 else 0.0
            confidence = _sigmoid(raw_score + agreement_bonus - duplicate_penalty - broad_span_penalty - 1.0)
            severity = _severity(confidence, cluster)
            primary = sorted(cluster, key=lambda item: item.weight * item.strength * item.quality, reverse=True)[:4]
            finding = Finding(
                id=f"finding_{idx}",
                title=_title(primary[0]),
                severity=severity,
                confidence=round(confidence, 3),
                lineStart=line_start,
                lineEnd=line_end,
                primaryEvidence=[item.id for item in primary],
                contributingAgents=agents,  # type: ignore[arg-type]
                explanation=_explanation(primary, agents),
                recommendation=_recommendation(primary[0]),
                sourceDataset=source_dataset,
                scoreBreakdown={
                    "weightedEvidence": round(raw_score, 3),
                    "agreementBonus": round(agreement_bonus, 3),
                    "duplicatePenalty": round(duplicate_penalty, 3),
                    "uncertaintyPenalty": round(broad_span_penalty, 3),
                },
            )
            findings.append(finding)
        return sorted(findings, key=lambda item: item.confidence, reverse=True)[:top_k]


def build_trends(lines: list[ParsedLogLine]) -> list[TrendPoint]:
    if not lines:
        return []
    window = max(10, min(40, len(lines) // 10 or 10))
    trends: list[TrendPoint] = []
    for idx, start in enumerate(range(0, len(lines), window), start=1):
        chunk = lines[start : start + window]
        errors = sum(1 for line in chunk if line.severity == "error")
        warnings = sum(1 for line in chunk if line.severity == "warning")
        criticals = sum(1 for line in chunk if line.severity == "critical")
        risk = min(1.0, (errors * 0.22) + (warnings * 0.08) + (criticals * 0.35))
        trends.append(
            TrendPoint(
                window=idx,
                lineStart=chunk[0].original_line_no,
                lineEnd=chunk[-1].original_line_no,
                errors=errors,
                warnings=warnings,
                criticals=criticals,
                risk=round(risk, 3),
            )
        )
    return trends


def build_risks(findings: list[Finding], trends: list[TrendPoint]) -> list[RiskPoint]:
    points: list[RiskPoint] = []
    for finding in findings[:5]:
        points.append(
            RiskPoint(
                label=finding.title,
                lineStart=finding.lineStart,
                lineEnd=finding.lineEnd,
                risk=finding.confidence,
                drivers=finding.contributingAgents,
            )
        )
    if not points and trends:
        top = max(trends, key=lambda item: item.risk)
        points.append(
            RiskPoint(
                label="Highest severity trend window",
                lineStart=top.lineStart,
                lineEnd=top.lineEnd,
                risk=top.risk,
                drivers=["severity trend"],
            )
        )
    return points


def _cluster_evidence(evidence: list[Evidence]) -> list[list[Evidence]]:
    ordered = sorted(evidence, key=lambda item: (item.lineStart, item.lineEnd))
    clusters: list[list[Evidence]] = []
    for item in ordered:
        placed = False
        for cluster in clusters:
            cluster_start = min(ev.lineStart for ev in cluster)
            cluster_end = max(ev.lineEnd for ev in cluster)
            if item.lineStart <= cluster_end + 8 and item.lineEnd >= cluster_start - 8:
                cluster.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])
    return clusters


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _severity(confidence: float, cluster: list[Evidence]) -> str:
    if confidence >= 0.88 or any("critical" in item.excerpt.lower() or "fatal" in item.excerpt.lower() for item in cluster):
        return "critical"
    if confidence >= 0.72:
        return "high"
    if confidence >= 0.5:
        return "medium"
    return "low"


def _title(primary: Evidence) -> str:
    if primary.agent == "openstack_sequence":
        return "Failure sequence detected"
    if primary.agent == "openstack_timeseries":
        return "Severity trend anomaly detected"
    if primary.agent == "hdfs_session":
        return "Abnormal HDFS session detected"
    if primary.agent == "bgl_line":
        return "Suspicious log line localized"
    return "Anomalous evidence cluster detected"


def _explanation(primary: list[Evidence], agents: list[str]) -> str:
    messages = " ".join(item.message for item in primary[:2])
    return f"{messages} Contributing agents: {', '.join(agents)}."


def _recommendation(primary: Evidence) -> str:
    text = primary.message.lower() + " " + primary.excerpt.lower()
    if "libvirt" in text or "nova" in text:
        return "Inspect nova-compute and hypervisor logs around the highlighted lines."
    if "hdfs" in text or "blk_" in text or "corrupt" in text:
        return "Inspect affected HDFS block replicas and DataNode health for the highlighted session."
    if "latency" in text or "cpu" in text or "memory" in text:
        return "Check resource saturation and request latency near the highlighted window."
    return "Review highlighted lines with adjacent context and correlate with recent deployment or infrastructure changes."
