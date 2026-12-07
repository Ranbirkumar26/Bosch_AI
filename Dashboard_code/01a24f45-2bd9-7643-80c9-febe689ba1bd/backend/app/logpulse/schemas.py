from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Severity = Literal["debug", "info", "warning", "error", "critical"]
AgentName = Literal[
    "openstack_sequence",
    "openstack_timeseries",
    "hdfs_session",
    "bgl_line",
    "evaluator",
]


class ParsedLogLine(BaseModel):
    original_line_no: int = Field(ge=1)
    raw: str
    timestamp: str | None = None
    service: str | None = None
    component: str | None = None
    severity: Severity = "info"
    message: str
    template: str
    session_id: str | None = None
    metric_name: str | None = None
    metric_value: float | None = None


class DatasetRecord(BaseModel):
    id: str
    source: str
    filename: str
    content: str
    lineCount: int
    expectedAnomalyLines: list[int] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    id: str
    source: str
    filename: str
    lineCount: int
    expectedAnomalyLines: list[int] = Field(default_factory=list)


class SyntheticDatasetRequest(BaseModel):
    scenario: Literal[
        "openstack_kalaki",
        "hdfs_session",
        "bgl_line",
        "normal_noise",
        "cpu_memory_latency",
    ] = "openstack_kalaki"
    lineCount: int = Field(default=180, ge=40, le=5000)
    seed: int = 42


class ImportDatasetRequest(BaseModel):
    source: Literal["openstack_kalaki", "loghub_hdfs", "loghub_bgl", "ait_openstack"]
    maxLines: int = Field(default=5000, ge=50, le=100000)


class EvaluationRequest(BaseModel):
    datasetId: str
    topK: int = Field(default=10, ge=1, le=50)
    useLlmNarrative: bool = False


class Evidence(BaseModel):
    id: str
    agent: AgentName
    kind: Literal["signature", "temporal", "statistical", "contextual", "line"]
    strength: float = Field(ge=0.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0)
    lineStart: int = Field(ge=1)
    lineEnd: int = Field(ge=1)
    message: str
    excerpt: str
    sourceDataset: str
    modelName: str


class Finding(BaseModel):
    id: str
    title: str
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(ge=0.0, le=1.0)
    lineStart: int = Field(ge=1)
    lineEnd: int = Field(ge=1)
    primaryEvidence: list[str]
    contributingAgents: list[AgentName]
    explanation: str
    recommendation: str
    sourceDataset: str
    scoreBreakdown: dict[str, float] = Field(default_factory=dict)


class TrendPoint(BaseModel):
    window: int
    lineStart: int
    lineEnd: int
    errors: int
    warnings: int
    criticals: int
    risk: float = Field(ge=0.0, le=1.0)


class RiskPoint(BaseModel):
    label: str
    lineStart: int
    lineEnd: int
    risk: float = Field(ge=0.0, le=1.0)
    drivers: list[str]


class LogLineView(BaseModel):
    originalLineNo: int = Field(ge=1)
    raw: str
    severity: Severity


class EvaluationTrace(BaseModel):
    agentsRun: list[AgentName]
    durationMs: int
    weightingVersion: str
    combination: str
    warnings: list[str] = Field(default_factory=list)


class EvaluationResponse(BaseModel):
    evaluationId: str
    dataset: DatasetSummary
    status: Literal["completed"]
    summary: dict[str, int | float | str]
    findings: list[Finding]
    evidence: list[Evidence]
    trace: EvaluationTrace
    trends: list[TrendPoint]
    risks: list[RiskPoint]
    logLines: list[LogLineView]


class ModelStatus(BaseModel):
    name: AgentName
    status: Literal["ready", "not_ready"]
    modelType: str
    lastTrainingMode: str
    weight: float


class DatasetExploration(BaseModel):
    dataset: DatasetSummary
    parsedLineCount: int
    fields: list[str]
    services: list[dict[str, int | str]]
    components: list[dict[str, int | str]]
    severities: dict[str, int]
    eventTemplates: list[dict[str, int | str]]
    metrics: list[dict[str, float | int | str]]
    sessionCount: int
    sampleLines: list[LogLineView]


class AgentRunResult(BaseModel):
    agent: AgentName
    modelName: str
    trainingMode: str
    evidence: list[Evidence]
    warnings: list[str] = Field(default_factory=list)


class MilestoneDataset(BaseModel):
    id: Literal["hdfs", "openstack", "bgl"]
    name: str
    rawFilename: str
    structuredFilename: str


class MilestoneSummary(BaseModel):
    totalLogLines: int
    timeRangeCovered: str
    startTime: str | None = None
    endTime: str | None = None
    uniqueServicesComponents: int
    infoCount: int
    warningErrorCount: int
    infoWarningErrorRatio: str


class ParserSample(BaseModel):
    lineId: int
    raw: str
    timestamp: str
    component: str
    eventId: str
    content: str
    level: str


class CountPoint(BaseModel):
    name: str
    count: int


class WarningEventTemplate(BaseModel):
    eventId: str
    eventTemplate: str
    count: int
    levelMix: str


class TrendBucket(BaseModel):
    bucket: int
    label: str
    volume: int
    warningError: int


class ArchitectureTier(BaseModel):
    name: str
    scope: str
    agents: list[str]
    output: str


class PipelineTool(BaseModel):
    name: str
    stage: str
    role: str
    output: str


class MilestoneDashboard(BaseModel):
    dataset: MilestoneDataset
    summary: MilestoneSummary
    rawStructuredSamples: list[ParserSample]
    keyServices: list[CountPoint]
    topWarningErrorEvents: list[WarningEventTemplate]
    trends: list[TrendBucket]
    architecture: list[ArchitectureTier]
    productionToolchain: list[PipelineTool]
