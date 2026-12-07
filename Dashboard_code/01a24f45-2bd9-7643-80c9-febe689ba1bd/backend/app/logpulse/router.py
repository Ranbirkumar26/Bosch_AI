from __future__ import annotations

import hashlib
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.app.logpulse.evaluator import EvaluatorAgent
from backend.app.logpulse.explorer import explore_dataset
from backend.app.logpulse.importers import import_external_dataset
from backend.app.logpulse.milestone import MilestoneDatasetId, build_milestone_dashboard
from backend.app.logpulse.parser import parse_log_text
from backend.app.logpulse.repository import Repository, repository
from backend.app.logpulse.schemas import (
    DatasetRecord,
    DatasetExploration,
    DatasetSummary,
    EvaluationRequest,
    EvaluationResponse,
    ImportDatasetRequest,
    MilestoneDashboard,
    ModelStatus,
    SyntheticDatasetRequest,
)
from backend.app.logpulse.synthetic import generate_synthetic_log

router = APIRouter()
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


def get_repository() -> Repository:
    return repository


def to_summary(dataset: DatasetRecord) -> DatasetSummary:
    return DatasetSummary(
        id=dataset.id,
        source=dataset.source,
        filename=dataset.filename,
        lineCount=dataset.lineCount,
        expectedAnomalyLines=dataset.expectedAnomalyLines,
    )


@router.get("/milestone1/{dataset_id}", response_model=MilestoneDashboard)
async def milestone_dashboard(dataset_id: MilestoneDatasetId) -> MilestoneDashboard:
    try:
        return build_milestone_dashboard(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "dataset_not_found", "message": str(exc)},
        ) from exc


@router.post("/datasets/synthetic", response_model=DatasetSummary)
async def create_synthetic_dataset(
    request: SyntheticDatasetRequest,
    repo: Repository = Depends(get_repository),
) -> DatasetSummary:
    content, expected = generate_synthetic_log(request.scenario, request.lineCount, request.seed)
    dataset_id = _dataset_id(content)
    dataset = DatasetRecord(
        id=dataset_id,
        source=request.scenario,
        filename=f"{request.scenario}.log",
        content=content,
        lineCount=len(content.splitlines()),
        expectedAnomalyLines=expected,
    )
    repo.put_dataset(dataset)
    return to_summary(dataset)


@router.post("/datasets/import", response_model=DatasetSummary)
async def import_dataset(
    request: ImportDatasetRequest,
    repo: Repository = Depends(get_repository),
) -> DatasetSummary:
    try:
        filename, content = import_external_dataset(request.source, request.maxLines)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "dataset_not_found", "message": str(exc)},
        ) from exc
    dataset = DatasetRecord(
        id=_dataset_id(content),
        source=request.source,
        filename=filename,
        content=content,
        lineCount=len(content.splitlines()),
    )
    repo.put_dataset(dataset)
    return to_summary(dataset)


@router.post("/datasets/upload", response_model=DatasetSummary)
async def upload_dataset(
    file: UploadFile = File(...),
    repo: Repository = Depends(get_repository),
) -> DatasetSummary:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail={"code": "empty_file", "message": "Uploaded file is empty."})
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "Upload exceeds 8 MB."})
    content = raw.decode("utf-8", errors="replace")
    parsed = parse_log_text(content)
    if not parsed:
        raise HTTPException(status_code=400, detail={"code": "parse_failed", "message": "No log lines parsed."})
    dataset = DatasetRecord(
        id=_dataset_id(content),
        source="upload",
        filename=file.filename or "uploaded.log",
        content=content,
        lineCount=len(content.splitlines()),
    )
    repo.put_dataset(dataset)
    return to_summary(dataset)


@router.get("/datasets/{dataset_id}", response_model=DatasetSummary)
async def get_dataset(dataset_id: str, repo: Repository = Depends(get_repository)) -> DatasetSummary:
    dataset = repo.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "Dataset not found."})
    return to_summary(dataset)


@router.get("/datasets/{dataset_id}/explore", response_model=DatasetExploration)
async def explore_dataset_endpoint(
    dataset_id: str,
    repo: Repository = Depends(get_repository),
) -> DatasetExploration:
    dataset = repo.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "Dataset not found."})
    lines = parse_log_text(dataset.content)
    if not lines:
        raise HTTPException(status_code=400, detail={"code": "parse_failed", "message": "No log lines parsed."})
    return explore_dataset(to_summary(dataset), lines)


@router.post("/evaluations", response_model=EvaluationResponse)
async def create_evaluation(
    request: EvaluationRequest,
    repo: Repository = Depends(get_repository),
) -> EvaluationResponse:
    dataset = repo.get_dataset(request.datasetId)
    if dataset is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "Dataset not found."})
    lines = parse_log_text(dataset.content)
    if not lines:
        raise HTTPException(status_code=400, detail={"code": "parse_failed", "message": "No log lines parsed."})
    evaluation_id = f"eval_{uuid.uuid4().hex[:12]}"
    evaluator = EvaluatorAgent()
    evaluation = evaluator.evaluate(
        evaluation_id=evaluation_id,
        dataset=to_summary(dataset),
        lines=lines,
        top_k=request.topK,
        use_llm_narrative=request.useLlmNarrative,
    )
    repo.put_evaluation(evaluation)
    return evaluation


@router.get("/evaluations/{evaluation_id}", response_model=EvaluationResponse)
async def get_evaluation(
    evaluation_id: str,
    repo: Repository = Depends(get_repository),
) -> EvaluationResponse:
    evaluation = repo.get_evaluation(evaluation_id)
    if evaluation is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "Evaluation not found."})
    return evaluation


@router.get("/models/status", response_model=list[ModelStatus])
async def model_status() -> list[ModelStatus]:
    return [
        ModelStatus(
            name="openstack_sequence",
            status="ready",
            modelType="sequence motif classifier",
            lastTrainingMode="dataset statistical fit",
            weight=1.2,
        ),
        ModelStatus(
            name="openstack_timeseries",
            status="ready",
            modelType="robust trend detector",
            lastTrainingMode="median/MAD fit",
            weight=0.85,
        ),
        ModelStatus(
            name="hdfs_session",
            status="ready",
            modelType="session feature anomaly detector",
            lastTrainingMode="template/session baseline fit",
            weight=0.65,
        ),
        ModelStatus(
            name="bgl_line",
            status="ready",
            modelType="line-level rarity localizer",
            lastTrainingMode="template rarity fit",
            weight=1.1,
        ),
        ModelStatus(
            name="evaluator",
            status="ready",
            modelType="weighted evidence fusion",
            lastTrainingMode="benchmark fallback weights",
            weight=1.0,
        ),
    ]


def _dataset_id(content: str) -> str:
    return f"ds_{hashlib.sha256(content.encode('utf-8', errors='replace')).hexdigest()[:12]}"
