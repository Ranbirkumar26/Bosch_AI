"""Optional FastAPI wrapper around Agent 1 (NOT exercised in the build sandbox: fastapi was not installable there).

    pip install fastapi uvicorn
    uvicorn api.main:app --reload
    POST /process {"path": "data/raw/samples/BGL_2k.log"}   -> {"run_id": ...}
    GET  /runs/{id}/summary | /events | /templates | /windows | /evidence

Only files under LOGPULSE_DATA_DIR (default ./data) can be read, so the API cannot be used to read
arbitrary files on the machine.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agent1 import Agent1Result, run_agent1  # noqa: E402
from analytics.log_statistics import summary_text  # noqa: E402

DATA_ROOT = Path(os.environ.get("LOGPULSE_DATA_DIR", "data")).resolve()
app = FastAPI(title="LogPulse Agent 1 - Log Analysis")
RUNS: Dict[str, Agent1Result] = {}


class ProcessRequest(BaseModel):
    path: str
    dataset: Optional[str] = None
    max_lines: Optional[int] = 200_000
    window: str = "5min"


def _run(run_id: str) -> Agent1Result:
    if run_id not in RUNS:
        raise HTTPException(404, f"unknown run_id {run_id}")
    return RUNS[run_id]


def _records(df, limit: int, offset: int = 0):
    import json
    return json.loads(df.iloc[offset: offset + limit].to_json(orient="records", date_format="iso", date_unit="us"))


@app.post("/process")
def process(req: ProcessRequest):
    path = (DATA_ROOT / req.path).resolve() if not Path(req.path).is_absolute() else Path(req.path).resolve()
    if DATA_ROOT not in path.parents and path != DATA_ROOT:
        raise HTTPException(403, f"path must be inside {DATA_ROOT}")
    if not path.is_file():
        raise HTTPException(404, f"{path} not found")
    try:
        res = run_agent1(path, req.dataset, max_lines=req.max_lines, window=req.window, plots=False)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    run_id = f"{res.dataset}-{path.stem}-{len(RUNS) + 1}"
    RUNS[run_id] = res
    return {"run_id": run_id, "dataset": res.dataset, "records": res.summary["total_records"]}


@app.get("/runs")
def runs():
    return {k: v.summary["total_records"] for k, v in RUNS.items()}


@app.get("/runs/{run_id}/summary")
def summary(run_id: str):
    r = _run(run_id)
    return {"summary": r.summary, "text": summary_text(r.summary)}


@app.get("/runs/{run_id}/events")
def events(run_id: str, severity: Optional[str] = None, component: Optional[str] = None,
           event_id: Optional[str] = None, start: Optional[str] = None, end: Optional[str] = None,
           limit: int = Query(100, le=5000), offset: int = 0):
    d = _run(run_id).get_events(severity, component, event_id, start, end)
    return {"total": int(len(d)), "events": _records(d, limit, offset)}


@app.get("/runs/{run_id}/templates")
def templates(run_id: str, limit: int = Query(50, le=1000)):
    return _records(_run(run_id).templates, limit)


@app.get("/runs/{run_id}/windows")
def windows(run_id: str, freq: Optional[str] = None, limit: int = Query(1000, le=20000)):
    return _records(_run(run_id).window_features(freq), limit)


@app.get("/runs/{run_id}/evidence")
def evidence(run_id: str, severity: Optional[str] = None, component: Optional[str] = None,
             event_id: Optional[str] = None, limit: int = Query(5, le=100)):
    return _run(run_id).evidence(limit=limit, severity=severity, component=component, event_id=event_id)
