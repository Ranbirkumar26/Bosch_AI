"""LogPulse API + demo page.   python -m uvicorn app.api:app --port 8000      then open http://127.0.0.1:8000
Reads the Log Analysis Agent output; uses Elasticsearch when it is up and says so, otherwise local files and says that.
"""
import base64
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
import health  # noqa: E402
import rag  # noqa: E402
from llm_client import Client, load_env  # noqa: E402

load_env()

AGENT, OUT = ROOT / "outputs" / "log_agent", ROOT / "outputs"
NAMES = ["HDFS", "OpenStack", "BGL"]
app = FastAPI(title="LogPulse")
llm = Client()
# where the services are: localhost when run by hand, service names when run inside docker compose
ELASTIC = os.environ.get("ELASTIC_URL", "http://127.0.0.1:9200")
KAFKA = os.environ.get("KAFKA_BROKERS", "127.0.0.1:9092")
VECTOR = os.environ.get("VECTOR_HOST", "127.0.0.1")
DIST = os.environ.get("DASHBOARD_DIST")                      # built dashboard, served by this app when set


def os_call(path, body=None):
    try:
        auth = base64.b64encode(f"logpulse_reader:{os.environ.get('LOGPULSE_READER_PASSWORD', '')}".encode()).decode()
        req = urllib.request.Request(ELASTIC + path, json.dumps(body).encode() if body else None,
                                     {"Content-Type": "application/json", "Authorization": "Basic " + auth})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return None


def port_open(address):
    host, port = address.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def toolchain():
    count = (os_call("/logs/_count") or {}).get("count")
    up = lambda ok: "running" if ok else "not running"
    return [dict(name="Vector", role="collect, parse, mask, enrich, keep line numbers", status=up(port_open(f"{VECTOR}:8686"))),
            dict(name="Kafka", role="stream backbone: structured.logs, anomaly.findings", status=up(port_open(KAFKA))),
            dict(name="Elasticsearch", role="index, search, aggregate", status=up(count is not None), documents=count),
            dict(name="RAG", role="answer questions from retrieved lines, with line citations",
                 status="ready (full-text search and counts in Elasticsearch)" if count else "ready (local files; no search)")]


@lru_cache(maxsize=8)
def summary_of(name):
    p = AGENT / f"{name}.json"
    if name not in NAMES or not p.exists():
        raise HTTPException(404, "unknown dataset or run agents/log_agent.py first")
    return json.load(open(p, encoding="utf-8"))


@lru_cache(maxsize=4)
def frame(name):
    summary_of(name)
    return pd.read_parquet(AGENT / f"{name}_structured.parquet")


@app.get("/")
def page():
    return FileResponse(Path(DIST) / "index.html" if DIST else ROOT / "app" / "static" / "index.html")


@app.get("/api/summary")
def summary():
    cards = [{k: v for k, v in summary_of(n).items() if k not in ("findings", "timeline", "sample")} for n in NAMES]
    return dict(datasets=cards, productionToolchain=toolchain())


@app.get("/api/dataset/{name}")
def dataset(name: str):
    return summary_of(name)


@app.get("/api/lines")
def lines(dataset: str, file: str, start: int, end: int):
    """original lines around a citation (masked)."""
    d = frame(dataset)
    d = d[(d.file == file) & d.lineNumber.between(start - 3, min(end, start + 20) + 3)]
    return [dict(lineNumber=int(r.lineNumber), raw=r.raw) for r in d.itertuples()]


@app.get("/api/vm_anomalies")
def vm_anomalies():
    p = OUT / "A_agent_openstack-nova-dhcpoff_findings.jsonl"
    if not p.exists():
        return {"items": []}
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    return dict(model="sequence LSTM (early result)", file="openstack-nova-dhcpoff.log", flagged=sum(r["is_anomaly"] for r in rows),
                total=len(rows), items=[r for r in rows if r["is_anomaly"]][:5])


@app.get("/api/early_warning_synthetic")
def synthetic():
    p = OUT / "B_synth_iforest_metrics.json"
    if not p.exists():
        return {}
    m = json.load(open(p))
    return dict(note="SYNTHETIC CPU/memory/latency/error metrics with scripted incidents", f1=m["f1"], precision=m["precision"],
                recall=m["recall"], incidents=m["incidents"], decoy_false_alarm_minutes=m["false_alarm_min_decoy"])


DASH = next((ROOT / "Dashboard_code").glob("*/backend/app/logpulse/milestone.py"), None)
if DASH:
    sys.path.insert(0, str(DASH.parents[3]))                      # the team dashboard's own backend package


@app.get("/api/milestone1/{dataset_id}")
def milestone1(dataset_id: str):
    """the Day-1 dashboard payload, built by the team's own code, unchanged."""
    if not DASH or dataset_id not in ("hdfs", "openstack", "bgl"):
        raise HTTPException(404, {"message": "unknown dataset or Dashboard_code missing"})
    from backend.app.logpulse.milestone import build_milestone_dashboard
    try:
        return build_milestone_dashboard(dataset_id)
    except FileNotFoundError as e:
        raise HTTPException(404, {"message": str(e)})


def _metrics(path):
    return json.load(open(path, encoding="utf-8")) if path.exists() else None


@app.get("/api/models")
def models():
    """every teammate's model, with the numbers from THEIR test runs. Different tasks: never rank across rows."""
    rows = []

    def add(owner, model, data, task, path, note):
        m = _metrics(path)
        if m:
            rows.append(dict(owner=owner, model=model, data=data, task=task, precision=m["precision"], recall=m["recall"],
                             f1=m["f1"], note=note))

    add("A", "LSTM next-event", "OpenStack (Kalaki)", "VM session", OUT / "A_openstack_seq_kalaki_metrics.json",
        "easy benchmark: a no-model rule scores the same")
    add("B", "PCA reconstruction", "OpenStack raw", "time window", OUT / "team/B/openstack_pca_metrics.json",
        "weak: only 10 abnormal windows exist")
    add("B", "LSTM next-window", "OpenStack raw", "time window", OUT / "team/B/openstack_lstm_metrics.json", "weak: many false alarms")
    add("C", "LSTM next-event", "HDFS", "block session", OUT / "C_hdfs_lstm_metrics.json", "seed 0; seeds 1-2 score 0.84 / 0.80")
    add("C", "PCA baseline", "HDFS", "block session", OUT / "C_hdfs_pca_metrics.json", "catches all, more false alarms")
    add("D", "line classifier", "BGL, all 4.7M lines", "single line", OUT / "D_bgl_line_metrics.json",
        "misses alert types never seen in training")
    add("E", "per-rack robust z (Agent 2)", "BGL, all 4.7M lines", "rack x 5 min", OUT / "E_bgl_rack_metrics.json",
        "no labels used; per failure moment: 86% caught, 46% of alerts right (69% for serious), 15x random")
    add("F", "VM phase timing (Killerhunks)", "OpenStack raw", "VM session", OUT / "F_openstack_boot_metrics.json",
        "only 4 labelled failures; 0 false alarms on an unseen healthy run")
    return rows


@app.get("/api/compare")
def compare():
    """BGL: three teams' detectors on the same full data, same test period, same evaluator (analysis/compare_teams.py)."""
    return _metrics(OUT / "team_comparison" / "comparison.json") or {}


@app.get("/api/bgl_lines")
def bgl_lines():
    """top lines flagged by D's line model (the Line tier)."""
    p = OUT / "D_bgl_line_findings.jsonl"
    if not p.exists():
        return []
    seen, out = set(), []
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        text = r["evidence"][0]["text"]
        key = re.sub(r"0x[0-9a-f]+|\d+", "#", text)
        if r["is_anomaly"] and key not in seen:
            seen.add(key)
            out.append(dict(file=r["file"], lineStart=r["line_start"], lineEnd=r["line_end"], score=r["score"], text=text,
                            confirmed_by_label=bool(r["label"])))
        if len(out) == 6:
            break
    return out


@app.get("/api/diagnoses")
def diagnoses():
    """the Evaluator's latest output (python agents/evaluator.py --llm)."""
    p, t = OUT / "diagnoses.jsonl", OUT / "agent_trust.json"
    trust = _metrics(t) or []
    c, b = _metrics(OUT / "incidents_corr" / "metrics.json"), _metrics(OUT / "risk" / "BGL.json")
    if c:
        trust.append(dict(agent="correlation (synthetic check)", skill=round(c["root_cause_correct"] / max(c["incidents"], 1), 2), used=True))
    if b:                                                  # same skill measure as the others: PR-AUC above the base rate
        m = b["metrics"]
        s = max(0.0, (m["model"]["pr_auc"] - m["base_rate"]) / (1 - m["base_rate"]))
        trust.append(dict(agent="prediction_BGL", skill=round(s, 2), used=s >= 0.10))
    return dict(trust=trust, diagnoses=[json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else [])


DS = NAMES + ["Synthetic", "Lab"]


def _day2(folder, name):
    p = OUT / folder / f"{name}.json"
    if name not in DS or not p.exists():
        raise HTTPException(404, "run agents/correlation.py and agents/prediction.py first")
    return json.load(open(p, encoding="utf-8"))


@app.get("/api/incidents/{name}")
def incidents(name: str):
    shown, kinds = [], {}
    for i in _day2("incidents_corr", name):                       # one recurring fault must not fill the whole list
        k = (i["category"], tuple(i.get("agents", [])))
        kinds[k] = kinds.get(k, 0) + 1
        if kinds[k] <= 2:
            shown.append(i)
    return dict(incidents=shown[:8], check=_metrics(OUT / "incidents_corr" / "metrics.json"))


@app.get("/api/risk/{name}")
def risk(name: str):
    return _day2("risk", name)


@app.get("/api/workflow")
def workflow():
    """what agents/run_demo.py ran, in order, with counts and times."""
    return _metrics(OUT / "workflow.json") or []


@app.get("/api/story")
def story():
    """one real BGL case followed through every agent (built by agents/run_demo.py)."""
    s = _metrics(OUT / "story_BGL.json")
    if not s:
        raise HTTPException(404, "run agents/run_demo.py first")
    return s


FEEDBACK = OUT / "feedback.jsonl"


class Verdict(BaseModel):
    dataset: str = Field(max_length=20)
    server: str = Field(max_length=120)
    at: str = Field(max_length=60)
    verdict: Literal["confirmed", "false_alarm"]


@app.get("/api/feedback")
def feedback():
    """latest human verdict per forecast (the file keeps the full history)."""
    latest = {}
    if FEEDBACK.exists():
        for line in open(FEEDBACK, encoding="utf-8"):
            r = json.loads(line)
            latest[(r["dataset"], r["server"], r["at"])] = r
    return list(latest.values())


@app.post("/api/feedback")
def give_feedback(v: Verdict):
    """a person's verdict on one forecast. Recorded for review; nothing is retrained from it."""
    if not any(f["server"] == v.server and f["at"] == v.at for f in _day2("risk", v.dataset)["forecasts"]):
        raise HTTPException(404, "no such forecast")
    FEEDBACK.parent.mkdir(exist_ok=True)
    with open(FEEDBACK, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(v.model_dump(), given_at=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    return {"saved": True}


LIVE, LIVE_LOCK = {"run": 0}, threading.Lock()


def live_apply(topic, msg):
    """keep only the newest run; each agent's messages go to its own list."""
    run = msg.get("run", 0)
    with LIVE_LOCK:
        if run > LIVE["run"]:
            LIVE.clear()
            LIVE.update(run=run, kind=msg.get("kind"), lines=[], findings=[], risk=[], incident=None, actions=[], finished=False)
        if run != LIVE["run"] or not run or msg.get("start"):
            return
        if msg.get("end"):
            if topic == "lab.raw":
                LIVE.update(finished=True, exit_code=msg.get("exit_code"), oom_killed=msg.get("oom_killed"))
        elif topic == "lab.raw":
            if msg["line"].startswith("L "):
                LIVE["lines"] = (LIVE["lines"] + [msg["line"][2:]])[-8:]
        elif topic == "lab.findings":
            LIVE["findings"] = (LIVE["findings"] + [msg])[-6:]
        elif topic == "lab.risk":
            LIVE["risk"].append(msg)
        elif topic == "lab.incidents":
            LIVE["incident"] = msg
        elif topic == "lab.actions":
            LIVE["actions"] = msg["actions"]


def live_consume():
    from kafka import KafkaConsumer
    while True:
        try:
            for r in KafkaConsumer("lab.raw", "lab.findings", "lab.risk", "lab.incidents", "lab.actions", bootstrap_servers=KAFKA,
                                   auto_offset_reset="earliest", enable_auto_commit=False,
                                   value_deserializer=lambda b: json.loads(b)):
                live_apply(r.topic, r.value)
        except Exception:                                   # broker down or restarting: try again
            time.sleep(5)


@app.get("/api/live")
def live():
    """what the live agents (python agents/live.py <kind>) have put on Kafka for the newest run."""
    if not any(t.name == "live" for t in threading.enumerate()):
        threading.Thread(target=live_consume, name="live", daemon=True).start()
    with LIVE_LOCK:
        return dict(LIVE, kafka=port_open(KAFKA))


@app.get("/api/health/{name}")
def service_health(name: str):
    if name not in NAMES:
        raise HTTPException(404, "unknown dataset")
    return health.board(name, feedback())


@app.get("/api/scorecard")
def scorecard():
    return _metrics(OUT / "scorecard.json") or {}


@app.get("/api/coverage")
def coverage():
    return _metrics(OUT / "coverage.json") or {}


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    dataset: str | None = None


@app.post("/api/ask")
def ask(a: Ask):
    return rag.answer(a.question, a.dataset, os_call, frame, summary_of, llm)


if DIST:                                                    # last, so every /api route above wins
    app.mount("/", StaticFiles(directory=DIST), name="dashboard")
