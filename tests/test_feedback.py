"""Run: python tests/test_feedback.py   (needs outputs/risk/BGL.json)"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from app import api  # noqa: E402

api.FEEDBACK = Path(tempfile.mkdtemp()) / "feedback.jsonl"          # never touch the real review file
c = TestClient(api.app)
f = c.get("/api/risk/BGL").json()["forecasts"][0]
key = dict(dataset="BGL", server=f["server"], at=f["at"])
assert c.get("/api/feedback").json() == []
assert c.post("/api/feedback", json=dict(key, verdict="confirmed")).status_code == 200
assert c.post("/api/feedback", json=dict(key, verdict="false_alarm")).status_code == 200          # changing your mind
got = c.get("/api/feedback").json()
assert len(got) == 1 and got[0]["verdict"] == "false_alarm"
assert c.post("/api/feedback", json=dict(key, server="R99-M9", verdict="confirmed")).status_code == 404
assert c.post("/api/feedback", json=dict(key, dataset="../x", verdict="confirmed")).status_code == 404
assert c.post("/api/feedback", json=dict(key, verdict="maybe")).status_code == 422
assert len(api.FEEDBACK.read_text(encoding="utf-8").splitlines()) == 2                             # history kept, junk not stored
print("all feedback tests passed")
