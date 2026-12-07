"""Run: python tests/test_live.py   (needs data/lab and outputs/models/lab.joblib; no Docker or Kafka needed)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
sys.path.insert(0, str(ROOT))
import grader as G  # noqa: E402
import live as L  # noqa: E402
import pandas as pd  # noqa: E402

# the live agents, fed a recorded run line by line, alarm at the SAME second as the batch evaluation
replay = json.load(open(ROOT / "outputs/risk/Lab.json", encoding="utf-8"))["replay"]
for r in replay:
    det, pred, corr, rec = L.Detector(), L.Predictor(), L.Correlator(), L.Recommender()
    risks, incidents, actions = [], [], []
    for line in (ROOT / "data/lab_test" / r["file"]).read_text(encoding="utf-8").splitlines():
        for f in det.feed(line):
            incidents += corr.feed(f)
        for m in pred.feed(line):
            risks.append(m); incidents += corr.feed(m); actions += rec.feed(m)
    risks += pred.flush()
    alarm = next((m["s"] for m in risks if m["alarm"]), None)
    batch = min((x for x in (r["alarm_at"], r["false_alarm_at"]) if x is not None), default=None)
    assert alarm == batch, (r["kind"], alarm, batch)
    if r["kind"] == "memory_leak":
        assert actions and actions[0]["actions"][0]["type"] == "restart service"
        assert incidents[-1]["agents"] == ["Detector", "Predictor"]
    print(f"  {r['kind']}: live alarm {alarm}, batch {batch}")

# dashboard state keeps only the newest run
from app import api  # noqa: E402

api.live_apply("lab.raw", dict(run=5, kind="spike", line="L t=1 INFO orders-api x"))
api.live_apply("lab.raw", dict(run=9, kind="crash", line="L t=1 INFO orders-api y"))
api.live_apply("lab.raw", dict(run=5, kind="spike", line="L t=2 INFO orders-api old"))
assert api.LIVE["run"] == 9 and api.LIVE["lines"] == ["t=1 INFO orders-api y"]

# grader: a drop is flagged, an equal score is not; drift is seen when new message types appear
assert [x["dropped"] for x in G.compare({"a": .5, "b": .9}, {"a": .9, "b": .9})] == [True, False]
df = pd.DataFrame(dict(hour=list(range(1000)), bad=False, tpl="ok"))
assert not G.drift(df)["drifted"]
df.loc[df.hour > 900, "tpl"] = "never seen"
assert G.drift(df)["drifted"]
print("all live and grader tests passed")
