"""Run after agents/run_demo.py: python tests/test_demo.py"""
import json
import sys
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
from log_agent import mask  # noqa: E402

load = lambda p: json.load(open(ROOT / "outputs" / p, encoding="utf-8"))

steps = load("workflow.json")
assert len(steps) >= 7 and all(s["ok"] and s["output"] for s in steps), steps

s = load("story_BGL.json")
for k in ("anomalies", "incident"):                                # every link is either present or named as missing
    assert s[k].get("item") or s[k].get("items") or s[k]["missing"], k
assert s["prediction"]["item"]["actions"]
shown = load("risk/BGL.json")["forecasts"]                       # the picked case is declared, with the real hit rate
assert s["selection"]["shown"] == len(shown) and s["selection"]["came_true"] == sum(f["happened"] for f in shown)
# no future data: everything before "what really happened" is older than the forecast time
before = s["logs"]["lines"] + [e for a in s["anomalies"]["items"] for e in a["evidence"]]
before += (s["incident"]["item"] or {}).get("evidence", [])
assert all(e["timestamp"] < s["as_of"] for e in before)
assert all(e["timestamp"] >= s["as_of"] for e in s["outcome"]["lines"])
# every cited line number really holds that text in the original file
cites = {e["lineStart"]: e["text"] for e in before + s["outcome"]["lines"] + s["prediction"]["item"]["evidence"]}
with open(ROOT / "data/raw/bgl/BGL.log", encoding="utf-8", errors="replace") as fh:
    done, at = 0, 0
    for n in sorted(cites):
        line = next(islice(fh, n - at - 1, None))
        at = n
        assert cites[n][:60] in mask(line), (n, cites[n][:60], line[:200])
        done += 1
assert done == len(cites)

replay = {r["kind"]: r for r in load("risk/Lab.json")["replay"]}
assert len(replay) == 6 and all(r["seed"] >= 33 for r in replay.values())        # never a training or validation run
assert all(0 <= p["risk"] <= 100 for r in replay.values() for p in r["points"])
leak = replay["memory_leak"]
assert leak["fault_started"] <= leak["alarm_at"] < leak["failed_at"] and leak["actions"]
assert replay["crash"]["alarm_at"] is None
print(f"all demo tests passed ({done} cited lines checked)")
