"""Run: python tests/test_stretch.py   (needs outputs from the agents; no Docker or Kafka needed)"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
import correlation as C  # noqa: E402
import health as H  # noqa: E402
import prediction as P  # noqa: E402
import run_demo as D  # noqa: E402

# time to failure: a straight rise is predicted exactly; flat, falling or already over gives no guess
steps, early, late = P.eta([10, 12, 14, 16, 18, 20], 40, 0.5)
assert abs(steps - 10) < 1e-6 and early <= steps + 1e-6 and (late is None or late >= steps - 1e-6)
assert P.eta([20] * 6, 40, 0.5) is None and P.eta([30, 28, 26, 24, 22], 40, 0.5) is None and P.eta([50] * 6, 40, 0.5) is None


# evidence graph: every edge joins two nodes, exactly one root, the cited line hangs off its signal
def sig(server, minute, lines=()):
    t = pd.Timestamp("2017-05-16 10:00") + pd.Timedelta(minutes=minute)
    return dict(dataset="Synthetic", start=t, end=t, server=server, service=server, category="application errors", entities=set(),
                strength=20.0, severity="High", lines=list(lines), what="w", meaning="m", source="x")


g = C.correlate([sig("nova-api", 3), sig("nova-scheduler", 0, [dict(file="f", lineStart=7, text="boom")]), sig("nova-compute", 5)],
                pd.Timedelta("15min"), "Synthetic")[0]["graph"]
ids = {n["id"] for n in g["nodes"]}
assert all(e["source"] in ids and e["target"] in ids for e in g["edges"])
roots = [n for n in g["nodes"] if n.get("root")]
assert len(roots) == 1 and roots[0]["server"] == "nova-scheduler"
assert [n["label"] for n in g["nodes"] if n["type"] == "line"] == ["f:7"]
assert len([e for e in g["edges"] if e["why"] != "cited by"]) == 2

# health board: worst status first, every tile says why and when; a reviewer's false alarm lowers "At risk"
for ds in ("BGL", "OpenStack", "HDFS"):
    items = H.board(ds)["items"]
    ranks = [H.RANK[x["status"]] for x in items]
    assert items and ranks == sorted(ranks, reverse=True) and all(x["reason"] and x["as_of"] for x in items), ds
for ds in ("OpenStack", "HDFS", "BGL"):
    for x in [x for x in H.board(ds, limit=500)["items"] if x["status"] == "At risk"][:1]:
        marks = [dict(dataset=ds, server=f["server"], at=f["at"], verdict="false_alarm") for f in H._load(f"risk/{ds}.json", {})["forecasts"]]
        after = next(y for y in H.board(ds, marks, limit=500)["items"] if y["name"] == x["name"])
        assert after["status"] == "Watch", (ds, after)

# LangGraph workflow: every agent gets a turn, a failure does not stop the rest, publish is skipped unless asked
steps = [("A", "a", "s", ["x"], lambda: "1"), ("B", "b", "s", ["fail"], lambda: "2"), ("Pipeline publish", "p", "s", ["x"], lambda: "3")]
done = D.build_graph(steps, [], run=lambda cmd: cmd != ["fail"], save=False).invoke({"done": []})["done"]
assert [d["agent"] for d in done] == ["A", "B", "Pipeline publish"]
assert done[0]["ok"] and not done[1]["ok"] and "FAILED" in done[1]["output"] and done[2]["skipped"]
print("all stretch tests passed")
