"""Run: python tests/test_correlation.py   (needs outputs from log_agent, b_synth_detector and correlation)"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import correlation as C  # noqa: E402


def sig(server, minute, dataset="Synthetic", category="application errors", strength=20.0, entities=()):
    t = pd.Timestamp("2017-05-16 10:00") + pd.Timedelta(minutes=minute)
    return dict(dataset=dataset, start=t, end=t + pd.Timedelta(minutes=2), server=server, service=server, category=category,
                entities=set(entities), strength=strength, severity="High", lines=[], what="x", meaning="x")


GAP = pd.Timedelta("15min")
# cascade: scheduler, then api, then compute -> one incident, root = scheduler
inc = C.correlate([sig("nova-compute", 5), sig("nova-scheduler", 0), sig("nova-api", 3)], GAP, "Synthetic")
assert len(inc) == 1 and inc[0]["root_cause"] == "nova-scheduler" and [c["after_minutes"] for c in inc[0]["chain"]] == [0, 3, 5]
# a weak stray alarm a few minutes earlier must not become root cause
inc = C.correlate([sig("nova-scheduler", 0, strength=2.0), sig("nova-api", 9, strength=40.0)], GAP, "Synthetic")
assert inc[0]["root_cause"] == "nova-api"
# unrelated: different server, no dependency, different cause -> two incidents; far apart in time -> two incidents
assert len(C.correlate([sig("web", 0, category="network"), sig("db", 1, category="storage")], GAP, "x")) == 2
assert len(C.correlate([sig("nova-api", 0), sig("nova-api", 120)], GAP, "x")) == 2
# never across datasets, even with the same server name and entity
assert C.links(sig("a", 0, dataset="BGL", entities=["10.0.0.1"]), sig("a", 0, dataset="HDFS", entities=["10.0.0.1"])) == []
# shared entity links two otherwise unrelated servers
assert any("same" in r for r in C.links(sig("n1", 0, entities=["blk_5"], category="a"), sig("n2", 1, entities=["blk_5"], category="b")))
# team models: an agent below the Evaluator's trust gate adds nothing
real_skill = C.E.skill
C.E.skill = lambda stem: 0.0
assert C.team_signals_bgl() == [] and C.team_signals_hdfs() == []
C.E.skill = real_skill
# their signals cite real lines, and agreeing agents on one node merge into one incident that names both
hdfs = C.team_signals_hdfs()
raw = (Path(__file__).resolve().parents[1] / "loghub/HDFS/HDFS_2k.log").read_text(encoding="utf-8").splitlines()
assert hdfs and all(s["server"] in raw[l["lineStart"] - 1] for s in hdfs for l in s["lines"])
bgl = C.team_signals_bgl(before=pd.Timestamp("2005-12-04 19:00:00"))
assert bgl and all(l["timestamp"] < "2005-12-04 19:00:00" for s in bgl for l in s["lines"])
one = bgl[-1]
both = C.correlate([one, dict(one, source="Log Analysis")], GAP, "BGL")
assert len(both) == 1 and both[0]["agents"] == ["D line model", "Log Analysis"]

metrics, rows = C.score_synthetic()
assert metrics["incidents"] >= 16 and metrics["root_cause_correct"] == metrics["incidents"], (metrics, rows)
assert metrics["grouped_into_one"] == metrics["incidents"], (metrics, rows)
print("all correlation tests passed", metrics)
