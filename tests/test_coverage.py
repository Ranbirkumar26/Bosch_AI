"""Run: python tests/test_coverage.py   (needs outputs from the agents)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import coverage as C  # noqa: E402

r = C.build()
assert len(r["scenarios"]) == 5
for s in r["scenarios"]:
    assert s["status"] in ("covered", "partial", "not available") and any(c.isdigit() for c in s["number"]), s
    assert s["section"] in ("anomalies", "risk", "incidents", "end-to-end"), s
real = [d for d in r["datasets"] if d["name"] != "Lab"]
assert {d["name"] for d in real} == {"BGL", "HDFS", "OpenStack"}
for d in real:                      # timestamps, components, warnings or errors, a known failure; no invented metrics
    assert d["period"][0] < d["period"][1] and d["components"] and d["warnings"] + d["errors"] and d["known_failures"], d
    assert d["metrics"] == "none in this dataset"
assert len(r["scope"]) == 5
print("all coverage tests passed")
