"""Run: python tests/test_explain.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import explain as X  # noqa: E402


def rows(*groups, level="ERROR"):
    out = []
    for i, (template, n) in enumerate(groups, 1):
        out += [dict(EventTemplate=template, EventId=f"E{i}", content=template, severity=level, dataset="X", file="a.log",
                     timestamp=pd.Timestamp("2005-06-12 01:00:05"), lineNumber=i)] * n
    return pd.DataFrame(out)


r = rows(("data TLB error interrupt", 90), ("instruction address: <HEX>", 10))
e = X.explain("error_spike", r, where="KERNEL", start="2005-06-12 01:00", bucket="1h", observed=100, normal=0, threshold=8)
# drivers add up and shares are right
assert sum(d["count"] for d in e["xai"]["drivers"]) == 100 and e["xai"]["drivers"][0]["share"] == 0.9
# counterfactual: removing the named templates really leaves fewer than the alarm level, and removing one less would not
cf = e["xai"]["counterfactual"]
assert cf["remaining"] == len(r[~r.EventId.isin(cf["remove"])]) < cf["threshold"]
assert len(r[~r.EventId.isin(cf["remove"][:-1])]) >= cf["threshold"]
assert "100 error records" in e["reason"] and "01:00 and 02:00" in e["reason"]
# known pattern wins over the dump lines
assert e["points_to"]["confidence"] == "known pattern" and "memory" in e["points_to"]["category"]
# the real error beats a pile of stack-trace lines
p = X.points_to(rows(('File "/usr/lib/x.py", line <NUM>', 50), ("Stderr: qemu-img: Could not open disk", 3)))
assert p["category"] == "storage"
# unknown stays unknown; no invented security claims
p = X.points_to(rows(("something nobody has seen", 5)))
assert p["confidence"] == "unknown" and "security" not in p["category"]
assert "security" in X.points_to(rows(("LOGIN chdir(/x) failed: Permission denied", 4)))["category"]
# harmless volume spike is not given a fault
assert X.explain("normal_spike", r, where="x", start="2005-06-12", bucket="1h", observed=900, normal=100)["points_to"]["category"] == "normal load"
# the five plain answers are always present and honest about the rating
st = e["story"]
assert all(st[k] for k in ("what", "why_error", "how", "when", "rated")) and st["rated"].startswith("HIGH")
w = X.explain("warning_spike", rows(("Got exception while serving blk_1 to /10.0.0.1", 9), level="WARN"), where="dn", start="2008-11-10 08:00",
              bucket="1h", observed=9, normal=0, threshold=8, severity="Medium", before=[0, 0, 1])["story"]
assert w["rated"].startswith("MEDIUM") and "block" in w["what"] and "WARN" in w["why_error"] and "0, 0, 1" in w["how"]
print("all explain tests passed")
