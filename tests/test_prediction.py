"""Run: python tests/test_prediction.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
import prediction as P  # noqa: E402
import recommend as R  # noqa: E402

# NO FUTURE DATA: changing lines after hour t must not change any feature at or before t
rng = np.random.default_rng(0)
rows = [(h, m, bool(rng.random() < .2), False, False, f"msg{rng.integers(6)}") for h in range(100, 160) for m in ("R00-M0", "R01-M1")
        for _ in range(5)]
df = pd.DataFrame(rows, columns=["hour", "mid", "bad", "fatal", "alert", "tpl"])
later = df.copy()
later.loc[later.hour > 130, ["bad", "alert"]] = True
later.loc[later.hour > 130, "tpl"] = "brand new failure"
a, b = P.bgl_table(df.copy()), P.bgl_table(later.copy())
cols = [n for n, _ in P.BGL_FEATURES]
past = lambda t: t[t.hour <= 130].set_index(["hour", "mid"])[cols].sort_index()
pd.testing.assert_frame_equal(past(a), past(b))
# the target looks ONLY forward: an alert burst in hour 140 marks hours 137-139, not 140
burst = df.copy()
extra = pd.DataFrame([(140, "R00-M0", True, True, True, "boom")] * 20, columns=df.columns)
t = P.bgl_table(pd.concat([burst, extra], ignore_index=True))
y = t[t["mid"] == "R00-M0"].set_index("hour").y
assert [int(y[h]) for h in (136, 137, 138, 139, 140)] == [0, 1, 1, 1, 0], y.loc[135:141]

# explanation is exact: contributions + intercept == the model's logit
X, yy = rng.normal(size=(200, 3)), rng.integers(0, 2, 200)
sc, lr = P.fit(X, yy)
assert np.isclose(P.contributions(sc, lr, X[0]).sum() + lr.intercept_[0], lr.decision_function(sc.transform(X[:1]))[0])
# tiers rise with probability
order = {"Low": 0, "Medium": 1, "High": 2}
levels = [order[P.tier(p, P.BGL_HIGH, P.BGL_MEDIUM)] for p in np.linspace(0, 1, 50)]
assert levels == sorted(levels)

# outputs: metrics beside baselines, evidence and actions on every forecast, honesty labels
bgl = json.load(open(ROOT / "outputs/risk/BGL.json", encoding="utf-8"))
assert {"model", "persistence (last hour bad)", "trend (rising)", "while_still_quiet", "came_true_by_tier"} <= set(bgl["metrics"])
for f in bgl["forecasts"]:
    assert f["why"] and f["actions"] and isinstance(f["happened"], bool)
for name in ("OpenStack", "HDFS"):
    assert json.load(open(ROOT / f"outputs/risk/{name}.json", encoding="utf-8"))["validated"] is False
acts = R.recommend([dict(text="data TLB error interrupt")], driver="rising errors", probability=.4, level="High")
assert acts[0]["type"] == "drain node" and acts[0]["urgency"] == "now" and all(x["unknown"] for x in acts)
print("all prediction tests passed")
