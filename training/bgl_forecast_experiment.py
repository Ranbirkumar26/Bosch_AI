"""One attempt to improve the BGL failure forecast. Choose on VALIDATION only, then report the test result once.
    python training/bgl_forecast_experiment.py        -> outputs/risk_experiment_BGL.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import prediction as P  # noqa: E402


def extra_features(t):
    """more history, all from the current hour or earlier."""
    t = t.sort_values(["mid", "hour"]).reset_index(drop=True)
    g = t.groupby("mid", sort=False)
    roll = lambda col, n, how: g[col].transform(lambda s: getattr(s.rolling(n, min_periods=1), how)())
    last_burst = t.hour.where(t.burst == 1).groupby(t["mid"]).ffill()
    more = pd.DataFrame({"bursts_7d": roll("burst", 168, "sum"), "bad_7d": np.log1p(roll("bad_now", 168, "sum")),
                         "bad_max_24h": np.log1p(roll("bad_now", 24, "max")), "new_7d": roll("new_now", 168, "sum"),
                         "since_burst": (t.hour - last_burst).fillna(2000).clip(upper=2000),
                         "rack_bad": np.log1p(t.groupby([t.hour, t["mid"].str[:3]]).bad_now.transform("sum")),
                         "hour_of_day": t.hour % 24})
    return t, more.to_numpy(float)


def main():
    t, _ = P.read_bgl()
    t, more = extra_features(P.bgl_table(t))
    h0, h1 = t.hour.min(), t.hour.max()
    c1, c2 = h0 + int((h1 - h0) * .6), h0 + int((h1 - h0) * .8)
    parts = {"train": (t.hour < c1 - P.K).values, "val": ((t.hour >= c1) & (t.hour < c2 - P.K)).values, "test": (t.hour >= c2).values}
    y = t.y.values.astype(int)
    quiet = ((t.bad_3h == 0) & (t.burst == 0)).values
    base = P.X_of(t)
    results = []
    for features, X in (("current", base), ("current + history", np.column_stack([base, more]))):
        for model in ("logistic regression", "gradient boosting"):
            if model == "logistic regression":
                sc, m = P.fit(X[parts["train"]], y[parts["train"]])
                p = m.predict_proba(sc.transform(X))[:, 1]
            else:
                m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200,
                                                   random_state=0).fit(X[parts["train"]], y[parts["train"]])
                p = m.predict_proba(X)[:, 1]
            thr = P.best_f1_threshold(y[parts["val"]], p[parts["val"]])
            row = dict(model=model, features=features, validation=P.scores(y[parts["val"]], p[parts["val"]], thr),
                       test=P.scores(y[parts["test"]], p[parts["test"]], thr),
                       test_while_quiet=P.scores(y[parts["test"] & quiet], p[parts["test"] & quiet], thr))
            results.append(row)
            print(f"{model:20} {features:18} val PR-AUC {row['validation']['pr_auc']} | test PR-AUC {row['test']['pr_auc']} "
                  f"precision {row['test']['precision']} recall {row['test']['recall']} | quiet PR-AUC {row['test_while_quiet']['pr_auc']}")
    chosen = max(results, key=lambda r: r["validation"]["pr_auc"])
    print("chosen on validation:", chosen["model"], "/", chosen["features"])
    json.dump(dict(results=results, chosen=chosen), open(P.ROOT / "outputs" / "risk_experiment_BGL.json", "w"), indent=1)


if __name__ == "__main__":
    main()
