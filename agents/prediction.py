"""Prediction Agent: which server is likely to fail in the next few windows, and why.
    python agents/prediction.py            # trains, scores honestly against baselines, writes outputs/risk/*.json
BGL (real): unit = midplane x hour, all 4.7M lines. Target = an alert burst (>= BURST labelled alerts) in the next K hours.
Synthetic: unit = service x minute. Target = that service enters failure within the next 15 minutes.
Features use only what is visible at that moment (log levels, templates, metrics). BGL alert labels are used ONLY as the target.
Logistic regression on purpose: every feature's push on the score is weight x value, so each forecast explains itself.
OpenStack / HDFS have too few failures to learn or score from: shown as trend-based risk, marked "not validated".
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recommend as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "risk"
OUT.mkdir(parents=True, exist_ok=True)
BGL = ROOT / "data" / "raw" / "bgl" / "BGL.log"
K, BURST = 3, 10
BAD = ("ERROR", "FATAL", "SEVERE", "WARNING", "FAILURE")


# ---------------------------------------------------------------- shared helpers
def fit(Xtr, ytr):
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(Xtr), ytr)
    return sc, lr


def contributions(sc, lr, row):
    """each feature's push on the log-odds. sum(push) + intercept == the model's logit."""
    return lr.coef_[0] * sc.transform(row.reshape(1, -1))[0]


def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f[:-1])]) if len(t) else 1.0


def tier(p, high, medium):
    return "High" if p >= high else "Medium" if p >= medium else "Low"


BGL_HIGH, BGL_MEDIUM = 0.25, 0.08          # plain probabilities: "High" must not mean a 9% chance


def scores(y, s, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum())
    prec, rec = tp / max(int(pred.sum()), 1), tp / max(int(y.sum()), 1)
    return dict(pr_auc=round(float(average_precision_score(y, s)), 4) if y.sum() else None, precision=round(prec, 4),
                recall=round(rec, 4), f1=round(2 * prec * rec / max(prec + rec, 1e-12), 4), alarms=int(pred.sum()),
                positives=int(y.sum()), rows=int(len(y)))


def eta(values, limit, min_slope):
    """straight-line guess of the steps left until `values` reaches `limit`, only while it is clearly rising.
    -> (steps, earliest, latest or None) or None. A guess, not a model: real growth is rarely straight."""
    v = np.asarray(values, dtype=float)
    if len(v) < 5 or v[-1] >= limit:
        return None
    x = np.arange(len(v))
    slope, start = np.polyfit(x, v, 1)
    if slope <= min_slope:
        return None
    err = np.sqrt(((v - (slope * x + start)) ** 2).sum() / max(len(v) - 2, 1) / ((x - x.mean()) ** 2).sum())
    left = limit - v[-1]
    low = slope - 2 * err
    return float(left / slope), float(left / (slope + 2 * err)), float(left / low) if low > min_slope / 4 else None


def eta_text(what, guess, unit="s"):
    if not guess:
        return None
    steps, early, late = guess
    if late is None:
        span = f" ({early:.0f} {unit} or later)"
    else:
        span = f" ({early:.0f}-{late:.0f} {unit})" if round(late) > round(early) else ""
    return f"{what} in about {steps:.0f} {unit}{span}, straight-line guess"


def why_text(names, push, values, n=3):
    order = np.argsort(-push)[:n]
    return [dict(feature=names[i][0], text=names[i][1].format(v=values[i]), push=round(float(push[i]), 2)) for i in order if push[i] > 0 and values[i] > 0]


# ---------------------------------------------------------------- BGL
BGL_FEATURES = [("bad_now", "{v:,.0f} warnings/errors in the last hour"), ("bad_3h", "{v:,.0f} warnings/errors over 3 hours"),
                ("bad_24h", "{v:,.0f} warnings/errors over 24 hours"), ("fatal_now", "{v:,.0f} fatal messages in the last hour"),
                ("lines_now", "{v:,.0f} log lines in the last hour"), ("new_now", "{v:,.0f} never-seen message type(s) in the last hour"),
                ("new_24h", "{v:,.0f} never-seen message type(s) in 24 hours"), ("kinds_now", "{v:,.0f} different message types in the last hour"),
                ("slope", "warnings/errors changed by {v:+,.0f} against 3 hours ago"),
                ("system_now", "{v:,.0f} warnings/errors across the whole system in the last hour"),
                ("system_24h", "{v:,.0f} system-wide warnings/errors over 24 hours"), ("quiet_for", "{v:,.0f} hour(s) since this midplane last complained")]
LOGGED = {"bad_now", "bad_3h", "bad_24h", "fatal_now", "lines_now", "system_now", "system_24h"}


def read_bgl():
    num = re.compile(r"\d+")
    rows, last = [], {}
    with open(BGL, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            p = line.rstrip("\n").split(None, 9)
            if len(p) < 10 or not p[1].isdigit():
                continue
            node, level = p[3], p[8]
            mid = node[:6] if node[:1] == "R" and node[3:5] == "-M" else "other"
            tpl = num.sub("#", p[9][:60])
            bad = level in BAD
            rows.append((int(p[1]) // 3600, mid, bad, level in ("FATAL", "FAILURE"), p[0] != "-", tpl))
            if bad:                                              # remember a recent bad line per (midplane, hour) as evidence
                last[(mid, int(p[1]) // 3600)] = (n, node, level, p[9][:200])
    return pd.DataFrame(rows, columns=["hour", "mid", "bad", "fatal", "alert", "tpl"]), last


def bgl_table(df):
    first = df.groupby("tpl").hour.min()
    df["new"] = df.hour.values == first.reindex(df.tpl).values
    g = df.groupby(["hour", "mid"])
    a = g.agg(bad=("bad", "sum"), fatal=("fatal", "sum"), alerts=("alert", "sum"), lines=("bad", "size"))
    a["kinds"] = g.tpl.nunique()
    a["new"] = df[df.new].groupby(["hour", "mid"]).tpl.nunique()
    hours = np.arange(df.hour.min(), df.hour.max() + 1)
    wide = {c: a[c].unstack("mid").reindex(hours).fillna(0) for c in a.columns}
    mids = [m for m in wide["bad"].columns if m != "other"]
    W = {c: wide[c][mids] for c in wide}
    bad, system = W["bad"], wide["bad"].sum(axis=1)
    since = pd.DataFrame({m: np.arange(len(hours)) - pd.Series(np.where(bad[m] > 0, np.arange(len(hours)), np.nan)).ffill().values
                          for m in mids}, index=hours).fillna(168).clip(upper=168)
    spread = lambda s: pd.DataFrame(np.repeat(s.values[:, None], len(mids), 1), index=hours, columns=mids)
    feats = {"bad_now": bad, "bad_3h": bad.rolling(3, min_periods=1).sum(), "bad_24h": bad.rolling(24, min_periods=1).sum(),
             "fatal_now": W["fatal"], "lines_now": W["lines"], "new_now": W["new"], "new_24h": W["new"].rolling(24, min_periods=1).sum(),
             "kinds_now": W["kinds"], "slope": bad - bad.shift(3).fillna(0), "system_now": spread(system),
             "system_24h": spread(system.rolling(24, min_periods=1).sum()), "quiet_for": since}
    burst = (W["alerts"] >= BURST).astype(int)
    future = burst[::-1].rolling(K, min_periods=1).max()[::-1].shift(-1)          # hours t+1 .. t+K only
    t = pd.DataFrame({k: v.stack() for k, v in feats.items()})
    t["burst"], t["y"] = burst.stack(), future.stack()
    t.index.names = ["hour", "mid"]
    return t.dropna(subset=["y"]).reset_index()


def X_of(t):
    return np.column_stack([np.log1p(t[n].values) if n in LOGGED else t[n].values for n, _ in BGL_FEATURES]).astype(float)


def run_bgl():
    df, last = read_bgl()
    t = bgl_table(df)
    h0, h1 = t.hour.min(), t.hour.max()
    c1, c2 = h0 + int((h1 - h0) * .6), h0 + int((h1 - h0) * .8)
    tr, va, te = t[t.hour < c1 - K], t[(t.hour >= c1) & (t.hour < c2 - K)], t[t.hour >= c2]   # gaps so targets don't leak
    sc, lr = fit(X_of(tr), tr.y.values)
    pv, pt = (lr.predict_proba(sc.transform(X_of(x)))[:, 1] for x in (va, te))
    thr = best_f1_threshold(va.y.values, pv)
    yt = te.y.values.astype(int)
    metrics = dict(unit="midplane x hour", target=f">= {BURST} alert lines in the next {K} hours", split="time order 60/20/20",
                   base_rate=round(float(yt.mean()), 4), model=scores(yt, pt, thr), validation=scores(va.y.values.astype(int), pv, thr))
    base = {"persistence (last hour bad)": ("bad_now", te.bad_now.values), "trend (rising)": ("slope", te.slope.values)}
    for name, (col, st) in base.items():
        metrics[name] = scores(yt, st.astype(float), best_f1_threshold(va.y.values, va[col].values.astype(float)))
    quiet = (te.bad_3h.values == 0) & (te.burst.values == 0)                      # alarm raised while nothing looked wrong
    metrics["while_still_quiet"] = dict(model=scores(yt[quiet], pt[quiet], thr))
    metrics["while_still_quiet"]["persistence"] = scores(yt[quiet], te.bad_now.values[quiet].astype(float), 1.0)

    te = te.assign(p=pt, quiet=quiet)
    onsets, leads, quiet_leads = 0, [], []
    for mid, g in te.groupby("mid"):
        g = g.sort_values("hour").reset_index(drop=True)
        for i in np.where((g.burst.values == 1) & (g.burst.shift(1).fillna(0).values == 0))[0]:
            onsets += 1
            prior = g.iloc[max(i - K, 0):i]
            hit = prior[prior.p >= thr]
            if len(hit):
                leads.append(int(g.hour[i] - hit.hour.iloc[0]))
                if hit.quiet.iloc[0]:
                    quiet_leads.append(int(g.hour[i] - hit.hour.iloc[0]))
    metrics["lead_time"] = dict(bursts_started=onsets, warned_before=len(leads), median_hours=float(np.median(leads)) if leads else None,
                                warned_while_quiet=len(quiet_leads))

    tiers = np.where(pt >= BGL_HIGH, "High", np.where(pt >= BGL_MEDIUM, "Medium", "Low"))
    metrics["came_true_by_tier"] = {k: f"{int(yt[tiers == k].sum())} of {int((tiers == k).sum())}" for k in ("High", "Medium", "Low")}

    # forecasts to show: the strongest alarms in the unseen test period, hits AND misses, one per midplane
    alarms, seen = [], set()
    for r in te[(te.p >= thr) & (te.burst == 0)].sort_values("p", ascending=False).itertuples():
        if r.mid in seen:
            continue
        seen.add(r.mid)
        row = te.loc[r.Index]
        x = X_of(te.loc[[r.Index]])[0]
        why = why_text(BGL_FEATURES, contributions(sc, lr, x), np.array([row[n] for n, _ in BGL_FEATURES], dtype=float))
        ev = [dict(file="BGL.log", lineStart=n, lineEnd=n, service=node, severity=lvl, text=msg)
              for h in range(int(r.hour), int(r.hour) - 24, -1) if (r.mid, h) in last for n, node, lvl, msg in [last[(r.mid, h)]]][:3]
        recent = te[(te["mid"] == r.mid) & (te.hour <= r.hour) & (te.hour > r.hour - 6)].sort_values("hour").bad_now.values
        slope = float(np.polyfit(range(len(recent)), recent, 1)[0]) if len(recent) > 2 else 0.0
        eta = f"about {max(int((BURST - recent[-1]) / slope), 1)} hour(s) at the current rise (rough estimate)" if slope > 0 and recent[-1] < BURST else None
        later = te[(te["mid"] == r.mid) & (te.hour > r.hour) & (te.hour <= r.hour + K) & (te.burst == 1)]
        alarms.append(dict(server=r.mid, at=str(pd.Timestamp((int(r.hour) + 1) * 3600, unit="s")), probability=round(float(r.p), 3),
                           tier=tier(r.p, BGL_HIGH, BGL_MEDIUM), why=why, evidence=ev, time_to_threshold=eta, horizon=f"next {K} hours",
                           happened=bool(len(later)), happened_after_hours=int(later.hour.min() - r.hour) if len(later) else None,
                           actions=R.recommend(ev, driver="rising errors" if slope > 0 else "recent errors", probability=float(r.p), level=tier(r.p, BGL_HIGH, BGL_MEDIUM))))
        if len(alarms) == 8:
            break
    return dict(dataset="BGL", validated=True, threshold=round(thr, 4), metrics=metrics, forecasts=alarms,
                note="Replayed on the last 20% of BGL, which the model never saw. 'happened' is checked against BGL's own labels.")


# ---------------------------------------------------------------- synthetic metrics
SYN = ["cpu", "mem", "latency_ms", "errors"]
SYN_NAMES = [(f"{c}_{k}", f"{label} {verb} {{v:+.1f}} (in usual spreads)") for c, label in
             zip(SYN, ["CPU", "memory", "response time", "error count"]) for k, verb in (("level", "above normal by"), ("slope", "rising by"))]
SCALE = {"cpu": 5.0, "mem": 2.0, "latency_ms": 30.0, "errors": 1.0}


def syn_features(g):
    cols = []
    for c in SYN:
        x = g[c].to_numpy(float)
        hist = np.stack([np.r_[np.full(60 * k, np.nan), x[:-60 * k]] for k in range(1, 7)])      # same minute, earlier hours
        r = pd.Series(np.nan_to_num(x - np.nanmedian(hist, 0)) / SCALE[c]).rolling(3, min_periods=1).median()
        cols += [r.to_numpy(), (r - r.shift(8)).fillna(0).to_numpy()]
    return np.clip(np.column_stack(cols), -30, 30)


def syn_load(seed):
    sfx = "" if seed == 7 else f"_seed{seed}"
    p = ROOT / "outputs" / f"synth_metrics{sfx}.parquet"
    if not p.exists():
        subprocess.run([sys.executable, str(ROOT / "training" / "synth_metrics.py")] + ([] if seed == 7 else [str(seed)]), check=True,
                       capture_output=True)
    out = []
    for svc, g in pd.read_parquet(p).groupby("service"):
        g = g.sort_values("ts").reset_index(drop=True)
        fail = (g.phase == "failure").astype(int)
        soon = fail[::-1].rolling(15, min_periods=1).max()[::-1].shift(-1).fillna(0)             # failure within next 15 min
        out.append(dict(seed=seed, svc=svc, g=g, X=syn_features(g), y=soon.values.astype(int), ok=(fail.values == 0) & (g.index >= 60)))
    return out


def run_synth():
    import warnings
    warnings.filterwarnings("ignore")
    sets = {k: [x for s in seeds for x in syn_load(s)] for k, seeds in
            {"train": [7, 11, 12, 13, 14, 15, 16, 17, 18], "val": [21, 22, 23], "test": [101, 202, 303]}.items()}
    cat = lambda part: (np.vstack([d["X"][d["ok"]] for d in sets[part]]), np.concatenate([d["y"][d["ok"]] for d in sets[part]]))
    (Xtr, ytr), (Xv, yv), (Xt, yt) = cat("train"), cat("val"), cat("test")
    sc, lr = fit(Xtr, ytr)
    pv, pt = lr.predict_proba(sc.transform(Xv))[:, 1], lr.predict_proba(sc.transform(Xt))[:, 1]
    thr = best_f1_threshold(yv, pv)
    persist = lambda part: np.concatenate([d["g"].errors.values[d["ok"]] for d in sets[part]]).astype(float)
    metrics = dict(unit="service x minute", target="failure within the next 15 minutes", split="different random seeds",
                   data="SYNTHETIC", base_rate=round(float(yt.mean()), 4), model=scores(yt, pt, thr))
    metrics["persistence (errors now)"] = scores(yt, persist("test"), best_f1_threshold(yv, persist("val")))
    total, warned, leads, false_min, forecasts = 0, 0, [], 0, []
    for d in sets["test"]:
        p = lr.predict_proba(sc.transform(d["X"]))[:, 1]
        alarm = pd.Series((p >= thr) & d["ok"]).rolling(2).sum().ge(2).to_numpy()                # two minutes in a row
        false_min += int((alarm & (d["y"] == 0)).sum())
        g = d["g"]
        starts = np.where((g.phase == "failure").values & (g.phase.shift(1) != "failure").values)[0]
        for i in starts:
            total += 1
            hit = np.where(alarm[max(i - 30, 0):i])[0]
            if not len(hit):
                continue
            warned += 1
            j = max(i - 30, 0) + hit[0]
            leads.append(int(i - j))
            if d["seed"] == 101:
                push = contributions(sc, lr, d["X"][j])
                svc = d["svc"]
                forecasts.append(dict(server=svc, at=str(g.ts[j]), probability=round(float(p[j]), 3), tier=tier(p[j], thr, thr / 3),
                                      why=why_text(SYN_NAMES, push, d["X"][j]), evidence=[], time_to_threshold=None,
                                      horizon="next 15 minutes", happened=True, happened_after_minutes=int(i - j),
                                      actions=R.recommend([], driver=R.driver_of([SYN_NAMES[k][0] for k in np.argsort(-push)[:2]]),
                                                          probability=float(p[j]), level=tier(p[j], thr, thr / 3))))
    metrics["lead_time"] = dict(failures=total, warned_before=warned, median_minutes=float(np.median(leads)) if leads else None,
                                false_alarm_minutes_per_hour=round(false_min / (len(sets["test"]) * 35), 2))
    return dict(dataset="Synthetic", validated=True, threshold=round(thr, 4), metrics=metrics, forecasts=forecasts[:6],
                note="SYNTHETIC CPU/memory/latency/error data with scripted failures; trained and tested on different random seeds.")


# ---------------------------------------------------------------- datasets too small to learn from
def run_trend(name):
    s = json.load(open(ROOT / "outputs" / "log_agent" / f"{name}.json", encoding="utf-8"))
    out = []
    for t in s["server_trends"]:
        tail, usual = t["series"][-6:], float(np.median(t["series"]))
        level = float(np.mean(tail))
        rising = len(tail) > 2 and np.polyfit(range(len(tail)), tail, 1)[0] > 0
        risk = "High" if level > 3 * usual + 3 and rising else "Medium" if level > usual + 2 or rising else "Low"
        out.append(dict(server=t["server"], at=s["time_range"][1], probability=None, tier=risk,
                        why=[dict(feature="trend", text=f"last windows averaged {level:.0f} against a usual {usual:.0f}"
                                                        + (", and rising" if rising else ""), push=None)],
                        evidence=t["evidence"], time_to_threshold=None, horizon="not estimated", happened=None,
                        actions=R.recommend(t["evidence"], driver="rising errors" if rising else "recent errors", probability=None, level=risk)))
    out.sort(key=lambda x: {"High": 0, "Medium": 1, "Low": 2}[x["tier"]])
    return dict(dataset=name, validated=False, forecasts=out, metrics=None,
                note="NOT VALIDATED: too few failures in this data to train or score a predictor. Risk is a simple trend rule.")


if __name__ == "__main__":
    for res in [run_bgl(), run_synth(), run_trend("OpenStack"), run_trend("HDFS")]:
        json.dump(res, open(OUT / f"{res['dataset']}.json", "w", encoding="utf-8"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"\n{res['dataset']}: {len(res['forecasts'])} forecasts, validated={res['validated']}")
        if res["metrics"]:
            for k, v in res["metrics"].items():
                print(f"  {k}: {v}")
