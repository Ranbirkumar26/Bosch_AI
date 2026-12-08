import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .signals import PHASES, PHASE_LABEL, robust_stats

Z_FLOOR = 6.0

def _instance_hits(L_test: pd.DataFrame, flagged_minutes: pd.Series) -> set:
    """A VM counts as caught if any flagged minute overlaps its creation path (claim to spawned)."""
    hits = set()
    fm = pd.to_datetime(pd.Series(flagged_minutes)).sort_values().values
    for inst, row in L_test.iterrows():
        start, end = row["claim"].floor("min"), (row["spawned"] if pd.notna(row["spawned"]) else row["vm_started"])
        if ((fm >= np.datetime64(start)) & (fm <= np.datetime64(end))).any():
            hits.add(inst)
    return hits


def score(name, L, flagged_test_instances, holdout_alerts, holdout_hours, how, detect_ts=None):
    test = L[L["role"] == "test"]
    truth = set(test.index[test["labeled_failure"]])
    flagged = set(flagged_test_instances)
    tp, fp, fn = len(flagged & truth), len(flagged - truth), len(truth - flagged)
    return {"detector": name, "how": how, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
            "holdout_false_alarms": int(holdout_alerts),
            "false_alarms_per_day": round(24 * holdout_alerts / holdout_hours, 1) if holdout_hours else None}

def error_spike_detector(minutes: pd.DataFrame):
    base = robust_stats(minutes.loc[minutes.role == "train", "warnings"])
    m = minutes.copy()
    m["warn_z"] = (m["warnings"] - base["median"]) / base["scale"]
    m["alert"] = (m["errors"] > 0) | (m["warn_z"] > Z_FLOOR)
    return m, base

def iforest_detector(tmm: pd.DataFrame, seed: int = 7):
    X = tmm.copy()
    total = X.sum(axis=1).replace(0, 1)
    P = X.div(total, axis=0)
    P["log_total"] = np.log1p(total)
    roles = P.index.get_level_values("role")
    model = IsolationForest(n_estimators=300, random_state=seed, contamination="auto")
    model.fit(P[roles == "train"])
    s = -model.score_samples(P)  # higher = more anomalous
    thr = float(np.quantile(s[roles == "train"], 0.995))
    out = pd.DataFrame({"score": s, "alert": s > thr}, index=P.index).reset_index()
    return out, thr

def sequence_novelty(L: pd.DataFrame):
    seen = set(L.loc[L.role == "train", "template_bag"])
    flags = ~L["template_bag"].isin(seen)
    return flags

def phase_baselines(L: pd.DataFrame) -> dict:
    train = L[L.role == "train"]
    return {col: robust_stats(train[col]) for _, _, col, _ in PHASES}


def phase_zscores(L: pd.DataFrame, base: dict) -> pd.DataFrame:
    Z = pd.DataFrame(index=L.index)
    for col, b in base.items():
        Z[col] = (L[col] - b["median"]) / b["scale"]
    return Z


MIN_EXCESS_S = 2.0  
MIN_EXCESS_REL = 0.25 


def phase_limit(b: dict) -> float:
    return max(b["median"] + Z_FLOOR * b["scale"], b["median"] + max(MIN_EXCESS_S, MIN_EXCESS_REL * b["median"]))


def timing_detector(L: pd.DataFrame, base: dict, skip=("ready_to_delete",), gated: bool = True):
    Z = phase_zscores(L, base)
    cols = [c for c in Z.columns if c not in skip]
    if gated:
        over = pd.DataFrame({c: L[c] > phase_limit(base[c]) for c in cols})
    else:
        over = Z[cols] > Z_FLOOR
    excess = pd.DataFrame({c: (L[c] - base[c]["median"]) / base[c]["median"] for c in cols})
    flags = over.any(axis=1)
    worst_phase = excess.where(over).fillna(-np.inf).idxmax(axis=1).where(flags)
    worst_z = Z[cols].max(axis=1)
    return flags, worst_phase, worst_z, Z


# 5. ours: missing event watchdog (replay, uses only past events) -----------------------------
def watchdog(L: pd.DataFrame, base: dict, phase: str = "image_to_boot"):
    b = base[phase]
    limit = phase_limit(b)
    rows = []
    for inst, r in L.iterrows():
        dur = r[phase]
        if pd.notna(dur) and dur > limit:
            alert_ts = r["image"] + pd.Timedelta(seconds=limit)
            rows.append({"instance_id": inst, "role": r["role"], "run": r["run"],
                         "labeled_failure": bool(r["labeled_failure"]),
                         "image_ts": r["image"], "alert_ts": alert_ts, "vm_started_ts": r["vm_started"],
                         "spawned_ts": r["spawned"], "phase_seconds": dur, "limit_seconds": limit})
    W = pd.DataFrame(rows)
    if len(W):
        W["lead_vs_boot_s"] = (W["vm_started_ts"] - W["alert_ts"]).dt.total_seconds()
        W["lead_vs_spawn_report_s"] = (W["spawned_ts"] - W["alert_ts"]).dt.total_seconds()
    return W, limit


def burst_precursor(L: pd.DataFrame, slow: pd.Series, limit: float, horizon_min: int = 5):
    rows = []
    for role, grp in L.assign(slow=slow).groupby("role"):
        g = grp.sort_values("image")
        s = g[g["slow"]]
        for inst, r in s.iterrows():
            alert_ts = r["image"] + pd.Timedelta(seconds=limit)
            nxt = s[(s["image"] > r["image"]) & (s["image"] <= r["image"] + pd.Timedelta(minutes=horizon_min))]
            rows.append({"role": role, "instance_id": inst, "image_ts": r["image"], "alert_ts": alert_ts,
                         "followed_by": len(nxt),
                         "next_slow_ids": list(nxt.index),
                         "warning_before_next_s": [round((t - alert_ts).total_seconds(), 1) for t in nxt["image"]]})
    B = pd.DataFrame(rows)
    windows = {role: max(1, int((g["image"].max() - g["image"].min()).total_seconds() // (60 * horizon_min)))
               for role, g in L.groupby("role")}
    return B, windows


def concurrent_activity(df: pd.DataFrame, L: pd.DataFrame, slow: pd.Series, phase=("image", "vm_started")):
    comp = df[(df["service"] == "nova-compute")]
    out = {}
    for label, ids in [("slow", L.index[slow & (L.role == "test")]), ("normal", L.index[~slow & (L.role == "test")])]:
        secs, counts = 0.0, {}
        for inst in ids:
            a, b = L.at[inst, phase[0]], L.at[inst, phase[1]]
            if pd.isna(a) or pd.isna(b):
                continue
            w = comp[(comp["ts"] > a) & (comp["ts"] < b) & (comp["instance_id"] != inst)]
            secs += (b - a).total_seconds()
            for t, n in w["template_id"].value_counts().items():
                counts[t] = counts.get(t, 0) + n
        out[label] = (secs, counts)
    rows = []
    for t in set(out["slow"][1]) | set(out["normal"][1]):
        rs = out["slow"][1].get(t, 0) / max(out["slow"][0], 1e-9)
        rn = out["normal"][1].get(t, 0) / max(out["normal"][0], 1e-9)
        rows.append({"template_id": t, "slow_rate_per_min": round(60 * rs, 2), "normal_rate_per_min": round(60 * rn, 2),
                     "lift": round(rs / rn, 2) if rn > 0 else None, "slow_count": out["slow"][1].get(t, 0)})
    R = pd.DataFrame(rows)
    if len(R):
        R = R.sort_values("slow_rate_per_min", ascending=False)
    return R, out["slow"][0], out["normal"][0]


def signal_discovery(L: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    inst_cols = [c for _, _, c, _ in PHASES] + [c for c in L.columns if c.startswith("took_")]
    min_cols = ["lines", "errors", "warnings", "api_p95", "api_req", "api_404_rate", "api_5xx"]
    for level, frame, cols in [("per VM", L, inst_cols), ("per minute", minutes, min_cols)]:
        for c in cols:
            tr = frame.loc[frame.role == "train", c].dropna()
            if tr.empty:
                continue
            b = robust_stats(tr)
            z = (frame[c] - b["median"]) / b["scale"]
            hz = z[frame.role == "holdout"].dropna()
            tz = z[frame.role == "test"].dropna()
            hmax = float(hz.max()) if len(hz) else 0.0
            bar = max(Z_FLOOR, hmax)
            rows.append({"signal": c, "level": level, "label": PHASE_LABEL.get(c, c),
                         "healthy_median": round(b["median"], 3), "healthy_p99": round(b["p99"], 3),
                         "holdout_max_z": round(hmax, 1), "test_max_z": round(float(tz.max()), 1) if len(tz) else 0.0,
                         "test_points_beyond_healthy": int((tz > bar).sum()),
                         "surprise": round(float(tz.max()) / max(hmax, 1.0), 2) if len(tz) else 0.0})
    R = pd.DataFrame(rows).sort_values(["test_points_beyond_healthy", "surprise"], ascending=False)
    return R.reset_index(drop=True)
