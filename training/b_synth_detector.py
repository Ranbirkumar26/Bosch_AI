"""Agent B on the synthetic metrics layer (scenarios S1-S5). Run `synth_metrics.py` first.
Per service: seasonal-residual features (value minus median of the same minute in the previous hours, kills the hourly
imagecache decoy) + 10-min slope -> IsolationForest fitted on label==0 minutes only (labels never used for fitting).
Alarm = score above the 99.5th pct of normal train score for >= SUSTAIN minutes in a row (short spikes ignored).
Reports minute-level P/R/F1, per-incident lead time and false alarms/hour. Findings = alarm episodes.
"""
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from common import OUT, Finding, ecdf_scorer, report, write_findings

warnings.filterwarnings("ignore")
COLS, SUSTAIN, Q, WARM = ["cpu", "mem", "latency_ms", "errors"], 3, .995, 60
ap = argparse.ArgumentParser()
ap.add_argument("--heldout", type=int, help="seed of a fresh synth_metrics.py run: apply the SAVED models, no refit, no tuning")
HELD = ap.parse_args().heldout
SFX = f"_seed{HELD}" if HELD else ""
df = pd.read_parquet(OUT / f"synth_metrics{SFX}.parquet")
inc = {i["id"]: i for i in json.load(open(OUT / f"incidents{SFX}.json"))}
saved = joblib.load(OUT / "models" / "B_synth_iforest.joblib") if HELD else None


def feats(g):
    F = {}
    for c in COLS:
        x = g[c].to_numpy(float)
        hist = np.stack([np.r_[np.full(60 * k, np.nan), x[:-60 * k]] for k in range(1, 13)])
        r = np.nan_to_num(x - np.nanmedian(hist, 0))          # seasonal residual (same minute, previous hours)
        s = pd.Series(r).rolling(5, min_periods=1).mean()
        F[c], F[c + "_slope"] = r, ((s - s.shift(10)).fillna(0) / 10).to_numpy()
    return pd.DataFrame(F)


res, eps, models, cals = [], [], {}, {}
for svc, g in df.groupby("service"):
    g = g.sort_values("ts").reset_index(drop=True)
    X = feats(g)
    ok = (g.label == 0) & (g.index >= WARM)
    if HELD:                                                   # frozen model: nothing below is refit or re-thresholded
        m = saved[svc]
        Z = ((X - m["med"]) / m["sd"]).clip(-50, 50).to_numpy()
        sus = pd.Series(-m["iso"].score_samples(Z)).rolling(SUSTAIN).min().fillna(0).to_numpy()
        zs = pd.Series(np.abs(Z).max(1)).rolling(SUSTAIN).min().fillna(0).to_numpy()
        comb = np.maximum(sus / m["thr_iso"], zs / m["thr_z"])
        res.append(g.assign(sus=comb, alarm=comb >= 1.0, idx=g.index).join(pd.DataFrame(Z, columns=X.columns).add_prefix("z_")))
        continue
    # robust scale from normals only; floor at the plain std because MAD is 0 for sparse counts (errors ~ Poisson(0.2))
    sd = np.maximum((X[ok] - X[ok].median()).abs().median() * 1.4826, X[ok].std()) + 1e-6
    Z = ((X - X[ok].median()) / sd).clip(-50, 50).to_numpy()
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Z[ok.to_numpy()])
    raw = -iso.score_samples(Z)
    sus = pd.Series(raw).rolling(SUSTAIN).min().fillna(0).to_numpy()    # must stay high SUSTAIN minutes
    # ensemble: IsolationForest (multi-signal shape) + max |z| (one extreme signal; IF can miss a single-feature jump).
    # each part is normalised by its own 99.5th pct on normal train minutes, final score = max of the two.
    zs = pd.Series(np.abs(Z).max(1)).rolling(SUSTAIN).min().fillna(0).to_numpy()
    ti, tz = (float(np.quantile(v[ok.to_numpy()], Q)) for v in (sus, zs))
    comb = np.maximum(sus / ti, zs / tz)
    thr = 1.0
    models[svc] = dict(iso=iso, med=X[ok].median(), sd=sd, thr_iso=ti, thr_z=tz)
    cals[svc] = ecdf_scorer(comb[ok.to_numpy()])
    res.append(g.assign(sus=comb, alarm=comb >= thr, idx=g.index).join(
        pd.DataFrame(Z, columns=X.columns).add_prefix("z_")))
R = pd.concat(res, ignore_index=True)
R = R[R.idx >= WARM]
if not HELD:
    joblib.dump(models, OUT / "models" / "B_synth_iforest.joblib")

# incident-level: first alarm on an involved service, from 20 min before precursor to failure end
inc_res = {}
for i in ["S1", "S2", "S3", "S4"]:
    d = inc[i]; t0 = pd.Timestamp(d["precursor_start_ts"]) - pd.Timedelta("20min"); t1 = pd.Timestamp(d["failure_end_ts"])
    a = R[R.alarm & R.service.isin(d["services"]) & R.ts.between(t0, t1)]
    fs = pd.Timestamp(d["failure_start_ts"])
    first = a.sort_values("ts").iloc[0] if len(a) else None
    inc_res[i] = dict(detected=first is not None, lead_min=None if first is None else int((fs - first.ts).total_seconds() // 60),
                      first_service=None if first is None else first.service, root_cause=d["root_cause"],
                      before_failure=None if first is None else bool(first.ts < fs))
hrs = R.ts.nunique() / 60
fa_norm = int((R.alarm & (R.label == 0) & (R.phase == "normal")).sum())
fa_decoy = int((R.alarm & (R.phase == "decoy")).sum())
print(json.dumps(inc_res, indent=1))
print(f"false alarm minutes: normal={fa_norm} decoy={fa_decoy} of decoy {int((R.phase == 'decoy').sum())} min | {(fa_norm + fa_decoy) / hrs / 3:.2f}/hour/service")

report(f"B_synth_heldout{SFX}" if HELD else "B_synth_iforest", R.label.to_numpy(), R.sus.to_numpy(), 1.0,
       dict(dataset="openstack+synthetic", sustain_min=SUSTAIN, false_alarm_min_normal=fa_norm, false_alarm_min_decoy=fa_decoy,
            incidents=inc_res))

# findings = alarm episodes (consecutive alarm minutes per service)
if HELD:                       # no saved ECDF for held-out data: score = the normalised combined score, capped at 1
    cals = {svc: (lambda x: min(float(x), 1.0)) for svc in saved}
out = []
for svc, g in R.groupby("service"):
    g = g.sort_values("ts")
    for _, e in g[g.alarm].groupby((~g.alarm).cumsum()[g.alarm]):
        zc = [c for c in e.columns if c.startswith("z_")]
        top = e[zc].abs().mean().sort_values(ascending=False).head(3)
        ph = e.phase.mode()[0]
        out.append(Finding("B_synth_ts", "openstack_synth", "window", f"{svc}|{e.ts.min().isoformat()}",
                           cals[svc](e.sus.max()), True, 1.0, file="synth_metrics",
                           ts_start=str(e.ts.min()), ts_end=str(e.ts.max() + pd.Timedelta("1min")),
                           evidence=[{"line": None, "text": None, "note": f"{k[2:]} |z|={v:.1f}"} for k, v in top.items()],
                           model="iforest+maxz+seasonal+sustain", label=int(e.label.max())))
write_findings(f"B_synth_ts{SFX}", out)
