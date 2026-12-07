"""SYNTHETIC CPU/mem/latency/error metrics + scripted incidents for the 5 mandatory scenarios.
The real OpenStack logs have no metrics and only ~4 injected failures, so this layer gives us known, labelled failures.
Say so in the demo: metrics are synthetic, logs are real. Deterministic (seed). Outputs in ../outputs/:
  synth_metrics.parquet : ts, service, cpu, mem, latency_ms, errors, label, phase, incident_id   (1 row / minute / service)
  synth_logs.parquet    : ERROR lines for the synthetic errors, same schema as openstack_parsed.parquet
  incidents.json        : ground truth (scenario, root cause, precursor/failure times, recommended action)
label=1 for precursor+failure minutes of S1-S4 (we want an EARLY warning); decoys and normal = 0.
"""
import json
import sys

import numpy as np
import pandas as pd

from common import OUT

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7          # 7 = the reference dataset; other seeds = held-out incidents
SFX = "" if SEED == 7 else f"_seed{SEED}"
START, MINUTES = pd.Timestamp("2017-05-16 00:00"), 36 * 60
SERVICES = ["nova-api", "nova-compute", "nova-scheduler"]
rng = np.random.default_rng(SEED)
t = np.arange(MINUTES)

BASE = {"nova-api": dict(cpu=30, lat=120, err=.15), "nova-compute": dict(cpu=45, lat=250, err=.2),
        "nova-scheduler": dict(cpu=20, lat=60, err=.05)}


def ar1(n, phi=.9, s=1.0):
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, s)
    return x


def baseline(svc):
    b = BASE[svc]
    diurnal = np.sin(2 * np.pi * (t - 360) / 1440)                 # daily load cycle
    return pd.DataFrame({
        "cpu": np.clip(b["cpu"] + 8 * diurnal + ar1(MINUTES, .9, 1.2), 2, 99),
        "mem": np.clip(55 + 3 * diurnal + np.cumsum(rng.normal(0, .02, MINUTES)) + ar1(MINUTES, .95, .3), 20, 99),
        "latency_ms": b["lat"] * np.exp(.15 * ar1(MINUTES, .8, .5)) * (1 + .1 * diurnal),
        "errors": rng.poisson(b["err"], MINUTES).astype(float),
        "label": 0, "phase": "normal", "incident_id": ""})


M = {s: baseline(s) for s in SERVICES}
# held-out seeds move every incident by up to +-60 min and scale its magnitude 0.7-1.3x (seed 7 stays exactly as before)
sh = lambda: 0 if SEED == 7 else int(rng.integers(-60, 61))
mg = lambda: 1.0 if SEED == 7 else float(rng.uniform(.7, 1.3))
incidents = []


def mark(svc, a, b, phase, label, inc):
    M[svc].loc[a:b - 1, ["phase", "label", "incident_id"]] = [phase, label, inc]


def ramp(svc, col, a, b, lo, hi, mult=False):
    """smooth ramp of `col` from lo..hi over minutes [a,b); mult scales instead of adds."""
    r = np.linspace(lo, hi, b - a)
    v = M[svc].loc[a:b - 1, col].values
    M[svc].loc[a:b - 1, col] = v * r if mult else v + r


# S1: increasing errors before a failure (nova-compute)
s, k = sh(), mg(); a, f, e = 300 + s, 340 + s, 360 + s
ramp("nova-compute", "errors", a, f, 0, 12 * k); M["nova-compute"].loc[f:e - 1, "errors"] += rng.poisson(30 * k, e - f)
mark("nova-compute", a, f, "precursor", 1, "S1"); mark("nova-compute", f, e, "failure", 1, "S1")
incidents.append(dict(id="S1", scenario="increasing_errors_before_failure", root_cause="nova-compute", services=["nova-compute"],
                      precursor_start=a, failure_start=f, failure_end=e, action="restart nova-compute, check libvirt"))

# S2: CPU/memory rising before degradation (nova-compute)
s, k = sh(), mg(); a, f, e = 700 + s, 760 + s, 790 + s
ramp("nova-compute", "cpu", a, f, 0, 50 * k); ramp("nova-compute", "mem", a, f, 0, 30 * k)
ramp("nova-compute", "latency_ms", f, e, 1, 1 + 3 * k, mult=True); M["nova-compute"].loc[f:e - 1, "errors"] += rng.poisson(8 * k, e - f)
mark("nova-compute", a, f, "precursor", 1, "S2"); mark("nova-compute", f, e, "failure", 1, "S2")
incidents.append(dict(id="S2", scenario="cpu_mem_rise_before_degradation", root_cause="nova-compute", services=["nova-compute"],
                      precursor_start=a, failure_start=f, failure_end=e, action="scale out compute / evict noisy VMs, free memory"))

# S3: multiple services error, root cause in one (nova-scheduler -> api +3min, compute +5min)
s, k = sh(), mg(); f, e = 1100 + s, 1125 + s
for svc, lag, lam in [("nova-scheduler", 0, 25), ("nova-api", 3, 15), ("nova-compute", 5, 10)]:
    M[svc].loc[f + lag:e - 1, "errors"] += rng.poisson(lam * k, e - f - lag)
    mark(svc, f + lag, e, "failure", 1, "S3")
mark("nova-scheduler", f - 10, f, "precursor", 1, "S3")
ramp("nova-scheduler", "latency_ms", f - 10, f, 1, 1 + 4 * k, mult=True)
incidents.append(dict(id="S3", scenario="multi_service_errors_single_root_cause", root_cause="nova-scheduler",
                      services=["nova-scheduler", "nova-api", "nova-compute"], precursor_start=f - 10, failure_start=f, failure_end=e,
                      action="restart nova-scheduler; api/compute errors are downstream"))

# S4: response-time spike before outage (nova-api)
s, k = sh(), mg(); a, f, e = 1500 + s, 1512 + s, 1525 + s
ramp("nova-api", "latency_ms", a, f, 1, 1 + 6 * k, mult=True); M["nova-api"].loc[f:e - 1, "latency_ms"] *= 9 * k
M["nova-api"].loc[f:e - 1, "errors"] += rng.poisson(40 * k, e - f)
mark("nova-api", a, f, "precursor", 1, "S4"); mark("nova-api", f, e, "failure", 1, "S4")
incidents.append(dict(id="S4", scenario="latency_spike_before_outage", root_cause="nova-api", services=["nova-api"],
                      precursor_start=a, failure_start=f, failure_end=e, action="add api workers / shed load, check DB connection pool"))

# S5: normal spikes that must NOT alarm: hourly imagecache cleanup (cpu +20, 3min) + 6 random 2-min bursts that self-recover
for k in range(60, MINUTES, 60):
    if (M["nova-compute"].phase[k:k + 3] == "normal").all():
        M["nova-compute"].loc[k:k + 2, "cpu"] += 20; M["nova-compute"].loc[k:k + 2, "phase"] = "decoy"
free = [m for m in range(30, MINUTES - 30, 7)
        if all(M[s].phase[m - 5:m + 6].eq("normal").all() for s in SERVICES)]
for m in rng.choice(free, 6, replace=False):
    svc = SERVICES[int(rng.integers(3))]
    M[svc].loc[m:m + 1, "cpu"] += 35; M[svc].loc[m:m + 1, "latency_ms"] *= 3; M[svc].loc[m:m + 1, "phase"] = "decoy"
incidents.append(dict(id="S5", scenario="normal_spikes_not_anomalies", root_cause=None, services=SERVICES,
                      note="hourly imagecache cleanup + short self-recovering bursts, label 0"))

df = pd.concat([m.assign(service=s, ts=START + pd.to_timedelta(t, "min")) for s, m in M.items()], ignore_index=True)
df[["cpu", "mem"]] = df[["cpu", "mem"]].clip(upper=100)
df["errors"] = df["errors"].round().astype(int)
df.to_parquet(OUT / f"synth_metrics{SFX}.parquet")
for i in incidents:
    for k in ("precursor_start", "failure_start", "failure_end"):
        if k in i:
            i[k + "_ts"] = str(START + pd.Timedelta(minutes=i[k]))
json.dump(incidents, open(OUT / f"incidents{SFX}.json", "w"), indent=2)

# synthetic ERROR log lines, same schema as openstack_parsed.parquet, so the log pipeline can ingest them
MSG = {"nova-compute": ("nova.compute.manager", "[instance: {u}] Instance failed to spawn: libvirtError: internal error"),
       "nova-api": ("nova.api.openstack.wsgi", "Unexpected exception in API method: DBConnectionError timeout"),
       "nova-scheduler": ("nova.scheduler.host_manager", "No valid host was found. There are not enough hosts available")}
rows, n = [], 0
for r in df[df.errors > 0].itertuples():
    comp, msg = MSG[r.service]
    for _ in range(min(r.errors, 60)):                            # cap lines per minute
        n += 1
        u = f"{rng.integers(16**8):08x}-0000-4000-8000-{rng.integers(16**12):012x}"
        rows.append(("synthetic.log", n, r.ts + pd.Timedelta(seconds=float(rng.uniform(0, 59))), "ERROR", comp,
                     u if "{u}" in msg else None, msg.format(u="<ID>"), msg.format(u=u)))
pd.DataFrame(rows, columns=["file", "line_no", "ts", "level", "comp", "instance", "tpl", "msg"]) \
    .sort_values("ts").assign(line_no=lambda d: range(1, len(d) + 1)).to_parquet(OUT / f"synth_logs{SFX}.parquet")

# self-check: the facts the rest of the pipeline relies on
g = df.groupby("incident_id").label.sum()
assert all(g[i] > 0 for i in ["S1", "S2", "S3", "S4"]), g
assert (df[df.phase == "decoy"].label == 0).all() and (df.phase == "decoy").sum() > 0
s1 = df[(df.incident_id == "S1") & (df.service == "nova-compute")]
assert s1[s1.phase == "precursor"].errors.mean() < s1[s1.phase == "failure"].errors.mean()
print(df.groupby(["phase"]).size().to_dict(), "| error log lines:", len(rows))
print(f"label=1 minutes: {int(df.label.sum())} / {len(df)} rows; incidents -> {OUT / f'incidents{SFX}.json'}")
