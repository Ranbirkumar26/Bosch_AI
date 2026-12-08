"""Prediction Agent on REAL container readings (lab/): does adding CPU + memory to the logs help predict failures?
    python lab/run_lab.py 8 && python agents/prediction_lab.py      -> outputs/risk/Lab.json
Failure = what really happened to the container: out-of-memory kill, crash, or average response over 500 ms for 3 s.
Target = failure within the next HORIZON seconds, using only readings up to now. Same runs, same split, two models:
logs only vs logs + CPU/memory. Faults were started on purpose; the readings and the consequences are real.
"""
import json
import random
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prediction as P  # noqa: E402
import recommend as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "lab"
HORIZON, SLO_MS = 20, 500
M_LINE = re.compile(r"^M t=([\d.]+) mem=([\d.]+) cpu=([\d.]+)")
L_LINE = re.compile(r"^L t=([\d.]+) (\w+) \S+ (.*)")
LOG_FEATURES = [("lat_now", "average response {v:,.0f} ms"), ("lat_slope", "response time rose {v:,.0f} ms in 8 s"),
                ("warns", "{v:,.0f} warning(s) in 10 s"), ("errors", "{v:,.0f} error line(s) in 10 s")]
METRIC_FEATURES = [("mem", "memory at {v:,.0f}% of its limit"), ("mem_slope", "memory grew {v:,.1f} points in 8 s"),
                   ("mem_steady", "memory climbed in {v:.0%} of the last 8 seconds"),
                   ("cpu", "CPU at {v:,.0f}% of its limit"), ("cpu_slope", "CPU rose {v:,.0f} points in 8 s")]
LOG_SCALE = {"lat_now", "lat_slope"}


def table_of(lines, legacy=False):
    """service output lines -> (per-second table, application log lines). Used for recorded files and for the live stream."""
    metrics, logs = [], []
    for n, line in enumerate(lines, 1):
        if m := M_LINE.match(line):
            metrics.append((int(float(m[1])), float(m[2]), float(m[3])))
        elif m := L_LINE.match(line):
            logs.append((n, float(m[1]), m[2], m[3]))
    secs = sorted({s for s, _, _ in metrics})
    t = pd.DataFrame(metrics, columns=["s", "mem", "cpu"]).groupby("s").last().reindex(range(secs[0], secs[-1] + 1)).ffill()
    lat, warns, errs = {}, {}, {}
    for _, ts, level, msg in logs:
        s = int(ts)
        if m := re.search(r"avg (\d+) ms", msg):
            # older recordings printed "0 requests avg 1000 ms" for a second with no traffic: not a response time
            if not (legacy and msg.startswith("handled 0 requests") and lat.get(max(lat, default=0), 0) < 200):
                lat[s] = float(m[1])
        elif level == "WARN":
            warns[s] = warns.get(s, 0) + 1
        elif level == "ERROR":
            errs[s] = errs.get(s, 0) + 1
    idx = t.index
    t["lat"] = pd.Series(lat, dtype=float).reindex(idx).ffill().fillna(25)
    t["warn_n"], t["err_n"] = pd.Series(warns, dtype=float).reindex(idx).fillna(0), pd.Series(errs, dtype=float).reindex(idx).fillna(0)
    return t, logs


def read_run(run, folder=LAB):
    """-> (per-second table, application log lines, failure second or None, failure description)."""
    t, logs = table_of((folder / run["file"]).read_text(encoding="utf-8").splitlines(), legacy="service" not in run)
    idx = t.index
    fail, what = None, None
    slow = (t.lat > SLO_MS).rolling(3).sum() >= 3
    if slow.any():
        fail, what = int(slow.idxmax()), f"response time above {SLO_MS} ms for 3 s"
    if run["oom_killed"] or run["exit_code"] == 137:
        fail, what = min(fail or 10 ** 9, int(idx[-1]) + 1), "killed for running out of memory"
    elif run["exit_code"] not in (0, 137) and fail is None:
        fail, what = int(idx[-1]) + 1, "process crashed"
    return t, logs, fail, what


def features(t):
    lat = t.lat.rolling(3, min_periods=1).mean()
    f = pd.DataFrame(index=t.index)
    f["lat_now"] = lat
    f["lat_slope"] = (lat - lat.shift(8)).fillna(0).clip(lower=0)
    f["warns"], f["errors"] = t.warn_n.rolling(10, min_periods=1).sum(), t.err_n.rolling(10, min_periods=1).sum()
    for c in ("mem", "cpu"):
        v = t[c].rolling(3, min_periods=1).mean()
        f[c], f[c + "_slope"] = v, (v - v.shift(8)).fillna(0)
    # a leak climbs second after second; a harmless spike jumps once and stays flat
    f["mem_steady"] = (t.mem.diff() > 0.3).astype(float).rolling(8, min_periods=1).mean()
    f["mem_climbing"] = f.mem * f.mem_steady
    return f


def matrix(f, names):
    return np.column_stack([np.log1p(f[n].values) if n in LOG_SCALE else f[n].values for n, _ in names]).astype(float)


def evaluate(parts, names):
    cat = lambda rs: (np.vstack([matrix(r["f"][r["ok"]], names) for r in rs]), np.concatenate([r["y"][r["ok"]] for r in rs]))
    (Xtr, ytr), (Xv, yv), (Xt, yt) = cat(parts["train"]), cat(parts["val"]), cat(parts["test"])
    sc, lr = P.fit(Xtr, ytr)
    pv, pt = lr.predict_proba(sc.transform(Xv))[:, 1], lr.predict_proba(sc.transform(Xt))[:, 1]
    thr = P.best_f1_threshold(yv, pv)
    res = P.scores(yt, pt, thr)
    by_kind, false_runs, quiet_runs, alarms, early = {}, 0, 0, [], 0
    spikes = [0, 0]                                   # harmless bursts: [runs, runs with a false alarm]
    for r in parts["test"]:
        p = lr.predict_proba(sc.transform(matrix(r["f"], names)))[:, 1]
        on = pd.Series((p >= thr) & r["ok"]).rolling(3).sum().ge(3).to_numpy()          # three seconds in a row
        secs = r["f"].index.values
        if r["fail"] is None:
            quiet_runs += 1
            false_runs += bool(on.any())
            if r["kind"] == "spike":
                spikes[0] += 1
                spikes[1] += bool(on.any())
            valid = on
        else:
            # a "warning" raised before the fault even began cannot be about it: it is a false alarm, never a success
            start = random.Random(r["seed"]).uniform(25, 55)            # same first draw as lab/service.py
            early += bool((on & (secs < start)).any())
            valid = on & (secs >= start) & (secs < r["fail"])
            k = by_kind.setdefault(r["kind"], dict(failures=0, warned=0, lead=[]))
            k["failures"] += 1
            if valid.any():
                k["warned"] += 1
                k["lead"].append(int(r["fail"] - secs[np.argmax(valid)]))
        if valid.any():
            i = int(np.argmax(valid))
            alarms.append((r, i, float(p[i]), thr, sc, lr))
    raw = dict(tp=round(res["precision"] * res["alarms"]), alarms=res["alarms"], positives=res["positives"], pr_auc=res["pr_auc"],
               by_kind=by_kind, false_runs=false_runs, quiet_runs=quiet_runs, early=early, spikes=spikes, model=(sc, lr, thr))
    return raw, alarms


def summarise(result):
    return pool([result[0]])


def pool(folds):
    """add up the counts from one or more test sets."""
    tp, al_n, pos = (sum(f[k] for f in folds) for k in ("tp", "alarms", "positives"))
    kinds, leads = {}, []
    for f in folds:
        for k, v in f["by_kind"].items():
            d = kinds.setdefault(k, dict(failures=0, warned=0, lead=[]))
            d["failures"] += v["failures"]; d["warned"] += v["warned"]; d["lead"] += v["lead"]
    for d in kinds.values():
        leads += d["lead"]
        d["median_lead_s"] = float(np.median(d.pop("lead"))) if d["warned"] else None
    prec, rec = tp / max(al_n, 1), tp / max(pos, 1)
    return dict(precision=round(prec, 4), recall=round(rec, 4), pr_auc=round(float(np.mean([f["pr_auc"] for f in folds])), 4),
                failures=sum(d["failures"] for d in kinds.values()), warned_before=sum(d["warned"] for d in kinds.values()),
                median_lead_s=float(np.median(leads)) if leads else None, by_fault=kinds,
                healthy_runs_with_false_alarm=f"{sum(f['false_runs'] for f in folds)} of {sum(f['quiet_runs'] for f in folds)}",
                spike_runs_with_false_alarm=f"{sum(f['spikes'][1] for f in folds)} of {sum(f['spikes'][0] for f in folds)}",
                alarmed_before_fault_began=sum(f["early"] for f in folds))


def memory_eta(t, i):
    """seconds until 100% memory at the recent growth rate (only if clearly growing)."""
    return P.eta(t.mem.iloc[max(i - 10, 0):i + 1].values, 100, 0.8)


def latency_eta(t, i):
    """seconds until the response time passes the failure level."""
    return P.eta(t.lat.iloc[max(i - 7, 0):i + 1].values, SLO_MS, 5)


def time_to_failure(t, i):
    """memory only. A response-time guess was tried and measured: its typical error (about 10 s) is larger than the
    warning itself (about 7 s), so it is not shown. latency_eta stays only to report that measurement."""
    return P.eta_text("memory full", memory_eta(t, i))


def eta_errors(alarms):
    """how far off the time-to-failure guess was, at the moment of each correct alarm."""
    out = {"memory_leak": [], "slow_dependency": []}
    for r, i, *_ in alarms:
        fn = {"memory_leak": memory_eta, "slow_dependency": latency_eta}.get(r["kind"])
        if fn and r["fail"] and (g := fn(r["t"], i)):
            out[r["kind"]].append(abs(g[0] - (r["fail"] - int(r["f"].index[i]))))
    return {k: dict(alarms=len(v), median_error_s=round(float(np.median(v)), 1) if v else None) for k, v in out.items()}


def replay(test, model, names):
    """second-by-second record of ONE test run per kind (the lowest seed, not hand-picked), for the dashboard replay."""
    sc, lr, thr = model
    out = []
    for r in sorted({r["kind"]: r for r in sorted(test, key=lambda r: -r["seed"])}.values(), key=lambda r: r["kind"]):
        p = lr.predict_proba(sc.transform(matrix(r["f"], names)))[:, 1]
        secs = r["f"].index.values
        on = pd.Series((p >= thr) & r["ok"]).rolling(3).sum().ge(3).to_numpy()
        fault = None if r["kind"] in ("healthy", "spike") else round(random.Random(r["seed"]).uniform(25, 55), 1)
        good = on & (secs >= (fault if fault is not None else 10 ** 9))
        first = lambda mask: int(secs[np.argmax(mask)]) if mask.any() else None
        alarm, false_alarm = first(good), first(on & ~good)
        shown = alarm if alarm is not None else false_alarm
        why, actions = [], []
        if shown is not None:
            i = int(np.argmax(secs == shown))
            x = matrix(r["f"].iloc[[i]], names)[0]
            push = P.contributions(sc, lr, x)
            why = [w["text"] for w in P.why_text(names, push, np.array([r["f"][n].iloc[i] for n, _ in names], dtype=float))]
            top = names[int(np.argmax(push))][0]
            ev = [dict(file=r["file"], lineStart=n, lineEnd=n, service="orders-api", severity=lv, text=msg)
                  for n, ts, lv, msg in r["logs"] if ts <= shown][-3:]
            driver = "memory growth" if top.startswith("mem") else "cpu or memory" if top.startswith("cpu") else "response time" if top.startswith("lat") else "error count"
            actions = R.recommend(ev, driver=driver, probability=float(p[i]), level=P.tier(float(p[i]), thr, thr / 3))
        lines = [dict(s=int(ts), line=n, level=lv, text=msg) for n, ts, lv, msg in r["logs"]]
        out.append(dict(kind=r["kind"], seed=r["seed"], file=r["file"], threshold=round(float(thr), 3), fault_started=fault,
                        failed_at=r["fail"], what_happened=r["what"], alarm_at=alarm, false_alarm_at=false_alarm,
                        first_bad_log=next((l["s"] for l in lines if l["level"] in ("WARN", "ERROR")), None),
                        why=why, actions=actions, lines=lines,
                        points=[dict(s=int(s), mem=round(float(r["t"].mem.loc[s]), 1), cpu=round(float(r["t"].cpu.loc[s]), 1),
                                     risk=round(100 * float(p[i]), 1), eta=time_to_failure(r["t"], i)) for i, s in enumerate(secs)]))
    return out


def load_runs(folder):
    path = folder / "runs.json"
    data = []
    for run in json.load(open(path)) if path.exists() else []:
        t, logs, fail, what = read_run(run, folder)
        f = features(t)
        secs = f.index.values
        y = ((fail is not None) & (secs >= (fail or 0) - HORIZON) & (secs < (fail or 0))).astype(int)
        ok = (secs < (fail if fail is not None else 10 ** 9)) & (secs >= 8)               # only before any failure
        data.append(dict(run, t=t, f=f, logs=logs, fail=fail, what=what, y=y, ok=ok))
    return data


# memory: the plain level made every harmless job that grabs memory look dangerous; the second choice counts the level
# only as far as it has been climbing. Which to use is decided on the validation runs, never on the test runs.
CHOICES = {"memory level": METRIC_FEATURES,
           "memory level while climbing": [("mem_climbing", "memory is climbing steadily") if n == "mem" else (n, t)
                                           for n, t in METRIC_FEATURES]}


def main():
    train, val = load_runs(LAB), load_runs(ROOT / "data" / "lab_quiet")
    test = load_runs(ROOT / "data" / "lab_test")
    if not (train and val and test):
        raise SystemExit("record data/lab (train), data/lab_quiet (validation) and data/lab_test (test) with lab/run_lab.py first")
    on_val = {}
    for label, metric in CHOICES.items():
        m = summarise(evaluate(dict(train=train, val=val, test=val), LOG_FEATURES + metric))
        false_runs = int(m["healthy_runs_with_false_alarm"].split()[0])
        on_val[label] = dict(warned=m["warned_before"], failures=m["failures"], false_alarm_runs=false_runs)
    chosen = max(on_val, key=lambda k: (on_val[k]["warned"] - on_val[k]["false_alarm_runs"], -on_val[k]["false_alarm_runs"]))
    names = LOG_FEATURES + CHOICES[chosen]
    parts = dict(train=train, val=val, test=test)
    logs_only = summarise(evaluate(parts, LOG_FEATURES))
    raw = evaluate(parts, names)
    both, alarms = summarise(raw), raw[1]
    replays = replay(test, raw[0]["model"], names)
    joblib.dump(dict(model=raw[0]["model"], names=names), ROOT / "outputs" / "models" / "lab.joblib")        # for the live agent
    extra = []
    for label, metric in CHOICES.items():
        if label != chosen:
            other = LOG_FEATURES + metric
            extra.append(dict(name=f"Not chosen: {label}, same test runs", runs=len(test), logs_only=logs_only,
                              logs_plus_metrics=summarise(evaluate(parts, other))))
    if second := load_runs(ROOT / "data" / "lab_test_catalog"):
        other = dict(parts, test=second)
        extra.append(dict(name="A second service shape, never trained on", runs=len(second),
                          logs_only=summarise(evaluate(other, LOG_FEATURES)), logs_plus_metrics=summarise(evaluate(other, names))))
    split = (f"trained on {len(train)} runs, features and alarm level chosen on {len(val)} more, "
             f"then tested on {len(test)} fresh runs")
    runs = train + val + test
    data = runs

    eta_err = []
    for r, i, *_ in alarms:
        if r["kind"] == "memory_leak" and r["fail"] and (g := memory_eta(r["t"], i)):
            eta_err.append(abs(g[0] - (r["fail"] - int(r["f"].index[i]))))
    forecasts, shown = [], {}
    for r, i, p, thr, sc, lr in sorted(alarms, key=lambda a: (a[0]["fail"] is None, a[0]["kind"], a[0]["seed"])):
        group = r["kind"] if r["fail"] is not None else "false"
        if shown.get(group, 0) >= (2 if group != "false" else 2):      # a mix: two per fault, plus two false alarms
            continue
        shown[group] = shown.get(group, 0) + 1
        x = matrix(r["f"].iloc[[i]], names)[0]
        push = P.contributions(sc, lr, x)
        sec = int(r["f"].index[i])
        why = P.why_text(names, push, np.array([r["f"][n].iloc[i] for n, _ in names], dtype=float))
        top = [names[k][0] for k in np.argsort(-push)[:2]]
        level = P.tier(p, thr, thr / 3)
        ev = [dict(file=r["file"], lineStart=n, lineEnd=n, service="orders-api", severity=lv, text=msg)
              for n, ts, lv, msg in r["logs"] if ts <= sec][-3:]
        driver = "memory growth" if top[0].startswith("mem") else "cpu or memory" if top[0].startswith("cpu") else "response time" if top[0].startswith("lat") else "error count"
        ahead = r["fail"] - sec if r["fail"] is not None else None
        forecasts.append(dict(
            server=f"orders-api (run {r['kind'].replace('_', ' ')} #{r['seed']})", at=f"second {sec} of the run", probability=round(p, 3),
            tier=level, why=why, evidence=ev, horizon=f"next {HORIZON} seconds",
            time_to_threshold=time_to_failure(r["t"], i),
            happened=ahead is not None, happened_after_seconds=ahead, what_happened=r["what"],
            series=[round(float(v), 1) for v in r["t"].mem.iloc[::2]], cpu_series=[round(float(v), 1) for v in r["t"].cpu.iloc[::2]],
            actions=R.recommend(ev, driver=driver, probability=p, level=level)))
    metrics = dict(unit="container x second", target=f"failure within the next {HORIZON} seconds", data="REAL container readings, faults injected on purpose",
                   split=split, runs=len(runs), base_rate=None, eta_errors=eta_errors(alarms), chosen_memory_feature=chosen, validation=on_val, test_runs=len(test),
                   logs_only=logs_only, logs_plus_metrics=both, model=both, extra_tests=extra,
                   memory_eta_median_error_s=float(np.median(eta_err)) if eta_err else None,
                   lead_time=dict(failures=both["failures"], warned_before=both["warned_before"], median_seconds=both["median_lead_s"]))
    json.dump(dict(dataset="Lab", validated=True, metrics=metrics, forecasts=forecasts, threshold=None, replay=replays,
                   note="REAL CPU and memory readings from containers on this laptop; the faults were triggered on purpose. Small experiment: one toy service."),
              open(P.OUT / "Lab.json", "w", encoding="utf-8"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"runs {len(runs)}; failures by kind: " + str(pd.Series([r['kind'] for r in data if r['fail'] is not None]).value_counts().to_dict()))
    for name, m in (("logs only", logs_only), ("logs + CPU/memory", both)):
        print(f"\n{name}: precision {m['precision']} recall {m['recall']} PR-AUC {m['pr_auc']} | warned before {m['warned_before']}/{m['failures']} "
              f"(median {m['median_lead_s']} s) | false alarms in healthy runs {m['healthy_runs_with_false_alarm']}")
        print("  by fault:", m["by_fault"])
    for x in extra:
        m = x["logs_plus_metrics"]
        print(f"\n{x['name']} ({x['runs']} runs): warned {m['warned_before']}/{m['failures']}, precision {m['precision']}, "
              f"false alarms in healthy runs {m['healthy_runs_with_false_alarm']} | logs only: {x['logs_only']['warned_before']}/{x['logs_only']['failures']}")
    print("\nmemory time-to-full median error (s):", metrics["memory_eta_median_error_s"])


if __name__ == "__main__":
    main()
