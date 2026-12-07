"""Agent B model: OpenStack raw logs -> 1-minute windows -> IsolationForest (+ z-score baseline).
Also writes outputs/openstack_parsed.parquet (file, line_no, ts, level, comp, instance, tpl, msg): the SHARED
parsed table the Evaluator uses to fetch original lines for any session/window.

Get the data (Colab):  !wget https://zenodo.org/record/3227177/files/OpenStack.tar.gz && tar -xf OpenStack.tar.gz
    python b_openstack_timeseries.py --raw-dir /content/OpenStack
Labels: a window is abnormal if any line carries an instance id found in anomaly_labels.txt (if present);
otherwise the whole `*abnormal*` file is labelled abnormal (coarse, printed as WARNING).
"""
import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from common import (OUT, Finding, best_threshold, ecdf_scorer, report, split3, write_findings)

LINE = re.compile(r"^(\S+) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) (\d+) (\w+) (\S+) (.*)$")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
INST = re.compile(r"\[instance: ([0-9a-f-]{36})\]")
RT = re.compile(r" time: ([0-9.]+)")
MASK = [(UUID, "<ID>"), (re.compile(r"\b\d+\.\d+\.\d+\.\d+\b"), "<IP>"), (re.compile(r"\b0x[0-9a-f]+\b"), "<HEX>"),
        (re.compile(r"\d+(\.\d+)?"), "<N>")]
LEVELS = ["INFO", "WARNING", "ERROR", "CRITICAL", "DEBUG", "TRACE"]


def tpl(msg):
    msg = re.sub(r"^\[req-[^\]]*\] ", "", msg)
    for rx, r in MASK:
        msg = rx.sub(r, msg)
    return msg[:200]


def parse(raw_dir):
    rows = []
    for f in sorted(Path(raw_dir).glob("*.log")):
        for n, line in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
            m = LINE.match(line.rstrip("\n"))
            if not m:
                continue                      # multi-line tracebacks etc: dropped (line_no stays original)
            _, ts, _, lvl, comp, msg = m.groups()
            i = INST.search(msg)
            rows.append((f.name, n, ts, lvl, comp, i.group(1) if i else None, tpl(msg), msg))
    df = pd.DataFrame(rows, columns=["file", "line_no", "ts", "level", "comp", "instance", "tpl", "msg"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def featurize(df, top_tpl):
    g = df.assign(win=df.ts.dt.floor("1min"), rt=df.msg.str.extract(RT)[0].astype(float),
                  h5=df.msg.str.contains(r"status: 5\d\d"), h4=df.msg.str.contains(r"status: 4\d\d")).groupby(["file", "win"])
    F = pd.DataFrame({"n": g.size(), "err": g["level"].apply(lambda s: s.isin(["ERROR", "CRITICAL", "TRACE"]).sum()),
                      "warn": g["level"].apply(lambda s: (s == "WARNING").sum()), "h5": g["h5"].sum(), "h4": g["h4"].sum(),
                      "rt_mean": g["rt"].mean().fillna(0), "rt_max": g["rt"].max().fillna(0), "n_tpl": g["tpl"].nunique()})
    F["err_rate"] = F.err / F.n
    C = df.assign(win=df.ts.dt.floor("1min"), tpl=df.tpl.where(df.tpl.isin(top_tpl), "other")) \
        .groupby(["file", "win", "tpl"]).size().unstack(fill_value=0).reindex(columns=top_tpl, fill_value=0)
    C.columns = [f"t{i}" for i in range(len(top_tpl))]
    return F.join(C).astype(float)


ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", required=True)
ap.add_argument("--top-k", type=int, default=40)
a = ap.parse_args()

df = parse(a.raw_dir)
df.to_parquet(OUT / "openstack_parsed.parquet")
print(f"parsed {len(df)} lines from {df.file.nunique()} files, {df.ts.min()} .. {df.ts.max()}")
print(df.level.value_counts().to_dict())

lab_file = next(Path(a.raw_dir).glob("anomaly_labels*"), None)
if lab_file:
    bad = set(UUID.findall(open(lab_file).read()))
    # label the instance's whole lifetime: every line of that file between its first and last line is abnormal
    # (the failure also shows up in lines that carry no instance id, e.g. nova-api requests)
    df["bad"] = False
    for iid in bad:
        m = df.instance == iid
        for f, ts in df[m].groupby("file").ts:
            df.loc[(df.file == f) & df.ts.between(ts.min(), ts.max()), "bad"] = True
    print(f"{len(bad)} abnormal instance ids from {lab_file.name}; {int(df.bad.sum())} abnormal lines")
else:
    print("WARNING: no anomaly_labels file; labelling by file name (coarse)")
    df["bad"] = df.file.str.contains("abnormal")

top = df.tpl.value_counts().index[:a.top_k].tolist()
F = featurize(df, top)
F["label"] = df.assign(win=df.ts.dt.floor("1min")).groupby(["file", "win"]).bad.max().astype(int)
F["lines"] = df.assign(win=df.ts.dt.floor("1min")).groupby(["file", "win"]).line_no.agg(lambda s: (s.min(), s.max()))
F.index = [f"{f}|{w.isoformat()}" for f, w in F.index]
feat = [c for c in F.columns if c not in ("label", "lines")]
ids = F.index.tolist()
sp = split3([i for i in ids if F.label[i] == 0], [i for i in ids if F.label[i] == 1])
print({k: (len(v), int(F.label[v].sum())) for k, v in sp.items()}, "(n, n_abnormal)")

L = lambda idx: np.log1p(F.loc[idx, feat].values)
iso = IsolationForest(n_estimators=200, random_state=0).fit(L(sp["train"]))
mu, sd = L(sp["train"]).mean(0), L(sp["train"]).std(0) + 1e-6
rawf = lambda idx: -iso.score_samples(L(idx))
zf = lambda idx: np.abs((L(idx) - mu) / sd).max(1)           # baseline: worst single-feature z-score

for name, fn in [("B_ts_zscore", zf), ("B_ts_iforest", rawf)]:
    rv, rt = fn(sp["val"]), fn(sp["test"])
    thr = best_threshold(F.label[sp["val"]], rv)
    report(name, F.label[sp["test"]], rt, thr, dict(dataset="openstack", windows="1min"))
joblib.dump({"iso": iso, "mu": mu, "sd": sd, "feat": feat, "top_tpl": top, "thr": thr}, OUT / "models" / "B_ts_iforest.joblib")

# Only a handful of abnormal windows exist, so F1 on a split is noise. Also rank ALL windows (train windows are normal-only
# fits, so this is slightly optimistic for normals, fair for the abnormal ones, which were never trained on).
for name, fn in [("zscore", zf), ("iforest", rawf)]:
    s = pd.Series(fn(ids), index=ids).rank(ascending=False)
    pos = s[F.label == 1].sort_values()
    print(f"[all-windows ranking] {name}: {len(ids)} windows, abnormal ranks {pos.astype(int).tolist()}")

cal = ecdf_scorer([r for r, i in zip(rv, sp["val"]) if F.label[i] == 0])
sample = df.assign(win=df.ts.dt.floor("1min"))
out = []
for i, r in zip(sp["test"], rt):
    f, w = i.split("|")
    z = (L([i])[0] - mu) / sd
    why = [{"line": None, "text": None, "note": f"{feat[k]} z={z[k]:.1f}"} for k in np.argsort(-np.abs(z))[:3]]
    bad = sample[(sample.file == f) & (sample.win == pd.Timestamp(w)) & sample.level.isin(["ERROR", "CRITICAL", "WARNING"])].head(3)
    why += [{"line": int(x.line_no), "text": x.msg[:200], "note": x.level} for x in bad.itertuples()]
    out.append(Finding("B_openstack_ts", "openstack", "window", w, cal(r), r >= thr, thr, file=f,
                       line_start=int(F.lines[i][0]), line_end=int(F.lines[i][1]), ts_start=w,
                       ts_end=str(pd.Timestamp(w) + pd.Timedelta("1min")), evidence=why, model="iforest",
                       label=int(F.label[i])))
write_findings("B_openstack_ts", out)
