"""Agent C model: HDFS sessions. Two unsupervised models, best on VAL is saved as the agent.
    python c_hdfs.py --model pca      # fast, CPU (event-count vectors, residual SPE)
    python c_hdfs.py --model lstm     # DeepLog-style, use Colab GPU
"""
import argparse

import joblib
import numpy as np
from sklearn.decomposition import PCA

from common import (AIT, OUT, Finding, best_threshold, ecdf_scorer, read_seq, report, split3, write_findings)

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["pca", "lstm"], default="pca")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hidden", type=int, default=64)
a = ap.parse_args()

if a.model == "lstm":
    from seq_lstm import run
    run("C_hdfs_lstm" + (f"_s{a.seed}" if a.seed else ""), "hdfs", ["hdfs_loghub"], "hdfs", epochs=a.epochs, seed=a.seed, hidden=a.hidden)
    raise SystemExit

d = AIT / "hdfs_loghub"
normal = {**read_seq(d / "hdfs_train"), **read_seq(d / "hdfs_test_normal")}
abnormal = read_seq(d / "hdfs_test_abnormal")
allseq = {**normal, **abnormal}
v = max(max(s) for s in allseq.values() if s) + 1
sp = split3(normal, abnormal, a.seed)
NAME = "C_hdfs_pca" + (f"_s{a.seed}" if a.seed else "")
lab = lambda i: int(i in abnormal)


def X(ids):
    m = np.zeros((len(ids), v), dtype=np.float32)
    for r, i in enumerate(ids):
        for e in allseq[i]:
            m[r, e] += 1
    return m


Xtr = X(sp["train"])
pca = PCA(n_components=0.95, random_state=0).fit(Xtr)          # keep 95% variance


def spe(M):                                                      # squared prediction error = distance to normal subspace
    return ((M - pca.inverse_transform(pca.transform(M))) ** 2).sum(1)


val, test = sp["val"], sp["test"]
rv, rt = spe(X(val)), spe(X(test))
thr = best_threshold([lab(i) for i in val], rv)
cal = ecdf_scorer([r for r, i in zip(rv, val) if not lab(i)])
report(NAME, [lab(i) for i in test], rt, thr, dict(dataset="hdfs", components=int(pca.n_components_)))
joblib.dump({"pca": pca, "thr": thr, "v": v}, OUT / "models" / f"{NAME}.joblib")

write_findings(NAME, [
    Finding("C_hdfs", "hdfs", "session", i, cal(r), r >= thr, thr, model="pca-spe", label=lab(i),
            evidence=[{"line": None, "text": None, "note": f"SPE={r:.2f} thr={thr:.2f} len={len(allseq[i])}"}])
    for i, r in zip(test, rt)])
