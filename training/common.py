"""Shared contract + loaders + metrics. Every agent emits `Finding` records as JSONL.

Contract rules (do not change without telling the Evaluator owner):
  * score is 0..1, higher = more anomalous, comparable ACROSS agents (empirical CDF of normal val scores).
  * is_anomaly uses a threshold chosen on the VAL split only; metrics are reported on TEST only.
  * Every finding keeps file + line range (when known) so the Evaluator can fetch the original lines.
  * unit_id is only meaningful inside one dataset. Never match ids across datasets.
"""
import dataclasses as dc
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AIT = ROOT / "anomaly-detection-log-datasets"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
(OUT / "models").mkdir(exist_ok=True)


@dc.dataclass
class Finding:
    agent: str                      # e.g. "A_openstack_seq"
    dataset: str                    # openstack | hdfs | bgl
    level: str                      # session | window | line
    unit_id: str                    # instance id / blk id / window start / line number
    score: float                    # 0..1 calibrated
    is_anomaly: bool
    threshold: float                # raw-score threshold used for is_anomaly
    file: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    ts_start: Optional[str] = None
    ts_end: Optional[str] = None
    evidence: list = dc.field(default_factory=list)   # [{"line":int|None,"text":str|None,"note":str}]
    model: str = ""
    label: Optional[int] = None     # ground truth when known (benchmark only)


def write_findings(name, findings):
    p = OUT / f"{name}_findings.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for x in findings:
            f.write(json.dumps(dc.asdict(x), default=lambda o: o.item()) + "\n")
    print(f"wrote {len(findings)} findings -> {p}")
    return p


def read_findings(path):
    return [Finding(**json.loads(l)) for l in open(path, encoding="utf-8")]


def read_seq(path):
    """AIT sequence file: '<id>,<event ids space separated>' -> {id: [int,...]}"""
    d = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            k, _, v = line.partition(",")
            d[k] = [int(x) for x in v.split()]
    return d


def bucket(key, seed=0):
    """Deterministic 0..99 bucket for an id (stable split, no leakage across runs)."""
    return int(hashlib.md5(f"{seed}{key}".encode()).hexdigest(), 16) % 100


def split3(ids_normal, ids_abnormal, seed=0):
    """normal 60/20/20 train/val/test, abnormal 50/50 val/test (never train: unsupervised)."""
    sp = {"train": [], "val": [], "test": []}
    for i in ids_normal:
        b = bucket(i, seed)
        sp["train" if b < 60 else "val" if b < 80 else "test"].append(i)
    for i in ids_abnormal:
        sp["val" if bucket(i, seed) < 50 else "test"].append(i)
    return sp


def ecdf_scorer(ref_normal_raw):
    """raw anomaly score -> 0..1 = fraction of normal-val raw scores below it."""
    ref = np.sort(np.asarray(ref_normal_raw, dtype=float))
    return lambda r: float(np.searchsorted(ref, r, side="right") / max(len(ref), 1))


def best_threshold(y, raw):
    """Threshold maximising F1 on VAL."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, raw)
    f = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f[:-1])]) if len(t) else 0.5


def report(name, y, raw, thr, extra=None):
    """Metrics on TEST. Saved to outputs/<name>_metrics.json for the benchmark owner."""
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support
    y = np.asarray(y)
    pred = (np.asarray(raw) >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    m = dict(name=name, n=int(len(y)), n_pos=int(y.sum()), precision=float(p), recall=float(r), f1=float(f),
             pr_auc=float(average_precision_score(y, raw)) if y.sum() else None, **(extra or {}))
    json.dump(m, open(OUT / f"{name}_metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))
    return m


def fake_findings():
    """Hand-made findings so the Evaluator owner can start before any model is trained."""
    mk = lambda a, ds, lv, u, s: Finding(a, ds, lv, u, s, s > .5, .5, file="x.log", line_start=10, line_end=20,
                                         evidence=[{"line": 12, "text": "ERROR boom", "note": "fake"}], model="fake")
    return [mk("A_openstack_seq", "openstack", "session", "inst-102", .94),
            mk("A_openstack_seq", "openstack", "session", "inst-105", .32),
            mk("B_openstack_ts", "openstack", "window", "2017-05-16T00:03", .91),
            mk("C_hdfs", "hdfs", "session", "blk_1", .88),
            mk("D_bgl_line", "bgl", "line", "1422", .96)]
