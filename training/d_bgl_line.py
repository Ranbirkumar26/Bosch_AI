"""Agent D model: BGL line-level classifier (supervised on BGL's line labels; NOT trusted on other datasets).
Features: hashed n-grams of the line + its 2 previous lines (context). Time-ordered split 70/10/20 (no shuffle).
Get the data (Colab):  !wget https://zenodo.org/record/3227177/files/BGL.tar.gz && tar -xf BGL.tar.gz
    python d_bgl_line.py --log /content/BGL.log [--max-lines 1000000]
`score_lines(texts)` below is what the Evaluator calls to localise lines inside a delegated session
(texts must be consecutive lines of one session/file; label token already stripped).
"""
import argparse
import re

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from common import (OUT, Finding, best_threshold, ecdf_scorer, report, write_findings)

MASKS = [(re.compile(r"\bR\d+-M\d-N\w+(-\w+:\w+-\w+)?\b|\b[A-Z]\d+-[A-Z0-9:-]+\b"), "<NODE>"),
         (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"), (re.compile(r"\d+"), "<N>")]
HV = HashingVectorizer(n_features=2 ** 18, ngram_range=(1, 2), alternate_sign=False, norm="l2")


def norm(t):
    for rx, r in MASKS:
        t = rx.sub(r, t)
    return t.lower()


def featurize(texts, context=2):
    """context = how many previous lines are mixed in (0, 1 or 2)."""
    H = HV.transform([norm(t) for t in texts]).tocsr()
    if context == 0 or H.shape[0] < 3:
        return H
    z = sp.csr_matrix((1, H.shape[1]))
    s1 = sp.vstack([z, H[:-1]])                       # previous line
    if context == 1:
        return (H + 0.5 * s1).tocsr()
    s2 = sp.vstack([z, z, H[:-2]])                                                  # line before that
    return (H + 0.5 * s1 + 0.25 * s2).tocsr()


def score_lines(texts, model_path=OUT / "models" / "D_bgl_line.joblib"):
    m = joblib.load(model_path)
    return m["clf"].predict_proba(featurize(texts, m.get("context", 2)))[:, 1]


def word_contributions(text, top=4, model_path=OUT / "models" / "D_bgl_line.joblib"):
    """Why did this line score as an alert? Linear model, so each word's share = weight x feature value (exact).
    Uses the line's own words (the 0.5/0.25 previous-line context is not included)."""
    from sklearn.utils import murmurhash3_32
    m = joblib.load(model_path)
    t = norm(text)
    row, coef = HV.transform([t]), m["clf"].coef_[0]
    out = {}
    for gram in HV.build_analyzer()(t):
        j = abs(murmurhash3_32(gram, seed=0)) % HV.n_features
        out[gram] = float(coef[j] * row[0, j])
    return [(g, round(w, 2)) for g, w in sorted(out.items(), key=lambda x: -x[1])[:top] if w > 0]


def read_bgl(path, max_lines):
    y, txt, ln = [], [], []
    for k, line in enumerate(open(path, encoding="utf-8", errors="replace")):
        if k >= max_lines:
            break
        p = line.rstrip("\n").split(None, 9)
        if len(p) < 10:                                # 34,470 lines with an empty message; none is an alert
            continue
        y.append(0 if p[0] == "-" else 1)
        txt.append(f"{p[7]} {p[8]} {p[9]}")           # component level message (node/time dropped on purpose)
        ln.append(k + 1)                               # real 1-based line number in the file (skipped lines shift the index)
    return np.array(y), txt, np.array(ln)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--max-lines", type=int, default=10 ** 9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", type=int, default=2, choices=[0, 1, 2])
    a = ap.parse_args()
    name = "D_bgl_line" + (f"_ctx{a.context}" if a.context != 2 else "") + (f"_s{a.seed}" if a.seed else "")
    y, txt, ln = read_bgl(a.log, a.max_lines)
    n = len(y); i1, i2 = int(n * .7), int(n * .8)
    print(f"{n} lines, {y.sum()} alerts ({y.mean():.3%}); split {i1}/{i2 - i1}/{n - i2}")
    X = featurize(txt, a.context)
    clf = SGDClassifier(loss="log_loss", class_weight="balanced", alpha=1e-6, random_state=a.seed, max_iter=15)
    clf.fit(X[:i1], y[:i1])
    pv, pt = clf.predict_proba(X[i1:i2])[:, 1], clf.predict_proba(X[i2:])[:, 1]
    thr = best_threshold(y[i1:i2], pv)
    report(name, y[i2:], pt, thr, dict(dataset="bgl", level="line", lines=n, context=a.context, seed=a.seed))
    joblib.dump({"clf": clf, "thr": thr, "context": a.context}, OUT / "models" / f"{name}.joblib")
    cal = ecdf_scorer(pv[y[i1:i2] == 0])
    top = np.argsort(-pt)[:5000]
    write_findings(name, [
        Finding("D_bgl_line", "bgl", "line", str(int(ln[i2 + k])), cal(pt[k]), pt[k] >= thr, thr, file=a.log.split("/")[-1],
                line_start=int(ln[i2 + k]), line_end=int(ln[i2 + k]),
                evidence=[{"line": int(ln[i2 + k]), "text": txt[i2 + k][:200], "note": "bgl-line-clf"}],
                model="sgd-hashing+ctx", label=int(y[i2 + k])) for k in top])
