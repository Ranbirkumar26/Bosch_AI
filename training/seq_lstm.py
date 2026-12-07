"""DeepLog-style next-event LSTM over session event sequences (unsupervised: trains on NORMAL only).
Session raw score = max surprise (-log p of the actual next event). Per-event surprise is kept for localisation.
"""
import random

import numpy as np
import torch
import torch.nn as nn

from common import (AIT, OUT, Finding, best_threshold, ecdf_scorer, read_seq, report, split3, write_findings)

MAXLEN = 512
dev = "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    def __init__(s, v, e=32, h=64):
        super().__init__()
        s.v = v
        s.emb = nn.Embedding(v + 1, e, padding_idx=v)   # index v = PAD
        s.lstm = nn.LSTM(e, h, num_layers=2, batch_first=True)
        s.out = nn.Linear(h, v)

    def forward(s, x):
        return s.out(s.lstm(s.emb(x))[0])


def batchify(seqs, v):
    L = min(max(len(x) for x in seqs), MAXLEN)
    X = torch.full((len(seqs), L), v, dtype=torch.long)
    for i, x in enumerate(seqs):
        x = x[:L]
        X[i, :len(x)] = torch.tensor(x)
    return X.to(dev)


def surprises(net, seqs, v, bs=256):
    """list of np arrays: surprise of event t given events <t (first event skipped -> index 0 = event 1)."""
    net.eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            ch = seqs[i:i + bs]
            X = batchify(ch, v)
            lp = torch.log_softmax(net(X[:, :-1]), -1)
            tgt = X[:, 1:]
            s = -lp.gather(2, tgt.clamp(max=v - 1).unsqueeze(-1)).squeeze(-1).cpu().numpy()
            for j, x in enumerate(ch):
                res.append(s[j, :max(min(len(x), MAXLEN) - 1, 0)])
    return res


def run(agent, dataset, dirs, prefix, epochs=15, max_train=50000, seed=0, hidden=64):
    random.seed(seed); torch.manual_seed(seed); np.random.seed(seed)
    normal, abnormal = {}, {}
    for d in dirs:                       # re-split ourselves: AIT's 1% train is too small
        normal.update(read_seq(AIT / d / f"{prefix}_train"))
        normal.update(read_seq(AIT / d / f"{prefix}_test_normal"))
        abnormal.update(read_seq(AIT / d / f"{prefix}_test_abnormal"))
    allseq = {**normal, **abnormal}
    v = max(max(s) for s in allseq.values() if s) + 1
    sp = split3(normal, abnormal, seed)
    lab = lambda i: int(i in abnormal)
    tr = [allseq[i] for i in sp["train"] if len(allseq[i]) > 1][:max_train]
    print(f"{agent}: vocab={v} train={len(tr)} val={len(sp['val'])} test={len(sp['test'])}")

    net = Net(v, h=hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for ep in range(epochs):
        net.train(); random.shuffle(tr); tot = 0
        for i in range(0, len(tr), 128):
            X = batchify(tr[i:i + 128], v)
            loss = nn.functional.cross_entropy(net(X[:, :-1]).reshape(-1, v), X[:, 1:].reshape(-1).clamp(max=v - 1),
                                               reduction="none").reshape(X[:, 1:].shape)
            m = (X[:, 1:] != v).float()
            loss = (loss * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(f"epoch {ep} loss {tot / max(len(tr) // 128, 1):.4f}")

    def raw_of(ids):
        S = surprises(net, [allseq[i] for i in ids], v)
        return [float(s.max()) if len(s) else 0.0 for s in S], S

    val, test = sp["val"], sp["test"]
    rv, _ = raw_of(val)
    thr = best_threshold([lab(i) for i in val], rv)
    cal = ecdf_scorer([r for r, i in zip(rv, val) if not lab(i)])
    rt, St = raw_of(test)
    report(agent, [lab(i) for i in test], rt, thr, dict(dataset=dataset, vocab=v, train_n=len(tr), seed=seed, hidden=hidden, epochs=epochs))
    torch.save({"state": net.state_dict(), "v": v, "thr": thr, "hidden": hidden,
                "ref": [float(r) for r, i in zip(rv, val) if not lab(i)]}, OUT / "models" / f"{agent}.pt")

    out = []
    for i, r, s in zip(test, rt, St):
        top = np.argsort(-s)[:3]
        ev = [{"line": None, "text": None, "note": f"event#{int(k) + 1} id={allseq[i][int(k) + 1]} surprise={s[k]:.2f}"}
              for k in top]
        out.append(Finding(agent, dataset, "session", i, cal(r), r >= thr, thr, evidence=ev,
                           model="deeplog-lstm", label=lab(i)))
    write_findings(agent, out)
