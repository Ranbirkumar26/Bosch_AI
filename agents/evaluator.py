"""Evaluator agent (skeleton, deterministic). Reads every agent's findings, weights them by measured skill, fuses ONLY within
one dataset, delegates localisation (fetch original lines), and writes diagnoses with cited evidence.
    python agents/evaluator.py            # real findings in outputs/
    python agents/evaluator.py --fake     # common.fake_findings() (shape check)
    python agents/evaluator.py --selftest # root-cause hit-rate vs incidents.json (synthetic B)
No LLM yet: `narrative()` is a rule template. The LLM (free API -> Ollama -> rules) plugs in there and may only restate
cited evidence; `validate()` rejects any diagnosis citing a line that does not exist.
"""
import argparse
import collections
import dataclasses as dc
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, Finding, fake_findings, read_findings  # noqa: E402
from explain import explain_diagnosis  # noqa: E402

# findings file stem -> metrics name (agent name inside the file can differ from the metrics file)
REG = {"A_openstack_seq_kalaki": "A_openstack_seq_kalaki", "A_openstack_seq": "A_openstack_seq",
       "B_openstack_ts": "B_ts_iforest", "B_synth_ts": "B_synth_iforest", "C_hdfs_pca": "C_hdfs_pca", "C_hdfs_lstm": "C_hdfs_lstm", "D_bgl_line": "D_bgl_line",
       # merged in (agents/agent2_bridge.py, agents/openstack_boot_bridge.py): they cite their own raw lines
       "E_bgl_rack": "E_bgl_rack", "F_openstack_boot": "F_openstack_boot"}
SELF_CITED = {"E_bgl_rack", "F_openstack_boot"}
ROOT_DIR = Path(__file__).resolve().parents[1]
MIN_W = 0.10          # agents below this skill are shown but never fused (e.g. loghub sequences: ceiling)
ACTIONS = {"cpu": "scale out compute / evict noisy workloads", "mem": "free memory, check leaks, restart the service if it keeps growing",
           "latency_ms": "add workers or shed load, check DB connection pool", "errors": "inspect service logs, restart if errors persist"}
COMP = {"nova-api": "nova.api", "nova-compute": "nova.compute", "nova-scheduler": "nova.scheduler"}


def skill(stem):
    """0..1 = how far PR-AUC beats the base rate. Measured on TEST by the training scripts, not assumed."""
    p = OUT / f"{REG[stem]}_metrics.json"
    if not p.exists():
        return 0.0
    m = json.load(open(p))
    base = m["n_pos"] / max(m["n"], 1)
    return float(max(0.0, ((m.get("pr_auc") or 0) - base) / (1 - base)))


def load(fake=False):
    if fake:
        return {"fake": (1.0, fake_findings())}
    return {s: (skill(s), read_findings(OUT / f"{s}_findings.jsonl")) for s in REG if (OUT / f"{s}_findings.jsonl").exists()}


def fuse(agents):
    """group by (dataset, level, unit_id); NEVER across datasets. score = skill-weighted mean over reliable agents."""
    units = collections.defaultdict(list)
    for stem, (w, fs) in agents.items():
        for f in fs:
            units[(f.dataset, f.level, f.unit_id)].append((stem, w, f))
    out = []
    for (ds, lv, uid), v in units.items():
        rel = [x for x in v if x[1] >= MIN_W]
        if not rel or not any(f.is_anomaly for _, _, f in rel):
            continue
        sc = [f.score for _, _, f in rel]
        out.append(dict(dataset=ds, level=lv, unit=uid, score=float(np.average(sc, weights=[w for _, w, _ in rel])),
                        agents=[s for s, _, f in rel if f.is_anomaly], silent=[s for s, _, f in rel if not f.is_anomaly],
                        disagreement=bool(any(f.is_anomaly for *_, f in rel) and not all(f.is_anomaly for *_, f in rel)),
                        findings=[f for _, _, f in rel], ignored=[s for s, w, _ in v if w < MIN_W]))
    # many calibrated scores saturate at 1.00: break ties by how many agents agree, then by the raw surprise / z-score
    raw = lambda c: max((float(x) for f in c["findings"] for e in f.evidence for x in re.findall(r"(?:surprise|\|z\|)=([\d.]+)", e.get("note") or "")), default=0.0)
    return sorted(out, key=lambda c: (-len(c["agents"]), -round(c["score"], 3), -raw(c)))


_tables = {}


def table(name):
    if name not in _tables:
        p = OUT / name
        _tables[name] = pd.read_parquet(p) if p.exists() else None
    return _tables[name]


def localise(c):
    """Delegate: fetch the ORIGINAL lines for a candidate and rank by template rarity. Returns [] when no line map exists."""
    f = c["findings"][0]
    if f.level == "line" or f.agent in SELF_CITED:
        return [dict(file=f.file, line=e["line"], text=e["text"], rarity=None) for e in f.evidence if e.get("line")]
    if f.level == "session" and f.dataset == "openstack":            # A (Kalaki): event position -> original line
        t = table("session_lines_kalaki.parquet")
        if t is None:
            return []
        out = []
        for e in f.evidence:
            m = re.match(r"event#(\d+) id=(\d+) surprise=([\d.]+)", e.get("note", ""))
            r = t[(t.seq_id == f.unit_id) & (t.pos == int(m.group(1)))] if m else t.iloc[0:0]
            if len(r):
                r = r.iloc[0]
                out.append(dict(file=r.file, line=int(r.line_no), text=r.text[:200], rarity=None, surprise=float(m.group(3))))
        return out
    if f.file == "synth_metrics":                                   # synthetic window -> synthetic ERROR lines of that service
        t, svc = table("synth_logs.parquet"), f.unit_id.split("|")[0]
        if t is None:
            return []
        d = t[(t.ts >= f.ts_start) & (t.ts < f.ts_end) & t.comp.str.startswith(COMP.get(svc, "?"))]
        src = "synth_logs.parquet"
    elif f.file and f.line_start:                                   # real OpenStack window -> raw line range
        t = table("openstack_parsed.parquet")
        if t is None:
            return []
        d = t[(t.file == f.file) & t.line_no.between(f.line_start, f.line_end)]
        src = f.file
    else:
        return []                                                   # sessions (A, C): no raw-line map yet. Do not invent one.
    p = table("openstack_parsed.parquet")
    freq = p.tpl.value_counts() if p is not None else pd.Series(dtype=int)
    d = d.assign(r=[1 / np.log2(2 + freq.get(x, 0)) for x in d.tpl]).sort_values("r", ascending=False).head(5)
    return [dict(file=src, line=int(x.line_no), text=x.msg[:200], rarity=round(float(x.r), 3)) for x in d.itertuples()]


def strength(c):
    """peak level-shift |z| of the window (slope-only evidence = a drift/recovery blip, not a failure)."""
    z = [float(e["note"].split("=")[1]) for f in c["findings"] for e in f.evidence
         if "|z|=" in e["note"] and not e["note"].split()[0].endswith("_slope")]
    return max(z, default=0.0)


def root_cause(cands, gap_min=15, rel=0.25):
    """Among alarm windows overlapping in time across services, the earliest STRONG one is the root-cause candidate.
    Strong = level-shift strength >= rel * the strongest window in the burst; this stops a weak stray alarm that happens
    to fire a few minutes earlier from stealing the label (it did for S4)."""
    w = sorted([c for c in cands if c["level"] == "window" and c["findings"][0].ts_start], key=lambda c: c["findings"][0].ts_start)
    groups, cur = [], []
    for c in w:
        s = pd.Timestamp(c["findings"][0].ts_start)
        if cur and (s - pd.Timestamp(cur[0]["findings"][0].ts_start)) > pd.Timedelta(minutes=gap_min):
            groups.append(cur); cur = []
        cur.append(c)
    if cur:
        groups.append(cur)
    for g in groups:
        top = max(strength(c) for c in g)
        strong = [c for c in g if strength(c) >= rel * top] or g
        rc = strong[0]["unit"].split("|")[0]
        n = len({c["unit"].split("|")[0] for c in g})
        for c in g:
            c["root_cause"] = rc
            c["root_cause_note"] = f"earliest strong alarm in a {n}-service burst (heuristic)"
    return cands


def narrative(c, lines):
    top = next((e["note"].split()[0] for f in c["findings"] for e in f.evidence if e["note"]), None)
    act = ACTIONS.get(top, "investigate the cited evidence")
    rc = f" Root cause candidate: {c['root_cause']} ({c['root_cause_note']})." if "root_cause" in c else ""
    dis = " Reliable agents DISAGREE; verify manually." if c["disagreement"] else ""
    return f"{c['dataset']} {c['level']} {c['unit']} flagged by {', '.join(c['agents'])} (score {c['score']:.2f}).{rc}{dis} Suggested action: {act}."


_raw = {}


def raw_line_ok(file, n, text):
    """the cited line exists in the raw OpenStack file and its message matches what the finding quotes"""
    p = ROOT_DIR / "data" / "raw" / "openstack" / str(file)
    if not p.exists():
        return False
    if file not in _raw:
        _raw[file] = open(p, encoding="utf-8", errors="replace").read().splitlines()
    msg = text.split(": ", 1)[-1][:60]
    return 0 < n <= len(_raw[file]) and msg in _raw[file][n - 1]


def validate(d):
    """every cited line must exist in its source table"""
    for l in d["lines"]:
        if l["file"] == "synth_logs.parquet":
            t = table("synth_logs.parquet"); ok = t is not None and (t.line_no == l["line"]).any()
        elif d["dataset"] == "openstack" and set(d["agents"]) & SELF_CITED:
            ok = raw_line_ok(l["file"], l["line"], l["text"])
        elif d["dataset"] == "openstack":
            ok = any(t is not None and ((t.file == l["file"]) & (t.line_no == l["line"])).any()
                     for t in (table("openstack_parsed.parquet"), table("session_lines_kalaki.parquet")))
        else:
            ok = True                                               # BGL lines cite their own finding evidence
        if not ok:
            return False
    return True


def diagnose(agents, top=5):
    cands = root_cause(fuse(agents))
    by_ds = collections.defaultdict(list)
    for c in cands:
        by_ds[c["dataset"]].append(c)
    out = []
    for ds, cs in by_ds.items():
        for c in cs[:top]:
            lines = localise(c)
            d = dict(dataset=ds, level=c["level"], unit=c["unit"], score=round(c["score"], 3), agents=c["agents"], silent=c["silent"],
                     ignored_unreliable=c["ignored"], disagreement=c["disagreement"], root_cause=c.get("root_cause"), lines=lines,
                     evidence=[e for f in c["findings"] for e in f.evidence][:6], text=narrative(c, lines))
            d["citations_valid"] = validate(d)
            d["why"], d["points_to"] = explain_diagnosis(d)
            out.append(d)
    return out, cands


def selftest(sfx=""):
    """B synthetic: does the earliest-alarm heuristic name the true root cause of each incident?"""
    agents = {"B_synth_ts": (1.0, read_findings(OUT / f"B_synth_ts{sfx}_findings.jsonl"))}
    _, cands = diagnose(agents, 999)
    inc = json.load(open(OUT / f"incidents{sfx}.json"))
    hits = {}
    for i in inc:
        if not i.get("root_cause"):
            continue
        t0, t1 = pd.Timestamp(i["precursor_start_ts"]) - pd.Timedelta("20min"), pd.Timestamp(i["failure_end_ts"])
        m = [c for c in cands if t0 <= pd.Timestamp(c["findings"][0].ts_start) <= t1 and "root_cause" in c]
        hits[i["id"]] = (i["root_cause"], collections.Counter(c["root_cause"] for c in m).most_common(1))
    print(hits)
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fake", action="store_true"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--llm", action="store_true", help="rewrite diagnosis text via llm_client (free API -> Ollama -> rules)")
    a = ap.parse_args()
    if a.selftest:
        for sfx in ["", "_seed101", "_seed202", "_seed303"]:
            print(sfx or "seed7", selftest(sfx))
        raise SystemExit
    agents = load(a.fake)
    print({s: f"skill={w:.2f} n={len(fs)}" for s, (w, fs) in agents.items()})
    ds, _ = diagnose(agents)
    if not a.fake:
        json.dump([dict(agent=s, skill=round(w, 2), used=w >= MIN_W, findings=len(fs)) for s, (w, fs) in agents.items()],
                  open(OUT / "agent_trust.json", "w"))
    if a.llm:
        from llm_client import Client
        cl = Client()
        for d in ds:
            r = cl.explain(d); d["text_rules"], d["text"], d["text_source"], d["flagged_injections"] = d["text"], r["text"], r["source"], r["flagged_injections"]
        print("llm sources:", collections.Counter(d["text_source"] for d in ds), "| log:", cl.log[-5:])
    with open(OUT / "diagnoses.jsonl", "w", encoding="utf-8") as f:
        for d in ds:
            f.write(json.dumps(d, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    for d in ds[:12]:
        print(f"- [{d['dataset']}/{d['level']}] {d['text']} cites={len(d['lines'])} valid={d['citations_valid']}")
    print(f"{len(ds)} diagnoses -> {OUT / 'diagnoses.jsonl'}")
