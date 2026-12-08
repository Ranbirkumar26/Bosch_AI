"""Correlation Agent: groups related anomalies into incidents, orders them, and names a root-cause CANDIDATE.
    python agents/correlation.py            # writes outputs/incidents_corr/<dataset>.json and scores itself on synthetic data
Two signals are linked when they are close in time AND share something: the same server or service, a service that calls the
other (OpenStack request path), the same rack (BGL), the same VM / data block / address, or the same kind of cause.
This is co-occurrence, not proof of causation. Datasets are never linked to each other.
"""
import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluator as E  # noqa: E402
import explain as X  # noqa: E402
import log_agent as L  # noqa: E402
import recommend as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "incidents_corr"
OUT.mkdir(parents=True, exist_ok=True)
# who calls whom (enrichment the logs do not carry): an error in one can surface in the others
DEPENDS = {frozenset(p) for p in [("nova-api", "nova-scheduler"), ("nova-scheduler", "nova-compute"), ("nova-api", "nova-compute")]}
ENTITY = re.compile(r"blk_-?\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|(?:\d{1,3}\.){3}\d{1,3}")


def learn_depends(files=None, min_requests=50):
    """service pairs that handled the same request id, read from raw OpenStack logs."""
    seen = {}
    for f in files or sorted((ROOT / "data" / "raw" / "openstack").glob("openstack_*.log")):
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s, r = re.match(r"(nova-\w+)\.log", line), re.search(r"\[(req-[0-9a-f-]{36})", line)
                if s and r:
                    seen.setdefault(r[1], set()).add(s[1])
    pairs = collections.Counter(frozenset((a, b)) for v in seen.values() for a in v for b in v if a < b)
    return {p: n for p, n in pairs.items() if n >= min_requests}


def dependency_check():
    """how much of the synthetic result rests on the hand-written map: score again with only what the logs show."""
    global DEPENDS
    learned, declared = learn_depends(), DEPENDS
    DEPENDS = set(learned)
    try:
        only_learned, _ = score_synthetic()
    finally:
        DEPENDS = declared
    return dict(learned=[dict(link=" <-> ".join(sorted(p)), requests=n) for p, n in learned.items()],
                declared_not_in_logs=[" <-> ".join(sorted(p)) for p in declared - set(learned)], learned_only=only_learned)


def links(a, b):
    """-> list of reasons why two signals belong together (empty = unrelated)."""
    if a["dataset"] != b["dataset"]:
        return []
    out = []
    if a["server"] == b["server"]:
        out.append("same server")
    elif frozenset((a["service"], b["service"])) in DEPENDS:
        out.append("one service calls the other")
    elif a["dataset"] == "BGL" and a["server"][:3] == b["server"][:3]:
        out.append("same rack")
    shared = a["entities"] & b["entities"]
    if shared:
        out.append(f"same {'data block' if next(iter(shared)).startswith('blk') else 'VM or address'}")
    if a["category"] == b["category"] and a["category"] not in ("unknown", "error trace", "crash dump"):
        out.append(f"same kind of cause ({a['category']})")
    return out


def group(signals, gap):
    """chain signals in time order into incidents; a signal joins an incident it is linked to and that is still 'open'."""
    incidents = []
    for s in sorted(signals, key=lambda x: x["start"]):
        for inc in incidents:
            if s["start"] - inc["end"] <= gap and any(links(s, m) for m in inc["signals"]):
                inc["signals"].append(s)
                inc["end"] = max(inc["end"], s["end"])
                break
        else:
            incidents.append(dict(signals=[s], start=s["start"], end=s["end"]))
    return incidents


def evidence_graph(sig, root, limit=10):
    """what supports the root-cause candidate: signals (who saw what, when), the log line behind each, and why they are linked."""
    shown = sorted(sig, key=lambda s: (s["start"], -s["strength"]))[:limit]
    if root not in shown:
        shown = [root] + shown[:limit - 1]
        shown.sort(key=lambda s: s["start"])
    nodes, edges = [], []
    for i, s in enumerate(shown):
        nodes.append(dict(id=f"s{i}", type="signal", label=s["what"], server=s["server"], agent=s.get("source", "?"), at=str(s["start"]),
                          severity=s["severity"], root=s is root))
        if s["lines"]:
            l = s["lines"][0]
            nodes.append(dict(id=f"l{i}", type="line", label=f"{l['file']}:{l['lineStart']}", text=l.get("text", "")[:200], server=s["server"]))
            edges.append(dict(source=f"l{i}", target=f"s{i}", why="cited by", minutes=0))
        for j in range(i - 1, -1, -1):                      # nearest earlier signal it is linked to
            if why := links(shown[j], s):
                edges.append(dict(source=f"s{j}", target=f"s{i}", why=", ".join(why),
                                  minutes=int((s["start"] - shown[j]["start"]).total_seconds() // 60)))
                break
    return dict(nodes=nodes, edges=edges, signals_shown=len(shown), signals_total=len(sig))


def describe(inc, dataset, n):
    sig = inc["signals"]
    top = max(s["strength"] for s in sig)
    strong = [s for s in sig if s["strength"] >= 0.25 * top] or sig             # weak stray alarms never become root cause
    root = min(strong, key=lambda s: (s["start"], -s["strength"]))
    firsts = {}
    for s in sorted(strong, key=lambda x: x["start"]):
        firsts.setdefault(s["server"], s)
    chain = [dict(server=k, after_minutes=int((v["start"] - root["start"]).total_seconds() // 60)) for k, v in firsts.items()]
    edges = []
    order = list(firsts.values())
    for a, b in zip(order, order[1:]):
        edges.append(dict(source=a["server"], target=b["server"], minutes=int((b["start"] - a["start"]).total_seconds() // 60),
                          why=links(a, b) or ["close in time"]))
    worst = max(sig, key=lambda s: ({"High": 2, "Medium": 1}.get(s["severity"], 0), s["strength"]))
    severity = "High" if any(s["severity"] == "High" for s in sig) or len(firsts) >= 20 else "Medium"
    lines = [l for s in sorted(strong, key=lambda x: x["start"]) for l in s["lines"][:2]][:6]
    many = len(firsts) > 1
    summary = (f"{len(sig)} related alarm(s) on {len(firsts)} server(s) between {inc['start']:%d %b %H:%M} and {inc['end']:%H:%M}. "
               + (f"It showed up first on {root['server']} and then on {', '.join(c['server'] for c in chain[1:4])}."
                  if many else f"All on {root['server']}."))
    shared = collections.Counter(e for s in sig for e in s["entities"]).most_common(1)
    if many and shared and shared[0][1] >= max(3, 0.8 * len(sig)):
        summary += f" {shared[0][1]} of {len(sig)} alarms name {shared[0][0]}: look there first."
    return dict(id=f"{dataset}-INC{n}", dataset=dataset, start=str(inc["start"]), end=str(inc["end"]), severity=severity,
                servers=list(firsts), summary=summary, root_cause=root["server"],
                agents=sorted({s.get("source", "?") for s in sig}), graph=evidence_graph(sig, root),
                root_cause_note=("earliest strong signal among linked servers; a candidate, not proven" if many
                                 else "only one server involved"),
                category=worst["category"], meaning=worst["meaning"], chain=chain, edges=edges,
                timeline=[dict(at=str(s["start"]), server=s["server"], what=s["what"], severity=s["severity"])
                          for s in sorted(sig, key=lambda x: x["start"])][:12],
                evidence=lines, actions=R.recommend(lines, driver="recent errors", category=worst["category"], level=severity,
                                               basis="seen in the logs (an incident that happened, not a forecast)"))


def log_signals(name):
    s = json.load(open(ROOT / "outputs" / "log_agent" / f"{name}.json", encoding="utf-8"))
    return signals_from(s["findings"], name), 2 * pd.Timedelta(s["bucket"])


def signals_from(findings, name):
    out = []
    for f in findings:
        if f["type"] == "normal_spike":
            continue
        out.append(dict(dataset=name, start=pd.Timestamp(f["window_start"]), end=pd.Timestamp(f["window_end"]),
                        server=str(f["server"]), service=f["service"], category=f["points_to"]["category"],
                        entities={m for e in f["evidence"] for m in ENTITY.findall(e["text"])}, strength=float(min(f["score"], 50)),
                        severity=f["severity"], lines=f["evidence"], what=f["story"]["what"], meaning=f["points_to"]["cause"],
                        source="Log Analysis"))
    return out


def synth_signals(sfx=""):
    path = ROOT / "outputs" / f"B_synth_ts{sfx}_findings.jsonl"
    out = []
    for line in open(path, encoding="utf-8"):
        f = json.loads(line)
        svc = f["unit_id"].split("|")[0]
        z = [(e["note"].split()[0], float(e["note"].split("=")[1])) for e in f["evidence"] if "|z|=" in e["note"]]
        level = [v for k, v in z if not k.endswith("_slope")]
        name = {"cpu": "CPU", "mem": "memory", "latency_ms": "response time", "errors": "errors"}.get(z[0][0].replace("_slope", ""), "a signal")
        cat = {"CPU": "capacity", "memory": "capacity", "response time": "capacity"}.get(name, "application errors")
        out.append(dict(dataset="Synthetic", start=pd.Timestamp(f["ts_start"]), end=pd.Timestamp(f["ts_end"]), server=svc, service=svc,
                        category=cat, entities=set(), strength=max(level, default=0.0),
                        severity="High" if max(level, default=0) >= 15 else "Medium", lines=[], what=f"Unusual {name} on {svc}",
                        meaning=f"Unusual {name} on {svc} (synthetic data).", source="B time-series (synthetic)"))
    return out, pd.Timedelta("15min")


def trusted(stem):
    """same gate as the Evaluator: a model that does not beat chance on its own test set adds nothing."""
    return (E.OUT / f"{stem}_findings.jsonl").exists() and E.skill(stem) >= E.MIN_W


def flagged(stem):
    """a model's anomalies. Its 'label' field is never read."""
    with open(E.OUT / f"{stem}_findings.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if '"is_anomaly": true' in line:
                yield json.loads(line)


def meaning_of(texts, fallback):
    rules = [r for r in map(X.rule_for, texts) if r and r["weight"] > 0]
    r = max(rules, key=lambda r: r["weight"], default=None)
    return (r["category"], r["issue"], r["cause"]) if r else ("unknown", fallback, fallback)


def team_signals_bgl(before=None):
    """D's line model: its flagged lines, with time and node read from BGL.log, one signal per node and hour."""
    if not trusted("D_bgl_line"):
        return []
    wanted = {f["line_start"] for f in flagged("D_bgl_line")}
    groups, last = {}, max(wanted, default=0)
    with open(ROOT / "data" / "raw" / "bgl" / "BGL.log", encoding="utf-8", errors="replace") as fh:
        for n, raw in enumerate(fh, 1):
            if n > last:
                break
            if n not in wanted:
                continue
            r = L.parse_line("BGL", raw.rstrip("\n"))
            if r is None or (before is not None and r["timestamp"] >= before):
                continue
            groups.setdefault((r["host"], pd.Timestamp(r["timestamp"]).floor("1h")), []).append(
                dict(file="BGL.log", lineStart=n, lineEnd=n, timestamp=str(r["timestamp"]), service=r["service"],
                     severity=r["severity"], text=L.mask(r["content"])[:200]))
    out = []
    for (node, _), lines in sorted(groups.items(), key=lambda kv: kv[0][1]):
        cat, issue, cause = meaning_of([l["text"] for l in lines], "Lines the D line model classes as alerts")
        out.append(dict(dataset="BGL", start=pd.Timestamp(lines[0]["timestamp"]), end=pd.Timestamp(lines[-1]["timestamp"]), server=node,
                        service=lines[0]["service"], category=cat, entities={m for l in lines for m in ENTITY.findall(l["text"])},
                        strength=float(min(len(lines), 50)), severity="High" if len(lines) >= 50 else "Medium", lines=lines[:5],
                        what=f"{issue} ({len(lines)} line(s) flagged)", meaning=cause, source="D line model"))
    return out


def team_signals_hdfs():
    """C's session models: flagged blocks that also appear in the HDFS log the Log Analysis Agent reads."""
    path = ROOT / "outputs" / "log_agent" / "HDFS_structured.parquet"
    stems = [s for s in ("C_hdfs_lstm", "C_hdfs_pca") if trusted(s)]
    if not stems or not path.exists():
        return []
    df = pd.read_parquet(path)
    blocks = {}
    for r in df.itertuples():
        for b in set(re.findall(r"blk_-?\d+", r.content)):
            blocks.setdefault(b, []).append(r)
    hit = {f["unit_id"] for s in stems for f in flagged(s) if f["unit_id"] in blocks}
    out = []
    for b in sorted(hit):
        rows = blocks[b]
        cat, issue, cause = meaning_of([r.content for r in rows], "Unusual event order for this data block")
        out.append(dict(dataset="HDFS", start=min(r.timestamp for r in rows), end=max(r.timestamp for r in rows), server=b,
                        service=rows[0].service, category=cat, entities={b}, strength=10.0, severity="Medium",
                        lines=[dict(file=r.file, lineStart=int(r.lineStart), lineEnd=int(r.lineEnd), timestamp=str(r.timestamp),
                                    service=r.service, severity=r.severity, text=r.content[:200]) for r in rows[:3]],
                        what=f"{issue} (block flagged by C)", meaning=cause, source="C HDFS models"))
    return out


def team_signals_agent2(before=None):
    """Agent 2 (per-rack anomaly detector, agents/agent2_bridge.py): one signal per alert; server = the rack."""
    if not trusted("E_bgl_rack") or not (E.OUT / "E_bgl_rack_signals.json").exists():
        return []
    out = []
    for a in json.load(open(E.OUT / "E_bgl_rack_signals.json", encoding="utf-8")):
        start = pd.Timestamp(a["start"])
        if before is not None and start >= before:
            continue
        texts = [l["text"] for l in a["lines"]] or a["top_templates"]
        cat, issue, cause = meaning_of(texts, a["top_templates"][0] if a["top_templates"] else "Unusual errors on this rack")
        why = {"error_ratio": "share of error lines jumped", "rare_templates": "rare messages appeared",
               "new_templates": "never-seen messages appeared"}.get(a["signal"], a["signal"])
        out.append(dict(dataset="BGL", start=start, end=pd.Timestamp(a["end"]), server=a["rack"], service=a["rack"],
                        category=cat, entities={m for t in texts for m in ENTITY.findall(t)}, strength=float(min(a["z"], 50)),
                        severity="High" if a["level"] == "serious" else "Medium", lines=a["lines"][:5],
                        what=f"{a['level']} alert on rack {a['rack']}: {why} ({a['observed']:g} vs usual {a['baseline']:g})",
                        meaning=cause, source="Agent 2 (rack)"))
    return out


def team_signals_boot():
    """Killerhunks' slow-boot detector (agents/openstack_boot_bridge.py): one signal per VM whose boot was too slow."""
    if not trusted("F_openstack_boot"):
        return []
    out = []
    for f in flagged("F_openstack_boot"):
        ev = f["evidence"]
        out.append(dict(dataset="OpenStack", start=pd.Timestamp(f["ts_start"]), end=pd.Timestamp(f["ts_end"]),
                        server="nova-compute", service="nova-compute", category="virtualisation", entities={f["unit_id"]},
                        strength=20.0, severity="High",
                        lines=[dict(file=f["file"], lineStart=e["line"], lineEnd=e["line"], timestamp=f["ts_start"],
                                    service="nova-compute", severity="INFO", text=e["text"]) for e in ev],
                        what=f"VM {f['unit_id'][:8]} booted too slowly: {ev[0]['note'] if ev else ''}",
                        meaning="The hypervisor took far longer than usual to boot this VM; it later failed in the healthy runs' terms.",
                        source="Slow-boot detector (Killerhunks)"))
    return out


TEAM = {"BGL": lambda before=None: team_signals_bgl(before) + team_signals_agent2(before),
        "HDFS": team_signals_hdfs, "OpenStack": team_signals_boot}


def correlate(signals, gap, dataset):
    groups = [g for g in group(signals, gap)]
    ranked = sorted(groups, key=lambda g: (-len({s.get("source") for s in g["signals"]}),
                                           -(max(s["severity"] == "High" for s in g["signals"]) or len({s["server"] for s in g["signals"]}) >= 20), -len({s["server"] for s in g["signals"]}),
                                           -len(g["signals"]), g["start"]))
    return [describe(g, dataset, i) for i, g in enumerate(ranked, 1)]


def score_synthetic():
    """did each scripted incident end up in ONE group, with the true root cause? (4 seeds x 4 incidents)"""
    rows = []
    for sfx in ["", "_seed101", "_seed202", "_seed303"]:
        if not (ROOT / "outputs" / f"B_synth_ts{sfx}_findings.jsonl").exists():
            continue
        sig, gap = synth_signals(sfx)
        incs = correlate(sig, gap, "Synthetic")
        for truth in json.load(open(ROOT / "outputs" / f"incidents{sfx}.json")):
            if not truth.get("root_cause"):
                continue
            t0 = pd.Timestamp(truth["precursor_start_ts"]) - pd.Timedelta("20min")
            fs, t1 = pd.Timestamp(truth["failure_start_ts"]), pd.Timestamp(truth["failure_end_ts"])
            main = [i for i in incs if pd.Timestamp(i["start"]) <= t1 and pd.Timestamp(i["end"]) >= fs]
            best = max(main, key=lambda i: len(i["timeline"])) if main else None
            rows.append(dict(seed=sfx or "seed7", incident=truth["id"], groups=len(main), one_group=len(main) == 1,
                             root_ok=bool(best and best["root_cause"] == truth["root_cause"]),
                             servers_ok=bool(best and set(truth["services"]) <= set(best["servers"]))))
    n = len(rows)
    return dict(data="SYNTHETIC", incidents=n, grouped_into_one=sum(r["one_group"] for r in rows),
                root_cause_correct=sum(r["root_ok"] for r in rows), all_services_included=sum(r["servers_ok"] for r in rows)), rows


if __name__ == "__main__":
    for name in ("BGL", "OpenStack", "HDFS", "Synthetic"):
        try:
            sig, gap = synth_signals() if name == "Synthetic" else log_signals(name)
        except FileNotFoundError as e:                       # a missing upstream output skips that dataset, not the agent
            print(f"{name}: skipped, input missing ({Path(e.filename).name})")
            continue
        sig += TEAM[name]() if name in TEAM else []
        incs = correlate(sig, gap, name)
        json.dump(incs, open(OUT / f"{name}.json", "w", encoding="utf-8"), default=str)
        by = pd.Series([s["source"] for s in sig]).value_counts().to_dict()
        print(f"{name}: {len(sig)} alarms {by} -> {len(incs)} incidents; {sum(len(i['agents']) > 1 for i in incs)} seen by 2+ agents; "
              f"largest on {max((len(i['servers']) for i in incs), default=0)} server(s)")
    metrics, rows = score_synthetic()
    metrics["dependencies"] = dependency_check()
    json.dump(metrics, open(OUT / "metrics.json", "w"))
    print("synthetic check:", metrics)
    for r in rows:
        if not (r["one_group"] and r["root_ok"]):
            print("  miss:", r)
