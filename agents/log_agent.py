"""Log Analysis Agent (Day 1): raw log -> structured records -> baselines -> anomalies with line-numbered evidence.
    python agents/log_agent.py                    # runs HDFS, OpenStack, BGL and writes outputs/log_agent/
Detects: error spikes, early warnings (rising warn/error trend), new/rare error patterns, and tells a harmless volume
spike apart from an anomaly. Unsupervised: BGL labels are used ONLY to score the result afterwards.
"""
import json
import re
import sys
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain as X  # noqa: E402
from llm_client import Client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "log_agent"
OUT.mkdir(parents=True, exist_ok=True)
HUB = ROOT / "loghub"

# dataset -> (files, max lines per file, time bucket)
DATASETS = {
    "HDFS": ([HUB / "HDFS" / "HDFS_2k.log"], None, "1h"),
    "OpenStack": ([ROOT / "data/raw/openstack" / f for f in ("openstack_normal1.log", "openstack_abnormal.log", "openstack_normal2.log")], None, "5min"),
    "BGL": ([ROOT / "data/raw/bgl/BGL.log"], 400_000, "1h"),
}
OS_LINE = re.compile(r"^(\S+) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \d+ (\w+) (\S+) (.*)$")
HDFS_LINE = re.compile(r"^(\d{6}) (\d{6}) \d+ (\w+) ([^:]+): (.*)$")
SECRET = re.compile(r"(?i)\b(password|passwd|token|api[_-]?key|secret)\b(\s*[=:]\s*)\S+")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
SEV = {"WARNING": "WARN", "SEVERE": "ERROR", "FAILURE": "FATAL", "CRITICAL": "FATAL", "TRACE": "ERROR"}
BAD = ("ERROR", "FATAL")


def mask(text):
    return EMAIL.sub("<EMAIL>", SECRET.sub(r"\1\2<SECRET>", text))


def parse_line(dataset, line):
    """one raw line -> dict(timestamp, service, severity, content, host, label) or None (continuation line)."""
    if dataset == "HDFS":
        m = HDFS_LINE.match(line)
        if not m:
            return None
        d, t, lvl, comp, msg = m.groups()
        return dict(timestamp=datetime.strptime(d + t, "%y%m%d%H%M%S"), service=comp.split("$")[0], severity=SEV.get(lvl, lvl),
                    content=msg, host=None, label=None)
    if dataset == "OpenStack":
        m = OS_LINE.match(line)
        if not m:
            return None
        src, ts, lvl, comp, msg = m.groups()
        return dict(timestamp=datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f"), service=src.split(".log")[0], severity=SEV.get(lvl, lvl),
                    content=re.sub(r"^\[req-[^\]]*\] ", "", msg), host=comp, label=None)
    p = line.split(None, 9)                                          # BGL
    if len(p) < 10 or not p[1].isdigit():
        return None
    return dict(timestamp=datetime.fromtimestamp(int(p[1]), timezone.utc).replace(tzinfo=None), service=p[7],
                severity=SEV.get(p[8], p[8]), content=p[9], host=p[3], label=int(p[0] != "-"))


def miner(dataset=None):
    c = TemplateMinerConfig()
    c.profiling_enabled = False
    # OpenStack messages differ by one word ("VM Paused" / "VM Resumed"), so it needs a stricter, deeper tree
    c.drain_sim_th, c.drain_depth = (0.8, 8) if dataset == "OpenStack" else (0.5, 4)
    c.masking_instructions = [MaskingInstruction(r"blk_-?\d+", "BLK"),
                              MaskingInstruction(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "ID"),
                              MaskingInstruction(r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", "IP"),
                              MaskingInstruction(r"0x[0-9a-fA-F]+", "HEX"),
                              MaskingInstruction(r"(?<![A-Za-z0-9])[-+]?\d+(\.\d+)?(?![A-Za-z0-9])", "NUM")]
    return TemplateMiner(config=c)


def structure(dataset, files, max_lines=None):
    """-> DataFrame, one row per log record, with original line numbers (lineStart..lineEnd covers continuation lines)."""
    tm, rows = miner(dataset), []
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for n, raw in enumerate(islice(fh, max_lines), 1):
                raw = raw.rstrip("\n")
                r = parse_line(dataset, raw)
                if r is None:
                    if rows and rows[-1]["file"] == f.name:
                        rows[-1]["lineEnd"] = n                       # traceback etc. belongs to the previous record
                    continue
                r["content"] = mask(r["content"])
                r.update(dataset=dataset, file=f.name, lineNumber=n, lineStart=n, lineEnd=n, raw=mask(raw)[:400],
                         cluster=tm.add_log_message(r["content"])["cluster_id"])
                rows.append(r)
    templates = {c.cluster_id: c.get_template() for c in tm.drain.clusters}
    df = pd.DataFrame(rows)
    df["EventId"] = "E" + df.cluster.astype(str)
    df["EventTemplate"] = df.cluster.map(templates)
    return df.drop(columns="cluster"), tm


def robust_z(x, window=48, minp=6):
    """z-score of each value against the median/MAD of PAST buckets only (no look-ahead)."""
    past = x.shift(1)
    med = past.rolling(window, min_periods=minp).median()
    mad = (past - med).abs().rolling(window, min_periods=minp).median()
    scale = np.maximum(1.4826 * mad, np.sqrt(med.clip(lower=0)) + 1)
    # alarm level in plain counts: the smallest value with z >= 4 (and at least 5 events)
    return ((x - med) / scale).fillna(0), med.fillna(0), np.ceil(med + 4 * scale).fillna(5).clip(lower=5)


def evidence(rows, n=5):
    order = rows.assign(rank=rows.severity.map({"FATAL": 0, "ERROR": 1, "WARN": 2}).fillna(3))
    order = order.sort_values(["rank", "lineNumber"]).drop_duplicates("EventId").head(n)
    return [dict(file=r.file, lineStart=int(r.lineStart), lineEnd=int(r.lineEnd), timestamp=str(r.timestamp), service=r.service,
                 severity=r.severity, EventId=r.EventId, text=r.content[:220]) for r in order.itertuples()]


def server_of(df):
    """'server' = the node for BGL, otherwise the service/component."""
    return df.host.fillna(df.service) if df.dataset.iloc[0] == "BGL" else df.service


def server_trends(df, bucket, top=5):
    """for the servers with most warnings/errors: trend shape, plus reason / likely meaning for their worst window."""
    d = df.assign(server=server_of(df), win=df.timestamp.dt.floor(bucket))
    bad = d[d.severity.isin(BAD + ("WARN",))]
    wins = np.sort(d.win.unique())                                      # only windows that have logs (files have gaps)
    out = []
    for name, total in bad.server.value_counts().head(top).items():
        mine = bad[bad.server == name]
        series = mine.groupby("win").size().reindex(wins, fill_value=0)
        peak, med = series.idxmax(), float(series.median())
        third = max(len(series) // 3, 1)
        first, last = series.iloc[:third].mean(), series.iloc[-third:].mean()
        shape = ("spike" if series[peak] >= max(5, 5 * med + 5) else "rising" if last > 1.5 * first + 1
                 else "falling" if first > 1.5 * last + 1 else "steady")
        rows = mine[mine.win == peak] if shape == "spike" else mine
        e = X.points_to(rows)
        words = {"spike": f"mostly quiet, then {int(series[peak]):,} in one window on {pd.Timestamp(peak):%d %b %H:%M}",
                 "rising": f"growing: about {first:.0f} per window early, {last:.0f} late",
                 "falling": f"shrinking: about {first:.0f} per window early, {last:.0f} late",
                 "steady": f"steady at about {series.mean():.0f} per window"}[shape]
        step = max(len(series) // 60, 1)
        out.append(dict(server=str(name), records=int(total), trend=shape, reason=f"{name}: {int(total):,} warnings/errors, {words}.",
                        series=[int(series.iloc[i:i + step].max()) for i in range(0, len(series), step)],
                        drivers=X.drivers(rows, 3), points_to=e, evidence=evidence(rows, 3)))
    return out


def detect(df, bucket):
    findings, timeline = [], []
    df = df.assign(win=df.timestamp.dt.floor(bucket))
    first_seen = df.groupby("EventId").win.min()
    for fname, g in df.groupby("file", sort=False):                   # files are separate recordings: separate baselines
        idx = pd.date_range(g.win.min(), g.win.max(), freq=bucket)
        c = pd.DataFrame(index=idx)
        c["total"] = g.groupby("win").size().reindex(idx, fill_value=0)
        c["errors"] = g[g.severity.isin(BAD)].groupby("win").size().reindex(idx, fill_value=0)
        c["warns"] = g[g.severity == "WARN"].groupby("win").size().reindex(idx, fill_value=0)
        c["bad"] = c.errors + c.warns
        ze, base_e, thr_e = robust_z(c.errors); zb, base_b, thr_b = robust_z(c.bad); zt, base_t, _ = robust_z(c.total)
        # the raw counts themselves must climb over three windows (an average also "rises" after one burst that is already over)
        rising = (c.bad >= c.bad.shift(1)) & (c.bad.shift(1) >= c.bad.shift(2)) & (c.bad > c.bad.shift(2))
        warmup = idx[int(len(idx) * 0.2)] if len(idx) > 5 else idx[-1]
        groups = {w: x for w, x in g.groupby("win")}
        for i, w in enumerate(idx):
            rows, kind = groups.get(w), None
            timeline.append(dict(t=str(w), file=fname, total=int(c.total[w]), errors=int(c.errors[w]), warns=int(c.warns[w])))
            if rows is None:
                continue
            bad_rows = rows[rows.severity.isin(BAD + ("WARN",))]

            def add(type_, sev, score, why, ev_rows, **x):
                top = ev_rows.service.value_counts().index[0]
                srv = server_of(ev_rows).value_counts()
                where = f"{top} (mostly node {srv.index[0]})" if ev_rows.dataset.iloc[0] == "BGL" else top
                findings.append(dict(type=type_, severity=sev, window_start=str(w), window_end=str(w + pd.Timedelta(bucket)),
                                     file=fname, service=top, server=srv.index[0], servers_affected=int(len(srv)),
                                     score=round(float(score), 2), why=why, evidence=evidence(ev_rows),
                                     **X.explain(type_, ev_rows, where=where, start=w, bucket=bucket, severity=sev,
                                                 before=c.bad.iloc[max(i - 3, 0):i].tolist(), **x)))

            if ze[w] >= 4 and c.errors[w] >= 5:
                kind = "spike"
                add("error_spike", "High", ze[w], f"{int(c.errors[w])} errors in this window; normal is about {base_e[w]:.0f}", rows[rows.severity.isin(BAD)],
                    observed=c.errors[w], normal=base_e[w], threshold=thr_e[w])
            elif zb[w] >= 4 and c.bad[w] >= 5:
                kind = "spike"
                add("warning_spike", "Medium", zb[w], f"{int(c.bad[w])} warnings+errors; normal is about {base_b[w]:.0f}", bad_rows,
                    observed=c.bad[w], normal=base_b[w], threshold=thr_b[w])
            elif rising[w] and c.bad[w] >= max(3, 1.5 * base_b[w]) and zb[w] >= 1.5:
                add("early_warning", "Medium", zb[w], f"warnings+errors rising 3 windows in a row, now {int(c.bad[w])} vs normal {base_b[w]:.0f} (below spike level)", bad_rows,
                    observed=c.bad[w], normal=base_b[w], history=c.bad.iloc[max(i - 2, 0):i + 1].tolist())
            if zt[w] >= 4 and kind is None and c.bad[w] <= base_b[w] + 2:
                add("normal_spike", "Info", zt[w], f"log volume jumped to {int(c.total[w])} but errors did not rise: treated as normal load, no alarm", rows,
                    observed=c.total[w], normal=base_t[w])
            if w > warmup:
                new = bad_rows[bad_rows.EventId.map(first_seen) == w]
                if len(new):
                    add("new_error_pattern", "Medium" if len(new) < 20 else "High", len(new),
                        f"{new.EventId.nunique()} warning/error template(s) never seen before in this data", new,
                        observed=len(new), normal=0)
    return findings, timeline


def lead_times(findings):
    """for each error/warning spike: was there an early_warning or new pattern on the same file shortly BEFORE it?"""
    out = []
    spikes = [f for f in findings if f["type"].endswith("_spike") and f["type"] != "normal_spike"]
    early = [f for f in findings if f["type"] in ("early_warning", "new_error_pattern")]
    for s in spikes:
        t = pd.Timestamp(s["window_start"])
        prior = [pd.Timestamp(e["window_start"]) for e in early if e["file"] == s["file"] and
                 pd.Timedelta(0) < t - pd.Timestamp(e["window_start"]) <= pd.Timedelta("12h")]
        if prior:
            s["early_signal_minutes_before"] = int((t - max(prior)).total_seconds() // 60)
            out.append(s["early_signal_minutes_before"])
    return dict(spikes=len(spikes), spikes_with_earlier_signal=len(out), median_lead_min=int(np.median(out)) if out else None)


def parser_check(dataset):
    """grouping accuracy of our Drain3 setup against LogHub's hand-checked 2k sample."""
    gold = pd.read_csv(HUB / dataset / f"{dataset}_2k.log_structured.csv")
    tm = miner(dataset)
    pred = [tm.add_log_message(c)["cluster_id"] for c in gold.Content.astype(str)]
    gold = gold.assign(pred=pred)
    gsize = gold.groupby("EventId").size()
    ok = sum(len(g) for _, g in gold.groupby("pred") if g.EventId.nunique() == 1 and gsize[g.EventId.iloc[0]] == len(g))
    return round(ok / len(gold), 3)


def analyse(name):
    files, max_lines, bucket = DATASETS[name]
    t0 = time.time()
    df, tm = structure(name, files, max_lines)
    findings, timeline = detect(df, bucket)
    for f in findings:
        f["dataset"] = name
    rank = {"High": 0, "Medium": 1, "Low": 2, "Info": 3}
    findings.sort(key=lambda f: (rank[f["severity"]], -f["score"]))
    for i, f in enumerate(findings, 1):
        f["id"] = f"{name}-{i}"
    X.add_llm_hypotheses(findings, Client())
    top = df[df.severity.isin(BAD + ("WARN",))]
    summary = dict(
        dataset=name, lines=int(df.lineEnd.sub(df.lineStart).add(1).sum()), records=len(df), files=[f.name for f in files],
        time_range=[str(df.timestamp.min()), str(df.timestamp.max())], bucket=bucket,
        services={k: int(v) for k, v in df.service.value_counts().head(10).items()},
        severity={k: int(v) for k, v in df.severity.value_counts().items()},
        templates=int(df.EventId.nunique()), parser_grouping_accuracy_2k=parser_check(name),
        top_error_templates=[dict(EventId=e, template=t, count=int(n)) for (e, t), n in
                             top.groupby(["EventId", "EventTemplate"]).size().sort_values(ascending=False).head(8).items()],
        sample=[dict(raw=r.raw, lineNumber=int(r.lineNumber), timestamp=str(r.timestamp), service=r.service, severity=r.severity,
                     EventId=r.EventId, EventTemplate=r.EventTemplate, content=r.content[:200],
                     params=[p.value for p in (tm.extract_parameters(r.EventTemplate, r.content, exact_matching=False) or [])][:6],
                     dataset=name, file=r.file, lineStart=int(r.lineStart), lineEnd=int(r.lineEnd))
                for r in df.drop_duplicates("EventId").head(8).itertuples()],
        findings_by_type={k: int(v) for k, v in pd.Series([f["type"] for f in findings]).value_counts().items()},
        early_warning=lead_times(findings), findings=findings[:200], server_trends=server_trends(df, bucket), timeline=timeline, seconds=None)
    if name == "BGL":                                                 # labels used only here, to score the detector
        alerts = df[df.label == 1].groupby(df.timestamp.dt.floor(bucket)).size()
        bursts = set(str(t) for t in alerts[alerts >= 50].index)
        flagged = set(f["window_start"] for f in findings if f["type"] != "normal_spike")
        with_alert = set(str(t) for t in alerts.index)
        quiet = set(f["window_start"] for f in findings if f["type"] == "normal_spike") - flagged
        summary["evaluation"] = dict(
            normal_spike_windows=len(quiet), normal_spike_windows_with_real_alerts=len(quiet & with_alert),
            labelled_alert_bursts=len(bursts), bursts_flagged=len(bursts & flagged),
            burst_recall=round(len(bursts & flagged) / max(len(bursts), 1), 3), flagged_windows=len(flagged),
            flagged_windows_with_real_alerts=len(flagged & with_alert),
            precision=round(len(flagged & with_alert) / max(len(flagged), 1), 3),
            share_of_all_windows_with_alerts=round(len(with_alert) / max(len(timeline), 1), 3))
    summary["seconds"] = round(time.time() - t0, 1)
    json.dump(summary, open(OUT / f"{name}.json", "w", encoding="utf-8"), default=str)
    df.drop(columns="label").to_parquet(OUT / f"{name}_structured.parquet")
    return summary


if __name__ == "__main__":
    for name in sys.argv[1:] or DATASETS:
        s = analyse(name)
        print(f"\n{name}: {s['lines']} lines, {s['records']} records, {s['templates']} templates, {s['seconds']}s, "
              f"parser accuracy(2k)={s['parser_grouping_accuracy_2k']}")
        print("  findings:", s["findings_by_type"], "| early warning:", s["early_warning"])
        if "evaluation" in s:
            print("  evaluation:", s["evaluation"])
        for f in s["findings"][:2]:
            e = f["evidence"][0]
            print(f"  [{f['severity']}] {f['type']} {f['window_start']} {f['service']}: {f['why']} | {e['file']}:{e['lineStart']} {e['text'][:80]}")
