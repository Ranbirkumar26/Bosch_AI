"""Explanation layer (XAI): turns a detector hit into an English reason, WHY it was flagged, and what it could point to.
Everything under `xai` is computed from the same numbers the detector used, so it is exact, not a story told afterwards.
`points_to` is knowledge, not measurement: it always carries a confidence label and is never stated as fact.
"""
import json
import re
from pathlib import Path

import pandas as pd

RULES = json.load(open(Path(__file__).with_name("causes.json"), encoding="utf-8"))
for r in RULES:
    r["rx"] = re.compile(r["match"])


def rule_for(text):
    for r in RULES:
        if r["rx"].search(text):
            return r
    return None


def drivers(rows, n=5):
    """the event templates that make up the window, biggest first, with their share."""
    counts = rows.EventTemplate.value_counts()
    ids = rows.drop_duplicates("EventTemplate").set_index("EventTemplate").EventId
    total = int(counts.sum())
    out = []
    for tpl, c in counts.head(n).items():
        r = rule_for(tpl)
        out.append(dict(EventId=ids[tpl], template=tpl[:160], count=int(c), share=round(c / total, 3),
                        category=r["category"] if r else "unknown"))
    return out


def counterfactual(rows, threshold):
    """smallest set of templates whose removal would have kept the window under the alarm level."""
    counts = rows.EventTemplate.value_counts()
    left, removed = int(counts.sum()), []
    ids = rows.drop_duplicates("EventTemplate").set_index("EventTemplate").EventId
    for tpl, c in counts.items():
        if left < threshold:
            break
        left -= int(c)
        removed.append(ids[tpl])
    return dict(remove=removed[:6], removed_templates=len(removed), remaining=left, threshold=int(threshold))


def points_to(rows):
    """pick the most informative known pattern: rule weight x share. Trace and dump lines (weight 0) only if nothing else."""
    scores, matched = {}, {}
    total = max(len(rows), 1)
    for tpl, c in rows.EventTemplate.value_counts().items():
        r = rule_for(tpl)
        if r:
            i = RULES.index(r)
            matched[i] = matched.get(i, 0) + int(c)
            scores[i] = r["weight"] * (0.2 + matched[i] / total)
    if not matched:
        return dict(cause="No known pattern matches these lines.", category="unknown", checks=["Read the cited lines"],
                    confidence="unknown", matched_share=0.0, also=[], highlight=[])
    best = max(scores, key=lambda i: (scores[i], matched[i]))
    r = RULES[best]
    also = [dict(category=RULES[i]["category"], cause=RULES[i]["cause"], share=round(matched[i] / total, 3))
            for i in sorted(matched, key=lambda i: -scores[i]) if i != best and RULES[i]["weight"] > 0][:2]
    words = sorted({m.group(0) for t in rows.content.head(200) for m in [r["rx"].search(t)] if m and len(m.group(0)) > 3})[:4]
    return dict(cause=r["cause"], category=r["category"], checks=r["checks"],
                confidence="known pattern" if r["weight"] > 0 else "weak: only trace or dump lines",
                matched_share=round(matched[best] / total, 3), also=also, highlight=words)


def _when(start, bucket):
    s = pd.Timestamp(start)
    e = s + pd.Timedelta(bucket)
    return f"between {s:%H:%M} and {e:%H:%M} on {s.day} {s:%b %Y}"


LEVEL_MEANS = {"FATAL": "FATAL: something stopped working", "ERROR": "ERROR: an operation failed",
               "WARN": "WARN: something went wrong but the system carried on"}


def _entities(rows):
    text = " ".join(rows.content.head(5000))
    kinds = [("data block", r"blk_-?\d+"), ("VM instance", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"),
             ("network address", r"(?:\d{1,3}\.){3}\d{1,3}")]
    out = [f"{len(found)} {name}{'es' if name.endswith('s') else 's' if len(found) > 1 else ''}"
           for name, rx in kinds if (found := set(re.findall(rx, text)))]
    if "host" in rows and rows.dataset.iloc[0] == "BGL":
        out.append(f"{rows.host.nunique()} node(s)")
    return out


def story(kind, severity, rows, observed, normal, threshold, before, bucket):
    """the plain answers: what is the issue, why is it an error, how did it unfold, when, and why this rating."""
    levels = rows.severity.value_counts()
    mix = ", ".join(f"{n:,} {lvl}" for lvl, n in levels.items())
    rated = {
        "error_spike": f"HIGH because the records are errors or fatals and their number ({int(observed):,}) passed the alarm level ({int(threshold or 0):,}).",
        "warning_spike": f"MEDIUM, not High, because this is mainly a rise in warnings ({mix}): the system reported trouble but did not report enough failed operations to count as an error spike.",
        "early_warning": f"MEDIUM because the count is climbing but has not reached the spike alarm level. It is a heads-up, not a failure.",
        "new_error_pattern": (f"HIGH because 20 or more records are of kinds never seen before ({len(rows):,})." if len(rows) >= 20
                              else f"MEDIUM because these kinds were never seen before but there are only {len(rows)} of them (High starts at 20)."),
        "normal_spike": "INFO, not an alarm, because more lines were written but errors and warnings did not rise.",
    }[kind] + " The rating reflects the log signal, not measured business impact."
    first, last = rows.sort_values("timestamp").iloc[0], rows.sort_values("timestamp").iloc[-1]
    when = (f"First at {first.timestamp:%d %b %Y %H:%M:%S} ({first.file} line {int(first.lineNumber)}), "
            f"last at {last.timestamp:%H:%M:%S} (line {int(last.lineNumber)}).")
    if kind == "normal_spike":
        return dict(what="No fault. This was a busy period.", why_error="It is not an error: no extra warnings or errors came with the extra lines.",
                    how=f"Line volume rose to {int(observed):,} in one window against about {normal:,.0f} usually.", when=when, rated=rated)
    top = rows.EventTemplate.value_counts()
    ranked = sorted(((rule_for(t), int(c)) for t, c in top.items() if rule_for(t)), key=lambda x: (-x[0]["weight"], -x[1]))
    r = ranked[0][0] if ranked else None
    what = r["issue"] + "." if r else "An unrecognised problem: no rule matches these messages (read the cited lines)."
    worst = next((l for l in ("FATAL", "ERROR", "WARN") if l in levels), None)
    why = f"The software itself logged these as {LEVEL_MEANS.get(worst, 'a problem')} ({mix}). " + (r["impact"] if r else "Impact unknown.")
    ordered = rows.sort_values("timestamp").drop_duplicates("EventId")
    chain = " then ".join(f'"{c[:60]}"' for c in ordered.content.head(3))
    lead = f"The {len(before)} time slot(s) before had {', '.join(str(int(v)) for v in before)} warnings and errors. " if before else ""
    touched = _entities(rows)
    how = (f"{lead}Then {len(rows):,} record(s) arrived within one {bucket} slot"
           + (f", touching {', '.join(touched)}" if touched else "") + f". Order of first appearance: {chain}.")
    return dict(what=what, why_error=why, how=how, when=when, rated=rated)


def explain(kind, rows, *, where, start, bucket, observed, normal, severity="", before=(), threshold=None, history=None, total=None):
    args = (kind, severity, rows, observed, max(float(normal), 0.0), threshold, list(before), bucket)
    out = _explain(kind, rows, where=where, start=start, bucket=bucket, observed=observed, normal=normal, threshold=threshold, history=history)
    return dict(out, story=story(*args))


def _explain(kind, rows, *, where, start, bucket, observed, normal, threshold=None, history=None):
    """-> dict(reason, xai, points_to). `rows` = the log records that caused the hit."""
    when, normal = _when(start, bucket), max(float(normal), 0.0)
    usual = "none is usual" if normal < 0.5 else f"about {normal:,.0f} is usual"
    xai = dict(observed=int(observed), normal=round(normal, 1), threshold=None if threshold is None else int(threshold),
               drivers=drivers(rows) if len(rows) else [])
    if kind in ("error_spike", "warning_spike"):
        what = "error" if kind == "error_spike" else "warning or error"
        reason = f"{where} logged {int(observed):,} {what} records {when}; {usual}."
        xai["method"] = "count compared with the median of earlier windows; alarm when far above their normal spread"
        xai["counterfactual"] = counterfactual(rows, threshold)
    elif kind == "early_warning":
        steps = " → ".join(str(int(v)) for v in history)
        reason = f"Warnings and errors on {where} climbed {steps} over the last windows, {when}; {usual}. Not yet a spike."
        xai["method"] = "counts did not fall for three windows, ended higher than they started, and are clearly above normal"
        xai["history"] = [int(v) for v in history]
    elif kind == "new_error_pattern":
        n = rows.EventTemplate.nunique()
        reason = f"{where} produced {n} kind(s) of warning or error never seen earlier in this log, {when}."
        xai["method"] = "event template not present in any earlier window"
    else:
        reason = (f"{where} wrote far more lines than usual ({int(observed):,} against about {normal:,.0f}) {when}, "
                  "but errors did not rise.")
        xai["method"] = "volume spike with a flat error count is treated as normal load"
        return dict(reason=reason, xai=xai, points_to=dict(
            cause="Busy period such as a batch job or traffic peak. No action needed unless errors follow.", category="normal load",
            checks=["None"], confidence="rule: errors flat", matched_share=1.0, also=[], highlight=[]))
    if xai["drivers"]:
        d = xai["drivers"][0]
        reason += f' The largest part ({d["share"]:.0%}) is "{d["template"][:90]}".'
    return dict(reason=reason, xai=xai, points_to=points_to(rows))


def add_llm_hypotheses(findings, client, limit=4):
    """only for hits no rule knows. Clearly labelled as unverified; keeps free-tier quota small."""
    for f in [x for x in findings if x["points_to"]["confidence"] == "unknown"][:limit]:
        r = client.explain(dict(dataset=f.get("dataset"), level="window", unit=f["window_start"], score=f["score"], agents=["log_agent"],
                                question="In plain English, what could these log lines point to? Say 'may' and do not invent facts.",
                                lines=[dict(file=e["file"], line=e["lineStart"], text=e["text"]) for e in f["evidence"]], text=""))
        if r["source"] != "rules" and r["text"]:
            f["points_to"].update(cause=r["text"], confidence=f"LLM hypothesis, unverified ({r['source']})")


def _pct(p):
    return f"{p:.0%}" if p >= 0.01 else "under 1%"


def explain_diagnosis(d):
    """XAI + likely meaning for an Evaluator diagnosis. -> (why: list of sentences, points_to: dict or None)."""
    why = []
    agents = set(d["agents"])
    notes = [e.get("note") or "" for e in d.get("evidence", [])]
    try:
        if any(a.startswith("A_openstack") for a in agents) and d["lines"]:
            import agent_a
            t = pd.read_parquet(Path(__file__).resolve().parents[1] / "outputs" / "session_lines_kalaki.parquet")
            s = t[t.seq_id == d["unit"]].sort_values("pos")
            top = max(d["lines"], key=lambda l: l.get("surprise") or 0)
            k = s.index[(s.file == top["file"]) & (s.line_no == top["line"])]
            if len(k):
                k = list(s.index).index(k[0])
                best, actual = agent_a.expected_instead(s.event_type.tolist(), k)
                why.append(f'At line {top["line"]} the sequence model expected "{best[0][2][:80]}" ({_pct(best[0][1])}) '
                           f'but this event had a probability of {_pct(actual)}.')
        if "D_bgl_line" in agents and d["lines"]:
            from d_bgl_line import word_contributions
            w = word_contributions(d["lines"][0]["text"])
            if w:
                why.append("Words that pushed the line towards alert: " + ", ".join(f'"{g}" (+{v})' for g, v in w) + ".")
    except Exception as e:                                           # an explanation must never break a diagnosis
        why.append(f"Model explanation unavailable ({type(e).__name__}).")
    for n in notes:
        m = re.match(r"(\w+?)(_slope)? \|z\|=([\d.]+)", n)
        if m and len(why) < 3:
            name = {"cpu": "CPU", "mem": "memory", "latency_ms": "response time", "errors": "error count"}.get(m[1], m[1])
            why.append(f"{name} {'was changing' if m[2] else 'was'} {float(m[3]):.0f} times its usual spread from normal.")
        elif n.startswith("SPE=") and len(why) < 3:
            why.append(f"The mix of events in this block differs from normal blocks (reconstruction error {n.split()[0][4:]}).")
        elif n.startswith("event#") and "hdfs" in d["dataset"] and len(why) < 3:
            why.append(f"Event type {n.split('id=')[1].split()[0]} was very unexpected at this point in the block.")
    meaning = None
    for l in d["lines"]:
        r = rule_for(l["text"])
        if r and (meaning is None or r["weight"] > meaning[0]):
            meaning = (r["weight"], dict(cause=r["cause"], category=r["category"], checks=r["checks"],
                                         confidence="known pattern" if r["weight"] else "weak: only trace or dump lines"))
    return why[:3], meaning[1] if meaning else None
