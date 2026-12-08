"""Run the whole multi-agent workflow end to end and record what each agent did.
    python agents/run_demo.py              # logs -> anomalies -> evaluator -> incidents -> forecasts -> one traced story
    python agents/run_demo.py --publish    # also send results through Kafka into Elasticsearch (Docker must be running)
    python agents/run_demo.py --story      # only rebuild the traced story
-> outputs/workflow.json (steps, counts, seconds) and outputs/story_BGL.json
"""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correlation as C  # noqa: E402
import log_agent as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RAW = ROOT / "data" / "raw" / "bgl" / "BGL.log"
HISTORY = pd.Timedelta("7D")


class State(TypedDict):
    done: list                      # one record per agent that has had its turn


def load(path):
    return json.load(open(OUT / path, encoding="utf-8"))


def read_slice(start, end):
    """BGL lines with start <= time < end, parsed, keeping their line number in the original file."""
    lo, hi = start.timestamp(), end.timestamp()          # naive pandas timestamps are read as UTC, like the parser
    rows = []
    with open(RAW, encoding="utf-8", errors="replace") as fh:
        for n, raw in enumerate(fh, 1):
            p = raw.split(None, 2)
            if len(p) < 3 or not p[1].isdigit() or not lo <= int(p[1]) < hi:
                continue
            r = L.parse_line("BGL", raw.rstrip("\n"))
            if r:
                r["content"] = L.mask(r["content"])
                r.update(dataset="BGL", file=RAW.name, lineNumber=n, lineStart=n, lineEnd=n, raw=L.mask(raw.rstrip("\n"))[:400])
                rows.append(r)
    df = pd.DataFrame(rows)
    tm = L.miner("BGL")
    ids = [tm.add_log_message(c)["cluster_id"] for c in df.content]
    templates = {c.cluster_id: c.get_template() for c in tm.drain.clusters}
    return df.assign(EventId=[f"E{i}" for i in ids], EventTemplate=[templates[i] for i in ids])


def build_story():
    """follow one forecast that came true through every agent. A missing link is reported, never filled in."""
    risk = load("risk/BGL.json")
    came_true = [f for f in risk["forecasts"] if f["happened"]]
    if not came_true:
        raise RuntimeError("no BGL forecast came true: nothing to trace")
    fc = max(came_true, key=lambda f: f["probability"])
    mid, at = fc["server"], pd.Timestamp(fc["at"])
    horizon = pd.Timedelta(hours=int(fc["horizon"].split()[1]))
    df = read_slice(at - HISTORY, at + horizon)
    past = df[df.timestamp < at]                                          # agents see nothing after the forecast time
    mine = past.host.str.startswith(mid)

    findings, _ = L.detect(past, "1h")
    on_mid = lambda f: str(f["server"]).startswith(mid)
    recent = [f for f in findings if f["type"] != "normal_spike" and at - pd.Timestamp(f["window_end"]) <= pd.Timedelta("24h")]
    near = [f for f in recent if on_mid(f)]
    scope = f"on {mid}"
    if not near:
        near, scope = recent, f"elsewhere in the system (none on {mid} itself)"
    near = sorted(near, key=lambda f: (f["window_start"], f["score"]), reverse=True)[:3]

    signals = C.signals_from(findings, "BGL") + [s for s in C.team_signals_bgl(before=at) if s["start"] >= at - HISTORY]
    incidents = C.correlate(signals, pd.Timedelta("2h"), "BGL")
    touching = [i for i in incidents if any(s.startswith(mid) for s in i["servers"]) and at - pd.Timestamp(i["end"]) <= pd.Timedelta("24h")]
    incident = max(touching, key=lambda i: i["end"], default=None)

    after = df[(df.timestamp >= at) & df.host.str.startswith(mid) & (df.label == 1)]
    line = lambda r: dict(file=r.file, lineStart=int(r.lineNumber), lineEnd=int(r.lineNumber), severity=r.severity,
                          text=r.content[:200], timestamp=str(r.timestamp))
    bad = past[mine & past.severity.isin(L.BAD + ("WARN",))]
    story = dict(
        server=mid, as_of=str(at),
        selection=dict(rule="picked because it came true", came_true=len(came_true), shown=len(risk["forecasts"]),
                       came_true_by_tier=risk["metrics"]["came_true_by_tier"]),
        note="Replay of real BGL logs. Nothing after the forecast time is used until the last step.",
        logs=dict(agent="Log Analysis Agent (parsing)", read=len(past), from_line=int(past.lineNumber.min()),
                  to_line=int(past.lineNumber.max()), on_server=int(mine.sum()), event_types=int(past.EventId.nunique()),
                  lines=[line(r) for r in bad.tail(4).itertuples()]),
        anomalies=dict(agent="Log Analysis Agent (detection)", total=len(findings), scope=scope, items=near,
                       missing=None if near else "no anomaly flagged in the 24 hours before the forecast"),
        incident=dict(agent="Correlation Agent", total=len(incidents), item=incident,
                      agreed=[i["summary"] for i in incidents if len(i["agents"]) > 1],
                      missing=None if incident else f"no incident involving {mid} in the 24 hours before the forecast"),
        prediction=dict(agent="Prediction Agent", item=fc, metrics=dict(precision=risk["metrics"]["model"]["precision"],
                        came_true_by_tier=risk["metrics"]["came_true_by_tier"])),
        outcome=dict(agent="Check against BGL's own labels", failed=bool(len(after)), alerts=len(after),
                     first_after_minutes=int((after.timestamp.min() - at).total_seconds() // 60) if len(after) else None,
                     lines=[line(r) for r in after.head(3).itertuples()]))
    json.dump(story, open(OUT / "story_BGL.json", "w", encoding="utf-8"), default=str)
    return story


def count_logs():
    s = [load(f"log_agent/{d}.json") for d in L.DATASETS]
    return f"{sum(sum(x['findings_by_type'].values()) for x in s):,} anomalies in {sum(x['lines'] for x in s):,} lines"


def count_agent2():
    m = load("E_bgl_rack_metrics.json")
    base = m["n_pos"] / m["n"]
    return (f"{sum(1 for _ in open(OUT / 'E_bgl_rack_findings.jsonl', encoding='utf-8')):,} rack alerts on full BGL; "
            f"skill {(m['pr_auc'] - base) / (1 - base):.2f}")


def count_boot():
    m = load("F_openstack_boot_metrics.json")
    return (f"{round(m['recall'] * m['n_pos'])} of {m['n_pos']} failed VMs caught, "
            f"{m['false_alarms_unseen_healthy_run']} false alarms on an unseen healthy run")


def count_eval():
    return f"{sum(1 for _ in open(OUT / 'diagnoses.jsonl', encoding='utf-8'))} diagnoses"


def count_corr():
    return f"{sum(len(load(f'incidents_corr/{d}.json')) for d in ('BGL', 'OpenStack', 'HDFS', 'Synthetic'))} incidents"


def count_pred():
    return f"{sum(len(load(f'risk/{d}.json')['forecasts']) for d in ('BGL', 'OpenStack', 'HDFS', 'Synthetic'))} risk forecasts"


def count_lab():
    m = load("risk/Lab.json")["metrics"]["model"]
    return f"warned before {m['warned_before']} of {m['failures']} lab failures"


def count_actions():
    items = [x for d in ("BGL", "Synthetic", "Lab") for x in load(f"risk/{d}.json")["forecasts"]]
    items += [x for d in ("BGL", "Synthetic") for x in load(f"incidents_corr/{d}.json")]
    return f"{sum(len(x['actions']) for x in items)} actions with reasons"


def count_grader():
    c = load("scorecard.json")
    bad = sum(s["dropped"] for s in c["scores"])
    return f"{len(c['scores'])} scores, {bad} below baseline" + ("; drift flagged" if c["drift"] and c["drift"]["drifted"] else "")


def count_coverage():
    rows = load("coverage.json")["scenarios"]
    return f"{sum(r['status'] == 'covered' for r in rows)} of {len(rows)} scenarios covered, {sum(r['status'] == 'partial' for r in rows)} partial"


def count_story():
    s = load("story_BGL.json")
    return f"{s['server']}: " + ("failure came true" if s["outcome"]["failed"] else "no failure followed")


# (agent, what it does, section of the dashboard, script and arguments, how to count its output)
STEPS = [
    ("Log Analysis Agent", "reads raw logs, flags anomalies", "anomalies", ["agents/log_agent.py"], count_logs),
    ("Anomaly Agent (rack)", "per-rack 5-minute anomalies on full BGL", "anomalies", ["agents/agent2_bridge.py"], count_agent2),
    ("Slow-boot Agent", "OpenStack VMs that boot too slowly", "anomalies", ["agents/openstack_boot_bridge.py"], count_boot),
    ("Evaluator Agent", "weighs the team's models", "evaluator", ["agents/evaluator.py", "--llm"], count_eval),
    ("Correlation Agent", "groups alarms into incidents", "incidents", ["agents/correlation.py"], count_corr),
    ("Prediction Agent", "forecasts failures", "risk", ["agents/prediction.py"], count_pred),
    ("Prediction (CPU/memory)", "same, with real container readings", "end-to-end", ["agents/prediction_lab.py"], count_lab),
    ("Recommendation Agent", "suggests actions (runs inside the two above)", "risk", None, count_actions),
    ("Grader", "checks scores, human verdicts and drift", "evaluator", ["agents/grader.py"], count_grader),
    ("Brief coverage", "matches results to the assignment", "evaluator", ["agents/coverage.py"], count_coverage),
    ("End-to-end trace", "follows one real case through all agents", "end-to-end", ["agents/run_demo.py", "--story"], count_story),
]


def kafka_up():
    try:
        with socket.create_connection(("127.0.0.1", 9092), timeout=1):
            return True
    except OSError:
        return False


def skip_reason(agent, argv):
    """decisions the workflow takes before a step; None = run it."""
    if agent == "End-to-end trace" and not any(f["happened"] for f in load("risk/BGL.json")["forecasts"]):
        return "no forecast came true, nothing to trace"
    if agent == "Pipeline publish":
        if "--publish" not in argv:
            return "not asked (add --publish)"
        if not kafka_up():
            return "Kafka is not running"
    return None


def build_graph(steps, argv, run=lambda cmd: subprocess.run([sys.executable, *cmd], cwd=ROOT).returncode == 0, save=True):
    """one LangGraph node per agent. A node runs or skips its agent, records what happened, and the graph carries on:
    a failed step leaves its last good output for the agents after it."""
    graph = StateGraph(State)
    names = []

    def node(agent, does, section, cmd, count):
        def step(state):
            print(f"-> {agent}: {does}", flush=True)
            why = skip_reason(agent, argv)
            ok, seconds = True, None
            if why:
                out = f"skipped: {why}"
            else:
                t0 = time.time()
                ok = cmd is None or run(cmd)
                seconds = round(time.time() - t0, 1) if cmd else None
                try:
                    out = count()
                except Exception as e:                               # no output at all
                    out, ok = f"no output ({type(e).__name__})", False
                if not ok:
                    out = f"FAILED; showing the last good output: {out}"
            row = dict(agent=agent, does=does, section=section, output=out, seconds=seconds, ok=ok, skipped=bool(why),
                       ran_at=time.strftime("%Y-%m-%d %H:%M"))
            done = state["done"] + [row]
            if save:
                json.dump(done, open(OUT / "workflow.json", "w", encoding="utf-8"))
            print(f"   {out}" + (f" ({seconds} s)" if seconds else ""), flush=True)
            return {"done": done}
        return step

    for spec in steps:
        graph.add_node(spec[0], node(*spec))
        names.append(spec[0])
    graph.add_edge(START, names[0])
    for a, b in zip(names, names[1:]):
        graph.add_edge(a, b)
    graph.add_edge(names[-1], END)
    return graph.compile()


def main(argv):
    steps = STEPS + [("Pipeline publish", "Kafka -> Elasticsearch", "pipeline", ["pipeline/indexer.py"], lambda: "results indexed")]
    done = build_graph(steps, argv).invoke({"done": []})["done"]
    return 0 if all(s["ok"] for s in done) else 1


if __name__ == "__main__":
    if "--story" in sys.argv:
        s = build_story()
        print(s["server"], s["as_of"], "| anomalies:", len(s["anomalies"]["items"]), s["anomalies"]["scope"],
              "| incident:", bool(s["incident"]["item"]), "| outcome:", s["outcome"]["alerts"], "alerts")
    else:
        raise SystemExit(main(sys.argv[1:]))
