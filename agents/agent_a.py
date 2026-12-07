"""Agent A (OpenStack sequence): raw log file in -> Finding per VM instance, with original line numbers.
    python agents/agent_a.py <log file> [...]     # analyse
    python agents/agent_a.py --selfcheck          # parser and scores must reproduce the training run
Needs outputs/models/A_openstack_seq_kalaki.pt (python training/a_openstack_sequence.py --kalaki --epochs 30).
Trained on the Kalaki OpenStack setup only: on other OpenStack deployments many templates are unknown and it will over-alert.
The parsing below mirrors anomaly-detection-log-datasets/openstack_parse.py on purpose (quirks included): the model only
understands event ids produced exactly that way.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import torch  # noqa: E402
from common import AIT, OUT, Finding, ecdf_scorer, read_findings, write_findings  # noqa: E402
from seq_lstm import Net, dev, surprises  # noqa: E402

NAME = "A_openstack_seq_kalaki"
UNKNOWN = 0                       # template ids start at 1, so 0 was never seen in training -> very surprising
# (marker before the instance id, text that means "this is not an id")
MARKERS = [("instance: ", None), (" for instance ", None), ("/servers/", "detail"), (" domain id: ", None),
           ("/instances/", "_base"), (" Instance ", None), (" Conflict updating instance ", None), (" consumer ", None)]
TEMPLATES = [t.rstrip("\n").split("<*>") for t in open(AIT / "templates" / "OpenStack_templates.csv", encoding="utf-8")]


def instance_id(line):
    for marker, skip in MARKERS:
        p = line.find(marker)
        if p != -1:
            rest = line[p + len(marker):]
            if not (skip and rest.startswith(skip)):
                return rest[:36]
    return None


def event_id(line):
    p = line.find("-] ")
    msg = line[p + 2:] if p != -1 else line[line.find("ERROR ") + 6:]
    for i, parts in enumerate(TEMPLATES):
        cur, hit = 0, True
        for part in parts:
            at = msg.find(part, cur)
            if at == -1:
                hit = False
                break
            cur = at + len(part)
        if hit and (msg[cur:] == "" or parts[-1] == ""):
            return i + 1
    return UNKNOWN


def parse(path):
    """-> {instance id: [(event id, line number, text)]}, number of lines without an instance id"""
    sessions, dropped = {}, 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            sid = instance_id(line)
            if sid is None:
                dropped += 1
                continue
            sessions.setdefault(sid, []).append((event_id(line), n, line[:300]))
    return sessions, dropped


_model = None


def model():
    global _model
    if _model is None:
        c = torch.load(OUT / "models" / f"{NAME}.pt", map_location=dev)
        net = Net(c["v"], h=c["hidden"]).to(dev)
        net.load_state_dict(c["state"])
        _model = (net, c["v"], c["thr"], ecdf_scorer(c["ref"]))
    return _model


def expected_instead(events, k, top=3):
    """what the model thought event k would be, given the events before it -> [(event id, probability, template)], p(actual)."""
    net, v, _, _ = model()
    x = torch.tensor([[e if e < v else UNKNOWN for e in events[:k]]], dtype=torch.long, device=dev)
    with torch.no_grad():
        p = torch.softmax(net(x)[0, -1], -1)
    name = lambda i: "<*>".join(TEMPLATES[i - 1]) if 1 <= i <= len(TEMPLATES) else "unknown event"
    best = torch.topk(p, top)
    actual = float(p[events[k]]) if events[k] < v else 0.0
    return [(int(i), float(q), name(int(i))) for q, i in zip(best.values, best.indices)], actual


def run(path):
    """-> (findings sorted most suspicious first, stats)"""
    net, v, thr, calibrate = model()
    sessions, dropped = parse(path)
    ids = list(sessions)
    seqs = [[e if e < v else UNKNOWN for e, _, _ in sessions[i]] for i in ids]
    S = surprises(net, seqs, v) if ids else []
    out = []
    for sid, s in zip(ids, S):
        rows = sessions[sid]
        raw = float(s.max()) if len(s) else 0.0
        top = np.argsort(-s)[:3]                      # s[k] is the surprise of event k+1
        seq = [e for e, _, _ in rows]
        ev = [{"line": rows[k + 1][1], "text": rows[k + 1][2],
               "expected": [dict(p=round(q, 3), template=t[:120]) for _, q, t in expected_instead(seq, k + 1)[0]],
               "note": f"event#{k + 1} id={rows[k + 1][0]} surprise={s[k]:.2f}" + (" UNKNOWN template" if rows[k + 1][0] == UNKNOWN else "")}
              for k in (int(x) for x in top)]
        out.append((raw, Finding("A_openstack_seq", "openstack", "session", sid, calibrate(raw), raw >= thr, thr,
                                 file=Path(path).name, line_start=rows[0][1], line_end=rows[-1][1], evidence=ev,
                                 model="deeplog-lstm")))
    out.sort(key=lambda x: -x[0])                     # raw surprise breaks the ties among saturated 1.00 scores
    n_events = sum(len(x) for x in sessions.values())
    stats = dict(sessions=len(ids), flagged=sum(f.is_anomaly for _, f in out), lines_without_instance=dropped,
                 unknown_template_share=round(sum(e == UNKNOWN for x in sessions.values() for e, _, _ in x) / max(n_events, 1), 4))
    return [f for _, f in out], stats


def selfcheck():
    import pandas as pd
    raw = AIT / "openstack_parisakalaki" / "openstack-logs"
    ref = pd.read_parquet(OUT / "session_lines_kalaki.parquet")
    trained = {f.unit_id: f for f in read_findings(OUT / f"{NAME}_findings.jsonl")}
    compared = 0
    for file, g in ref.groupby("file"):
        sessions, _ = parse(raw / file)
        for sid, rows in g.groupby("seq_id"):
            assert [(e, n) for e, n, _ in sessions[sid]] == list(zip(rows.event_type, rows.line_no)), (file, sid)
        for f in run(raw / file)[0]:
            if f.unit_id in trained:
                assert f.is_anomaly == trained[f.unit_id].is_anomaly, (file, f.unit_id)
                compared += 1
    assert compared == len(trained), (compared, len(trained))
    print(f"selfcheck OK: parser matches AIT on {ref.seq_id.nunique()} sessions; decisions match training on {compared}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
    for log in a.logs:
        findings, stats = run(log)
        print(f"\n{Path(log).name}: {stats}")
        for f in [x for x in findings if x.is_anomaly][:3]:
            print(f"  ANOMALY instance {f.unit_id}  score {f.score:.2f}  lines {f.line_start}-{f.line_end}")
            for e in f.evidence[:2]:
                print(f"     line {e['line']} ({e['note']}): {e['text'][:110]}")
        write_findings(f"A_agent_{Path(log).stem}", findings)
