"""Grader: checks each agent's measured score against a saved baseline, counts human verdicts, and looks for drift.
    python agents/grader.py                 # -> outputs/scorecard.json  (first run also saves the baseline)
    python agents/grader.py --rebaseline    # accept today's scores as the new baseline (a person decides this)
It only flags. Nothing is retrained or changed automatically.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prediction as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DROP = 0.05                              # a score this far below its baseline is flagged


def load(path):
    p = OUT / path
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def current_scores():
    """higher is better for every entry."""
    s = {}
    if m := load("log_agent/BGL.json"):
        s["Log Analysis: BGL alert bursts caught"] = m["evaluation"]["burst_recall"]
        s["Log Analysis: flagged windows with real alerts"] = m["evaluation"]["precision"]
    if m := load("incidents_corr/metrics.json"):
        s["Correlation: right root cause (synthetic)"] = m["root_cause_correct"] / max(m["incidents"], 1)
    if m := load("risk/BGL.json"):
        s["Prediction: BGL PR-AUC"] = m["metrics"]["model"]["pr_auc"]
    if m := load("risk/Lab.json"):
        s["Prediction: lab failures warned"] = m["metrics"]["model"]["warned_before"] / max(m["metrics"]["model"]["failures"], 1)
    for name, stem in (("A sequence", "A_openstack_seq_kalaki"), ("C HDFS LSTM", "C_hdfs_lstm"), ("D BGL line", "D_bgl_line")):
        if m := load(f"{stem}_metrics.json"):
            s[f"Model {name}: F1"] = m["f1"]
    return {k: round(float(v), 4) for k, v in s.items()}


def compare(now, base):
    return [dict(name=k, score=v, baseline=base.get(k), dropped=k in base and v < base[k] - DROP) for k, v in now.items()]


def verdicts():
    p, latest = OUT / "feedback.jsonl", {}
    if p.exists():
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            latest[(r["dataset"], r["server"], r["at"])] = r["verdict"]
    out = {}
    for (ds, *_), v in latest.items():
        out.setdefault(ds, dict(confirmed=0, false_alarm=0))[v] += 1
    return out


def drift(df, last_hours=7 * 24, train_share=0.6):
    """does the latest week still look like the training period? df: hour, bad, tpl (one row per log line)."""
    h0, h1 = df.hour.min(), df.hour.max()
    cut = h0 + int((h1 - h0) * train_share)
    train, recent = df[df.hour < cut], df[df.hour > h1 - last_hours]
    # compare message OPENINGS with hex values and paths masked: whole strings are cut at a fixed length upstream, so the
    # same message with a longer number would otherwise count as a new type
    kind = {t: re.sub(r"(/[\w.#-]+)+", "/PATH", re.sub(r"\b(0x)?[0-9a-f#]*#[0-9a-f#]*\b", "#", t))[:32] for t in df.tpl.unique()}
    new = float((~recent.tpl.map(kind).isin(set(train.tpl.map(kind)))).mean())
    was, now = float(train.bad.mean()), float(recent.bad.mean())
    ratio = (now + 1e-9) / (was + 1e-9)
    flags = []
    if new > 0.05:
        flags.append(f"{new:.0%} of recent lines are message types never seen in training")
    if ratio > 2 or ratio < 0.5:
        flags.append(f"warning/error share moved from {was:.1%} to {now:.1%}")
    return dict(data="BGL: latest 7 days against the training period", new_message_share=round(new, 4),
                bad_share_training=round(was, 4), bad_share_recent=round(now, 4), drifted=bool(flags), reasons=flags)


def main():
    now, base_path = current_scores(), OUT / "scorecard_baseline.json"
    if "--rebaseline" in sys.argv or not base_path.exists():
        json.dump(now, open(base_path, "w"), indent=1)
    base = json.load(open(base_path))
    card = dict(ran_at=time.strftime("%Y-%m-%d %H:%M"), scores=compare(now, base), human=verdicts(),
                drift=drift(P.read_bgl()[0]) if P.BGL.exists() else None)
    json.dump(card, open(OUT / "scorecard.json", "w", encoding="utf-8"))
    print(f"{len(card['scores'])} scores, {sum(s['dropped'] for s in card['scores'])} below baseline; "
          f"drift: {card['drift']['reasons'] if card['drift'] and card['drift']['drifted'] else 'none'}")


if __name__ == "__main__":
    main()
