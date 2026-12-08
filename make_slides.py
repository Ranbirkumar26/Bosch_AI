"""Five-minute deck. Every number is read from outputs/, so the slides cannot drift from the results.
    python make_slides.py        -> LogPulse.pptx
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
BG, INK, ACCENT, SURFACE = (RGBColor.from_string(c) for c in ("F3F0E8", "17211F", "0B6F68", "FFFDF8"))


def load(path):
    return json.load(open(ROOT / "outputs" / path, encoding="utf-8"))


def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.space_after = line, Pt(10)
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
    return tf


def card(slide, x, y, w, h, title, lines, size=15):
    box = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb, box.line.color.rgb = SURFACE, ACCENT
    box.shadow.inherit = False
    text(slide, x + .12, y + .08, w - .24, .5, [title], 16, ACCENT, True)
    text(slide, x + .12, y + .58, w - .24, h - .65, lines, size)


def page(deck, title, minutes):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    text(s, .6, .35, 10.5, .8, [title], 30, INK, True)
    text(s, 11.2, .5, 1.6, .4, [minutes], 12, ACCENT, True)
    return s


def main():
    log, lab, bgl = load("log_agent/BGL.json"), load("risk/Lab.json")["metrics"], load("risk/BGL.json")["metrics"]
    corr = load("incidents_corr/metrics.json")
    ev, m = log["evaluation"], lab["model"]
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)

    s = page(deck, "LogPulse: predictive incident intelligence", "0:00-0:40")
    text(s, .6, 1.5, 12, .6, ["Logs say what broke, usually after it broke. We want the warning first, with a reason."], 22, ACCENT, True)
    text(s, .6, 2.6, 12, 4, ["Understand logs, detect anomalies, correlate them, predict failures, recommend actions.",
                             "Every alarm carries: what happened, why it was flagged, the log lines, and what is not known.",
                             "Free models only: free API, then a local model, then rules. A person decides every action."], 20)

    s = page(deck, "Agents and how they talk", "0:40-1:30")
    steps = [("Log Analysis", "parses, flags anomalies"), ("Team models", "sequence, session, line models"), ("Evaluator", "weighs models by test score"),
             ("Correlation", "groups alarms into incidents"), ("Prediction", "failure risk with reasons"), ("Actions", "recommends from rules")]
    for i, (name, does) in enumerate(steps):
        card(s, .5 + i * 2.1, 1.5, 1.95, 1.9, name, [does], 13)
    card(s, .5, 3.8, 6, 2.9, "Live path (lab service)", ["collector, detector, predictor, correlator, recommender: separate processes",
                                                      "they exchange messages only through Kafka"])
    card(s, 6.9, 3.8, 6, 2.9, "Batch path (HDFS, OpenStack, BGL)", ["Vector parses and masks, Kafka buffers, Elasticsearch indexes",
                                                                "LangGraph runs the agents; each node can skip or carry on"])

    s = page(deck, "Demo", "1:30-3:20")
    text(s, .6, 1.6, 12, 5, ["1. Live (Kafka): a memory leak. Logs stay normal, the agents warn, the container is killed.",
                             "2. Replay: a sudden crash. No warning, and we do not pretend there is one.",
                             "3. Real BGL case, step by step. Picked because it came true; we say so.",
                             "4. Incidents: about a thousand nodes lose their link to one address within minutes.",
                             "5. Service health tiles; ask \"What's wrong with my logs?\"; press Confirm or False alarm."], 22)

    s = page(deck, "Measured results", "3:20-4:05")
    card(s, .5, 1.5, 4, 5, "Detection (real BGL)", [f"{ev['bursts_flagged']} of {ev['labelled_alert_bursts']} alert bursts flagged",
                                                    f"{ev['precision']:.0%} of flagged windows hold real alerts (all windows: {ev['share_of_all_windows_with_alerts']:.0%})"], 18)
    card(s, 4.7, 1.5, 4, 5, "Prediction with CPU and memory", [f"{m['warned_before']} of {m['failures']} lab failures warned in advance",
                                                              f"logs alone: {lab['logs_only']['warned_before']} of {lab['logs_only']['failures']}",
                                                              f"false alarms in healthy runs: {m['healthy_runs_with_false_alarm']}"], 18)
    card(s, 8.9, 1.5, 4, 5, "Correlation (synthetic)", [f"{corr['root_cause_correct']} of {corr['incidents']} scripted incidents: right root cause",
                                                       f"with only links found in real logs: {corr['dependencies']['learned_only']['root_cause_correct']} of {corr['incidents']}"], 18)

    cov = load("coverage.json")
    s = page(deck, "The brief: scenarios, data, scope", "4:05-4:35")
    text(s, .6, 1.4, 12.1, 4.6, [f"{x['name']} ({x['status']}): {x['number']}" for x in cov["scenarios"]], 17)
    text(s, .6, 5.9, 12.1, 1.4, ["Data: HDFS, BGL, OpenStack (labels, timestamps, components). None has CPU or memory readings: those come from our lab.",
                                 "Out of scope, kept out: monitoring platform, Dynatrace/Grafana, production, Kubernetes, shared systems."], 14, ACCENT)

    s = page(deck, "What does not work yet", "4:35-4:50")
    extra = [f"{x['name']}: {x['logs_plus_metrics']['warned_before']} of {x['logs_plus_metrics']['failures']} warned, false alarms {x['logs_plus_metrics']['healthy_runs_with_false_alarm']}"
             for x in lab.get("extra_tests", [])]
    text(s, .6, 1.6, 12, 5, [f"Forecasting on real BGL is weak: precision {bgl['model']['precision']:.1%}. Many failures give no earlier sign: whole groups of nodes fail at once.",
                             "Lab faults are injected by us on a toy service; real systems are messier.", *extra,
                             "Live streaming covers the lab service only. Reviews are recorded, not yet used to retrain."], 19)

    s = page(deck, "Next steps", "4:50-5:00")
    text(s, .6, 1.6, 12, 5, ["Real metrics next to real logs, from a running system.",
                             "Use human reviews to set alarm thresholds."], 22)
    deck.save(ROOT / "LogPulse.pptx")
    print("wrote LogPulse.pptx,", len(deck.slides.__iter__.__self__._sldIdLst), "slides")


if __name__ == "__main__":
    main()
