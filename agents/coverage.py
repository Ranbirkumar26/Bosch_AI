"""Brief coverage: what the assignment asks for, and the measured number that backs each item.
No new analysis: every number is read from outputs/.   python agents/coverage.py  -> outputs/coverage.json
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"

# what was left out on purpose (the brief lists these as out of scope)
SCOPE = [
    ("Full monitoring platform", "Kafka, Elasticsearch and Kibana are a single-node local store for the demo, not a monitoring product"),
    ("Dynatrace or Grafana integration", "none"),
    ("Live production integration", "none: historical datasets and a lab container on this laptop"),
    ("Kubernetes or multi-cluster", "none: Docker Compose on one machine"),
    ("Anything touching shared infrastructure", "none: every port binds to 127.0.0.1"),
]


def load(path):
    return json.load(open(OUT / path, encoding="utf-8"))


def scenarios():
    lab = load("risk/Lab.json")["metrics"]
    logs, both = lab["logs_only"], lab["logs_plus_metrics"]
    fault = lambda m, k: f"{m['by_fault'][k]['warned']} of {m['by_fault'][k]['failures']}"
    lead = lambda k: f"{both['by_fault'][k]['median_lead_s']:.0f} s"
    bgl_risk, bgl = load("risk/BGL.json")["metrics"]["model"], load("log_agent/BGL.json")["evaluation"]
    corr = load("incidents_corr/metrics.json")
    shared = sum(len(i.get("agents", [])) > 1 for d in ("BGL", "OpenStack", "HDFS") for i in load(f"incidents_corr/{d}.json"))
    memory_error = lab["eta_errors"]["memory_leak"]["median_error_s"]
    row = lambda name, status, number, data, section: dict(name=name, status=status, number=number, data=data, section=section)
    return [
        row("Errors rising before a failure", "partial",
            f"lab, logs only: warned before {fault(logs, 'slow_dependency')} slow-dependency failures; "
            f"real BGL forecast is weak (precision {bgl_risk['precision']:.1%})",
            "lab container and real BGL", "risk"),
        row("CPU or memory rising before degradation", "covered",
            f"memory leak warned {fault(both, 'memory_leak')} (logs only {fault(logs, 'memory_leak')}), CPU overload "
            f"{fault(both, 'cpu_overload')}; memory-full guess off by {memory_error} s",
            "lab container, faults injected", "end-to-end"),
        row("Many services failing from one root cause", "covered",
            f"right root cause in {corr['root_cause_correct']} of {corr['incidents']} scripted incidents; {shared} incident(s) on "
            f"real logs seen by 2+ agents (no root-cause labels to score them)",
            "synthetic scenarios and real logs", "incidents"),
        row("Response-time spike before an outage", "covered",
            f"warned before {fault(both, 'slow_dependency')} outages, median {lead('slow_dependency')} ahead",
            "lab container, faults injected", "end-to-end"),
        row("Normal spikes versus real anomalies", "partial",
            f"real BGL: {bgl['normal_spike_windows']} volume spikes left quiet, {bgl['normal_spike_windows_with_real_alerts']} of "
            f"them held real alerts; lab: false alarm in {both['spike_runs_with_false_alarm']} harmless bursts",
            "real BGL and lab container", "anomalies"),
    ]


def datasets():
    out = []
    kind = dict(BGL="infrastructure (supercomputer)", HDFS="infrastructure (distributed file system)",
                OpenStack="cloud services, application and infrastructure")
    known = {}
    bgl = load("log_agent/BGL.json")["evaluation"]
    known["BGL"] = f"alert labels: {bgl['labelled_alert_bursts']} alert bursts"
    known["HDFS"] = f"block labels: {load('C_hdfs_lstm_metrics.json')['n_pos']:,} failed blocks in the full set (team model C)"
    known["OpenStack"] = "a recording with injected failures next to two normal recordings"
    for name in ("BGL", "HDFS", "OpenStack"):
        s = load(f"log_agent/{name}.json")
        sev = s["severity"]
        out.append(dict(
            name=name, kind=kind[name], lines=s["lines"], period=[t[:16] for t in s["time_range"]],
            components=len(s["services"]), warnings=sev.get("WARN", 0),
            errors=sum(n for k, n in sev.items() if k not in ("INFO", "WARN", "DEBUG")),
            metrics="none in this dataset", known_failures=known[name]))
    lab = load("risk/Lab.json")["metrics"]
    out.append(dict(name="Lab", kind="application (one small service)", metrics="real CPU, memory and response time",
                    known_failures=f"{lab['logs_plus_metrics']['failures']} injected failures in {lab['test_runs']} test runs"))
    return out


def build():
    return dict(scenarios=scenarios(), datasets=datasets(), scope=[dict(item=i, what=w) for i, w in SCOPE])


if __name__ == "__main__":
    report = build()
    json.dump(report, open(OUT / "coverage.json", "w", encoding="utf-8"), indent=1)
    for s in report["scenarios"]:
        print(f"{s['status']:8} {s['name']}: {s['number']}")
    for d in report["datasets"]:
        print(d)
