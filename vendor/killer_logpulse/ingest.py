"""Step 1 and 2 of Day 1: ingest raw OpenStack logs and turn them into a structured table.

Every row keeps an exact pointer back to the raw file and line number (the `ref` column),
so any finding downstream can be traced to the original evidence.
"""
import re
from pathlib import Path

import pandas as pd

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

# loghub OpenStack format: <Logrecord> <Date> <Time> <Pid> <Level> <Component> [<ADDR>] <Content>
LINE_RE = re.compile(
    r"^(?P<logrecord>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}\.\d+) "
    r"(?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>\S+) (?:\[(?P<addr>[^\]]*)\] )?(?P<content>.*)$"
)
REQ_RE = r"req-(" + UUID + r")"
INST_RE = r"\[instance: (" + UUID + r")\]"
API_INST_RE = r"/servers/(" + UUID + r")"

# Run roles: learn "healthy" from A, prove we raise no false alarms on unseen healthy B,
# validate detection on the run that contains the injected failures.
RUNS = {
    "openstack_normal1.log": ("healthy_A", "train"),
    "openstack_normal2.log": ("healthy_B", "holdout"),
    "openstack_abnormal.log": ("failure_run", "test"),
}


def load_labels(raw_dir) -> set:
    text = (Path(raw_dir) / "anomaly_labels.txt").read_text()
    return set(re.findall(UUID, text))


def load_openstack(raw_dir):
    """Parse the three OpenStack runs into one canonical, time ordered DataFrame."""
    rows, unparsed = [], []
    for fname, (run, role) in RUNS.items():
        with open(Path(raw_dir) / fname, errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                m = LINE_RE.match(line)
                if not m:
                    if line.strip():
                        unparsed.append({"run": run, "file": fname, "line_no": i, "raw": line[:300]})
                    continue
                d = m.groupdict()
                rows.append((run, role, fname, i, d["date"] + " " + d["time"], d["logrecord"],
                             int(d["pid"]), d["level"], d["component"], d["addr"] or "", d["content"]))
    df = pd.DataFrame(rows, columns=["run", "role", "file", "line_no", "ts", "logrecord", "pid",
                                     "level", "component", "addr", "content"])
    df["ts"] = pd.to_datetime(df["ts"])
    df["service"] = df["logrecord"].str.extract(r"^(nova-[a-z]+)", expand=False).fillna("unknown")
    df["request_id"] = df["addr"].str.extract(REQ_RE, expand=False)
    inst = df["content"].str.extract(INST_RE, expand=False)
    df["instance_id"] = inst.fillna(df["content"].str.extract(API_INST_RE, expand=False))
    df["ref"] = df["file"] + ":" + df["line_no"].astype(str)
    df = df.sort_values(["run", "ts", "file", "line_no"], kind="stable").reset_index(drop=True)
    df = df.drop(columns=["addr"])
    return df, pd.DataFrame(unparsed)
