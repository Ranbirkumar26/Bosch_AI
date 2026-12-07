"""Instance -> raw line map for Agent A (Kalaki OpenStack). Needed so a session finding can be traced to original log lines.
Prereq (once, from anomaly-detection-log-datasets/):
    git clone https://github.com/ParisaKalaki/openstack-logs.git openstack_parisakalaki/openstack-logs
    python openstack_parse.py --data_dir openstack_parisakalaki --output_line True --sep_csv $'\\t'
AIT's `id` column is a running line counter over [abnormal files..., normal files...] in the order below, so
(file, line_no) is recovered from it. The map is VALIDATED against the sequences Agent A trained/tested on.
Output: outputs/session_lines_kalaki.parquet  (seq_id, pos, event_type, file, line_no, text); pos = 0-based index in the sequence.
"""
import numpy as np
import pandas as pd

from common import AIT, OUT, read_seq

D = AIT / "openstack_parisakalaki"
FILES = ["openstack-vm-destroy-immediately-after-create.log", "openstack-nova-dhcpoff.log",
         "openstack-nova-undefine-vm-after-create.log", "openstack-nova-normal-vm-create.log"]   # = openstack_parse.py order
n = [sum(1 for _ in open(D / "openstack-logs" / f, encoding="utf-8", errors="replace")) for f in FILES]
cum = np.cumsum([0] + n)

rows = []
with open(D / "parsed.csv", encoding="utf-8", errors="replace") as fh:
    next(fh)
    for l in fh:
        i, ev, sid, _, _, text = l.rstrip("\n").split("\t", 5)
        rows.append((sid, int(ev), int(i), text))
df = pd.DataFrame(rows, columns=["seq_id", "event_type", "cnt", "text"])
k = np.searchsorted(cum, df.cnt.values, side="left") - 1                 # which file (cnt is 1-based)
df["file"] = [FILES[x] for x in k]
df["line_no"] = df.cnt.values - cum[k]
df["pos"] = df.groupby("seq_id").cumcount()
df["text"] = df.text.str[:300]

# validation: same event sequence as the files Agent A uses, for every session
ref = {}
for s in ("train", "test_normal", "test_abnormal"):
    ref.update(read_seq(D / f"openstack_{s}"))
mine = df.groupby("seq_id").event_type.apply(list).to_dict()
common_ids = set(ref) & set(mine)
same = sum(ref[i] == mine[i] for i in common_ids)
print(f"A sessions {len(ref)}, mapped {len(mine)}, shared {len(common_ids)}, identical sequences {same}")
assert common_ids and same / len(common_ids) > 0.99, "line map does not reproduce A's sequences: do NOT use it"
# spot check: line_no really points at that text
f0 = df.sample(5, random_state=0)
for r in f0.itertuples():
    raw = open(D / "openstack-logs" / r.file, encoding="utf-8", errors="replace").readlines()[r.line_no - 1]
    assert r.text[:60] in raw, (r.file, r.line_no)
df[["seq_id", "pos", "event_type", "file", "line_no", "text"]].to_parquet(OUT / "session_lines_kalaki.parquet")
print("wrote", OUT / "session_lines_kalaki.parquet", len(df), "rows")
