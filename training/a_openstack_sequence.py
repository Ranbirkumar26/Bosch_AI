"""Agent A model: OpenStack session sequences. Usage (Colab or local, from training/):
    python a_openstack_sequence.py              # loghub version
    python a_openstack_sequence.py --kalaki     # Kalaki version (needs its `git clone`, see README)
"""
import argparse

from common import AIT, best_threshold, read_seq, report, split3
from seq_lstm import run

ap = argparse.ArgumentParser()
ap.add_argument("--kalaki", action="store_true")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hidden", type=int, default=64)
a = ap.parse_args()
d = "openstack_parisakalaki" if a.kalaki else "openstack_loghub"
name = "A_openstack_seq" + ("_kalaki" if a.kalaki else "") + (f"_h{a.hidden}" if a.hidden != 64 else "") + (f"_s{a.seed}" if a.seed else "")   # defaults = the main run
run(name, "openstack", [d], "openstack", epochs=a.epochs, seed=a.seed, hidden=a.hidden)

# Sanity baseline on the SAME split: how many adjacent event pairs never occur in normal training data. No model at all.
# If this matches the LSTM, the dataset is easy and the LSTM score says little. Always report both.
normal = {**read_seq(AIT / d / "openstack_train"), **read_seq(AIT / d / "openstack_test_normal")}
abnormal = read_seq(AIT / d / "openstack_test_abnormal")
seqs, sp = {**normal, **abnormal}, split3(normal, abnormal, a.seed)
seen = {p for i in sp["train"] for p in zip(seqs[i], seqs[i][1:])}
raw = lambda ids: [sum(p not in seen for p in zip(seqs[i], seqs[i][1:])) for i in ids]
thr = best_threshold([int(i in abnormal) for i in sp["val"]], raw(sp["val"]))
report(name.replace("A_openstack_seq", "A_baseline_unseen_pairs"), [int(i in abnormal) for i in sp["test"]], raw(sp["test"]), thr,
       dict(dataset="openstack", model="rule: unseen event pairs"))
