"""SYNTHETIC BGL-format log generator, for smoke-testing the pipeline only.

It writes lines in the real BGL layout (same columns as BGL.log) with injected failure episodes:
  * ~70% of episodes have a 20-40 minute precursor (rising ERROR/WARNING + rare templates on that rack)
  * ~30% have no precursor (impossible to predict - realistic)
  * background FATAL noise that is NOT an alert, and load spikes (high volume, normal errors)
NEVER report metrics measured on this file as results: it only proves the code runs end to end.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

START = 1117838400  # 2005-06-03 22:40:00 UTC, like the real BGL start
LOCAL_OFFSET = -7 * 3600  # BGL string timestamps are local (UTC-7)

INFO_MSGS = [
    ("KERNEL", "instruction cache parity error corrected"),
    ("KERNEL", "generating core.{n}"),
    ("KERNEL", "{n} double-hummer alignment exceptions"),
    ("KERNEL", "CE sym {n}, at 0x{h}, mask 0x{h2}"),
    ("APP", "ciod: Message code {n} is not 51 or 57"),
    ("MMCS", "idoproxydb hit ASSERT condition: ASSERT expression=0 Source file={n}"),
]
NOISE_FATAL = [("APP", "ciod: failed to read message prefix on control stream (CioStream socket to 172.16.{a}.{b}:{n}")]
RARE = [("KERNEL", "torus receiver x+ input pipe error(s) (dcr 0x{h}) detected and corrected over {n} seconds"),
        ("KERNEL", "link training retry exceeded on port {n} node card degraded"),
        ("MMCS", "power module {n} reports thermal warning")]
ALERT_TAGS = [("KERNDTLB", "KERNEL", "data TLB error interrupt"),
              ("KERNSTOR", "KERNEL", "data storage interrupt"),
              ("APPSEV", "APP", "ciod: Error reading message prefix after LOGIN_MESSAGE on CioStream socket to 172.16.{a}.{b}:{n}")]


def _fmt(msg, rng):
    return msg.format(n=int(rng.integers(1, 99999)), h=f"{int(rng.integers(0, 2**28)):07x}",
                      h2=f"{int(rng.integers(0, 2**28)):07x}", a=int(rng.integers(0, 255)), b=int(rng.integers(0, 255)))


def _line(label, epoch, node, comp, level, msg):
    local = time.gmtime(epoch + LOCAL_OFFSET)
    micro = int(round((epoch % 1) * 1e6)) % 1_000_000
    return (f"{label} {int(epoch)} {time.strftime('%Y.%m.%d', local)} {node} "
            f"{time.strftime('%Y-%m-%d-%H.%M.%S', local)}.{micro:06d} {node} RAS {comp} {level} {msg}")


def generate(path, days=30, n_racks=16, n_episodes=60, seed=0):
    rng = np.random.default_rng(seed)
    end = START + days * 86400
    nodes = {r: [f"R{r:02d}-M{m}-N{n}-C:J{j:02d}-U{u:02d}" for m in (0, 1) for n in range(8)
                 for j in (2, 5, 12) for u in (1, 11)] for r in range(n_racks)}
    rows = []  # (epoch, line)

    def emit(label, t, rack, comp, level, msg):
        node = nodes[rack][int(rng.integers(len(nodes[rack])))]
        rows.append((t, _line(label, t, node, comp, level, _fmt(msg, rng))))

    for r in range(n_racks):  # background
        for kind, rate, level, pool in (("info", 6.0, "INFO", INFO_MSGS), ("warn", 0.4, "WARNING", INFO_MSGS),
                                        ("fatal", 0.3, "FATAL", NOISE_FATAL)):
            n = rng.poisson(rate * days * 24)
            for t in rng.uniform(START, end, n):
                comp, msg = pool[int(rng.integers(len(pool)))]
                emit("-", t, r, comp, level, msg)
    for _ in range(25):  # load spikes: lots of normal INFO lines
        r, t0 = int(rng.integers(n_racks)), rng.uniform(START + 86400, end - 3600)
        for t in rng.uniform(t0, t0 + 600, int(rng.integers(150, 400))):
            comp, msg = INFO_MSGS[int(rng.integers(len(INFO_MSGS)))]
            emit("-", t, r, comp, "INFO", msg)
    for _ in range(n_episodes):  # failure episodes
        r, s = int(rng.integers(n_racks)), rng.uniform(START + 2 * 86400, end - 7200)
        if rng.random() < 0.7:
            lead = rng.uniform(20, 40) * 60
            for t in rng.uniform(s - lead, s - 60, int(rng.integers(12, 40))):
                comp, msg = RARE[int(rng.integers(len(RARE)))]
                emit("-", t, r, comp, "ERROR" if rng.random() < 0.6 else "WARNING", msg)
        tag, comp, msg = ALERT_TAGS[int(rng.integers(len(ALERT_TAGS)))]
        for t in np.sort(rng.uniform(s, s + rng.uniform(300, 900), int(rng.integers(8, 60)))):
            emit(tag, t, r, comp, "FATAL", msg)

    rows.sort(key=lambda x: x[0])
    lines = [ln for _, ln in rows]
    for i in sorted(rng.choice(len(lines), size=max(3, len(lines) // 20000), replace=False), reverse=True):
        lines.insert(i, ["", "###corrupted###", "- 12ab not a bgl line"][int(rng.integers(3))])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic_bgl.log")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--racks", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=60)
    a = ap.parse_args()
    print(generate(a.out, a.days, a.racks, a.episodes), "lines written to", a.out)
