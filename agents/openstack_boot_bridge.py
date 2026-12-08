"""OpenStack slow-boot bridge: runs Killerhunks' VM phase-timing detector and missing-event watchdog
(vendor/killer_logpulse, copied unchanged from github.com/Killerhunks/LogPulse) and writes Findings in the team contract.
    python agents/openstack_boot_bridge.py      # needs data/raw/openstack/openstack_{normal1,normal2,abnormal}.log + anomaly_labels.txt
Roles (theirs): normal1 = learn healthy timings, normal2 = unseen healthy run (false alarms), abnormal = failure run.
A VM is flagged when a lifecycle phase is > 6 robust deviations AND >= 2 s AND >= 25% slower than healthy.
Labels (anomaly_labels.txt) are read ONLY for the metrics file.
Writes outputs/F_openstack_boot_findings.jsonl and outputs/F_openstack_boot_metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from common import Finding, write_findings  # noqa: E402
from vendor.killer_logpulse import detectors as D  # noqa: E402
from vendor.killer_logpulse import signals as S  # noqa: E402
from vendor.killer_logpulse.ingest import load_labels, load_openstack  # noqa: E402
from vendor.killer_logpulse.templates import mine_templates  # noqa: E402

RAW, OUT, NAME = ROOT / "data" / "raw" / "openstack", ROOT / "outputs", "F_openstack_boot"


def main():
    df, _ = load_openstack(RAW)
    df, _ = mine_templates(df)
    labels = load_labels(RAW)
    L = S.lifecycles(df, labels)
    base = D.phase_baselines(L)
    flags, worst_phase, worst_z, _ = D.timing_detector(L, base, gated=True)
    W, wlimit = D.watchdog(L, base)
    lead = dict(zip(W["instance_id"], W["lead_vs_boot_s"])) if len(W) else {}
    text = dict(zip(df["ref"], df["content"]))
    normal = np.sort(worst_z[L.role == "train"].to_numpy())
    calib = lambda z: float(np.searchsorted(normal, z, side="right") / len(normal))

    findings = []
    for inst, r in L[flags & L.role.isin(["test", "holdout"])].iterrows():
        ph = worst_phase[inst]
        a, b = next((p[0], p[1]) for p in S.PHASES if p[2] == ph)
        note = (f"{S.PHASE_LABEL[ph]} took {r[ph]:.1f} s; healthy median {base[ph]['median']:.1f} s, "
                f"limit {D.phase_limit(base[ph]):.1f} s")
        if inst in lead:
            note += f"; watchdog warned {lead[inst]:.0f} s before the VM started"
        ev = [{"line": int(r[f"{m}_ref"].split(":")[1]), "text": f"{r[f'{m}_ref']}: {text.get(r[f'{m}_ref'], '')}"[:200],
               "note": note} for m in (a, b) if isinstance(r.get(f"{m}_ref"), str)]
        refs = [r[f"{m}_ref"] for m in (a, b) if isinstance(r.get(f"{m}_ref"), str)]
        findings.append(Finding(
            agent=NAME, dataset="openstack", level="session", unit_id=str(inst), score=calib(worst_z[inst]), is_anomaly=True,
            threshold=float(D.phase_limit(base[ph])), file=refs[0].split(":")[0] if refs else None,
            line_start=min(e["line"] for e in ev) if ev else None, line_end=max(e["line"] for e in ev) if ev else None,
            ts_start=str(r[a]), ts_end=str(r[b]), evidence=ev,
            model=f"phase timing + practical gate (Killerhunks), run {r['run']}"))
    write_findings(NAME, findings)

    test = L[L.role == "test"]
    from sklearn.metrics import average_precision_score
    y, s = test["labeled_failure"].astype(int).to_numpy(), worst_z[test.index].to_numpy()
    fl = flags[test.index].to_numpy()
    tp = int((fl & (y == 1)).sum())
    m = {"name": NAME, "dataset": "openstack", "level": "session", "n": int(len(y)), "n_pos": int(y.sum()),
         "pr_auc": float(average_precision_score(y, s)), "precision": tp / max(int(fl.sum()), 1), "recall": tp / max(int(y.sum()), 1),
         "flagged_failure_run": int(fl.sum()), "false_alarms_unseen_healthy_run": int(flags[L.role == "holdout"].sum()),
         "watchdog_limit_s": round(float(wlimit), 1),
         "note": "4 labelled failures only; gate (2 s, 25%) was set while checking the healthy hold-out run"}
    m["f1"] = 2 * m["precision"] * m["recall"] / max(m["precision"] + m["recall"], 1e-12)
    (OUT / f"{NAME}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"{len(findings)} slow-boot VMs; failure run: {tp} of {m['n_pos']} labelled caught, {m['flagged_failure_run']} flagged; "
          f"unseen healthy run false alarms: {m['false_alarms_unseen_healthy_run']}; PR-AUC {m['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
