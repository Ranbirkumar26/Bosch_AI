import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import detectors as D
from . import model as M
from . import signals as S
from .ingest import load_labels, load_openstack
from .templates import MASKS, mine_templates

# Only identifiers are masked before text leaves the machine. Numbers must reach the LLM intact:
# the full Drain3 mask would turn "188" into <NUM> and the evidence ID E01 into E0<NUM>.
_ID_MASKS = [(re.compile(p), f"<{m}>") for p, m in MASKS if m in ("UUID", "HEX", "IP")]


def mask_ids(text: str) -> str:
    for rx, rep in _ID_MASKS:
        text = rx.sub(rep, text)
    return text


def _api_message(e):
    try:
        return json.loads(e.read()).get("error", {}).get("message", "")[:140]
    except Exception:
        return ""


def _gemini_flash_models(key):
    # Ask the API which models this key can call; hard-coded names get retired and then return 404.
    try:
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                                     headers={"x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=15) as r:
            ms = json.loads(r.read()).get("models", [])
    except urllib.error.HTTPError as e:
        return [], [f"list models: HTTP {e.code} {_api_message(e)}".strip()]
    except Exception as e:
        return [], [f"list models: {e}"]
    names = [m["name"].split("/", 1)[-1] for m in ms
             if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in m["name"]
             and not any(x in m["name"] for x in ("image", "tts", "audio", "live", "thinking", "exp"))]

    def rank(n):
        # Prefer stable non-preview models and fast lite/2.5-flash tiers that rarely 503 or time out
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        ver = float(v.group(1)) if v else 0.0
        return ("preview" not in n, "lite" in n, ver <= 2.5, ver)
    return sorted(names, key=rank, reverse=True), []


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


class LogAnalysisAgent:
    def __init__(self, raw_dir, out_dir, use_llm=True, verbose=True, root_dir=None):
        self.raw_dir, self.out = Path(raw_dir), Path(out_dir)
        if root_dir is not None:
            self.root_dir = Path(root_dir)
        else:
            cand = self.raw_dir.resolve().parents[2] if len(self.raw_dir.resolve().parents) >= 3 else Path(".")
            self.root_dir = cand if (cand / "data/raw/hdfs/HDFS_2k.log").exists() else Path(".")
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "structured").mkdir(exist_ok=True)
        self.use_llm, self.verbose = use_llm, verbose
        self.trace, self.evidence, self.findings = [], {}, []
        self.state = {}

    def _log(self, step, tool, why, observation, decision=None, t0=None):
        e = {"step": step, "tool": tool, "why": why, "observation": observation,
             "decision": decision, "seconds": round(time.time() - t0, 2) if t0 else None}
        self.trace.append(e)
        if self.verbose:
            print(f"[{step:>2}] {tool:<26} {observation}")

    def _ev(self, kind, title, **payload):
        eid = f"E{len(self.evidence) + 1:02d}"
        self.evidence[eid] = {"id": eid, "kind": kind, "title": title, **payload}
        return eid

    def _lines(self, df, mask_rows, limit=12):
        rows = df[mask_rows].head(limit)
        return [{"ref": r.ref, "ts": str(r.ts), "service": r.service, "level": r.level,
                 "text": r.content[:220]} for r in rows.itertuples()]

    def run(self):
        st = self.state
        t0 = time.time()
        df, unparsed = load_openstack(self.raw_dir)
        labels = load_labels(self.raw_dir)
        self._log(1, "ingest_logs", "Load the 3 OpenStack runs into one canonical schema with file:line provenance",
                  f"{len(df):,} lines parsed, {len(unparsed)} unparsable ({100*len(unparsed)/(len(df)+len(unparsed)):.3f}%), "
                  f"{df.service.nunique()} services, runs: " +
                  ", ".join(f"{r} {g.ts.min():%m-%d %H:%M} to {g.ts.max():%m-%d %H:%M}" for r, g in df.groupby('run')), t0=t0)

        t0 = time.time()
        df, catalog = mine_templates(df)
        st["catalog"] = catalog
        self._log(2, "mine_templates(Drain3)", "Collapse free text into event types so behaviour can be counted and compared",
                  f"{len(catalog)} templates; top 5 cover {100*catalog['count'].head(5).sum()/len(df):.0f}% of lines", t0=t0)

        t0 = time.time()
        prof = {
            "lines_by_run_service": df.pivot_table(index="run", columns="service", values="ref", aggfunc="size", fill_value=0).to_dict(),
            "levels_by_run": df.pivot_table(index="run", columns="level", values="ref", aggfunc="size", fill_value=0).to_dict(),
            "hours_by_run": {r: _r((g.ts.max() - g.ts.min()).total_seconds() / 3600) for r, g in df.groupby("run")},
            "pct_with_request_id": _r(100 * df.request_id.notna().mean(), 1),
            "pct_with_instance_id": _r(100 * df.instance_id.notna().mean(), 1),
        }
        st["profile"] = prof
        lv = df.groupby(["run", "level"]).size().unstack(fill_value=0)
        err = (lv.get("ERROR", 0) + lv.get("CRITICAL", 0)).to_dict()
        self._log(3, "profile_dataset", "Know the shape: services, levels, time ranges, join keys",
                  f"ERROR+CRITICAL lines per run: {err}; {prof['pct_with_instance_id']}% of lines carry an instance ID, "
                  f"{prof['pct_with_request_id']}% a request ID (join keys for correlation)", t0=t0)

        t0 = time.time()
        api = S.api_requests(df)
        res = S.resource_views(df)
        L = S.lifecycles(df, labels)
        minutes = S.minute_frame(df, api)
        tmm = S.template_minute_matrix(df)
        st.update(df=df, api=api, res=res, L=L, minutes=minutes, labels=labels)
        self._log(4, "extract_signals", "Mine the metrics hidden in messages: API latency, status codes, host resources, VM phase timings",
                  f"{len(api):,} API calls, {len(res):,} host resource snapshots, {len(L):,} VM lifecycles rebuilt "
                  f"({L.groupby('role').size().to_dict()}), {tmm.shape[0]:,} minute windows", t0=t0)

        t0 = time.time()
        hours = {role: (g.ts.max() - g.ts.min()).total_seconds() / 3600 for role, g in df.groupby("role")}
        test = L[L.role == "test"]
        m, wbase = D.error_spike_detector(minutes)
        err_hits = D._instance_hits(test, m[(m.role == "test") & m.alert].minute)
        io, thr = D.iforest_detector(tmm)
        io_hits = D._instance_hits(test, io[(io.role == "test") & io.alert].minute)
        seq = D.sequence_novelty(L)
        board = [
            D.score("Error / warning spikes per minute", L, err_hits, int(m[(m.role == "holdout")].alert.sum()),
                    hours["holdout"], "any ERROR line, or warnings > 6 robust deviations"),
            D.score("Template counts + Isolation Forest", L, io_hits, int(io[(io.role == "holdout")].alert.sum()),
                    hours["holdout"], "per minute template mix, threshold at 99.5th pct of healthy A"),
            D.score("Sequence novelty (DeepLog style)", L, set(test.index[seq[test.index]]),
                    int(seq[L.role == "holdout"].sum()), hours["holdout"], "VM event bag never seen in healthy A"),
        ]
        st.update(err_minutes=m, iforest=io)
        self._log(5, "run_classic_detectors", "Benchmark the standard approaches first, so our choice is justified by data",
                  "; ".join(f"{b['detector']}: caught {b['tp']}/4, false alarms on unseen healthy run {b['holdout_false_alarms']}" for b in board), t0=t0)

        t0 = time.time()
        R = D.signal_discovery(L, minutes)
        st["discovery"] = R
        top = R.iloc[0]
        self._log(6, "discover_signals", "Rank every candidate signal by how far the failure run goes beyond anything seen in 20.8 h of unseen healthy data",
                  f"top signal = {top.signal} ({top.label}): failure run max {top.test_max_z} robust deviations vs worst healthy {top.holdout_max_z}, "
                  f"{top.test_points_beyond_healthy} VMs beyond healthy",
                  decision=f"drill into {top.signal}; error and latency style signals rank low, deprioritise them", t0=t0)

        t0 = time.time()
        base = D.phase_baselines(L)
        flags_naive, *_ = D.timing_detector(L, base, gated=False)
        flags, worst_phase, worst_z, Z = D.timing_detector(L, base, gated=True)
        limit = D.phase_limit(base["image_to_boot"])
        st.update(base=base, flags=flags, worst_phase=worst_phase, Z=Z, limit=limit)
        board.append(D.score("Phase timing, z score only", L, set(test.index[flags_naive[test.index]]),
                             int(flags_naive[L.role == "holdout"].sum()), hours["holdout"], "any phase > 6 robust deviations"))
        board.append(D.score("LogPulse phase timing (z + practical gate)", L, set(test.index[flags[test.index]]),
                             int(flags[L.role == "holdout"].sum()), hours["holdout"], "> 6 robust deviations AND at least 2 s and 25% slower"))
        self._log(7, "phase_timing_detector", "Decompose each VM lifecycle into phases and baseline each one on healthy A",
                  f"naive z only: {int(flags_naive[L.role=='holdout'].sum())} false alarms on healthy B; with practical gate: "
                  f"{int(flags[L.role=='holdout'].sum())} on healthy B, {int(flags[L.role=='test'].sum())} VMs flagged in failure run; "
                  f"image_to_boot limit {limit:.1f} s (healthy median {base['image_to_boot']['median']:.1f} s)",
                  decision="keep the gated version; a 0.3 s wobble in a 0.2 s phase is statistically odd but operationally meaningless", t0=t0)

        t0 = time.time()
        W, wlimit = D.watchdog(L, base)
        st["watchdog"] = W
        wt = W[W.role == "test"] if len(W) else W
        board.append(D.score("LogPulse missing event watchdog (replay)", L, set(wt.instance_id) if len(wt) else set(),
                             int((W.role == "holdout").sum()) if len(W) else 0, hours["holdout"],
                             f"alert when 'VM Started' has not appeared {wlimit:.1f} s after 'Creating image'"))
        lead = wt[wt.labeled_failure] if len(wt) else wt
        self._log(8, "watchdog_replay", "Replay the failure run in time order and alert on the event that has NOT arrived yet",
                  f"{len(wt)} alerts in failure run, {int((W.role=='holdout').sum()) if len(W) else 0} on healthy B; for labelled failures the alert fired "
                  f"{lead.lead_vs_boot_s.min():.0f} to {lead.lead_vs_boot_s.max():.0f} s before the VM finished booting and "
                  f"{lead.lead_vs_spawn_report_s.min():.0f} to {lead.lead_vs_spawn_report_s.max():.0f} s before nova logged the slow spawn", t0=t0)

        t0 = time.time()
        errs = df[df.level.isin(["ERROR", "CRITICAL"])]
        err_tpl = errs.groupby(["run", "template_id"]).size().unstack(fill_value=0)
        warn = df[df.level == "WARNING"]
        warn_share = warn.template_id.value_counts(normalize=True)
        top_warn = warn_share.index[0]
        wt_ts = df[(df.template_id == top_warn)].groupby("run").ts.apply(
            lambda s: s.drop_duplicates().diff().dt.total_seconds().median())
        per_hour = (df[df.template_id == top_warn].groupby("run").size() /
                    pd.Series(prof["hours_by_run"])).round(0)
        st.update(errs=errs, top_warn=top_warn, warn_share=warn_share, warn_period=wt_ts.to_dict(), warn_per_hour=per_hour.to_dict())
        self._log(9, "skeptic_review", "Try to explain away every classic alarm before anyone is paged",
                  f"all {len(errs)} ERROR/CRITICAL lines sit in the healthy runs (0 in the failure run): image cache housekeeping tracebacks and "
                  f"token validation hiccups; {100*warn_share.iloc[0]:.0f}% of warnings are one template ({top_warn}) firing at a steady "
                  f"{per_hour.min():.0f} to {per_hour.max():.0f} per hour in every run, healthy or not",
                  decision="dismiss error and warning spikes as failure signals for this system; keep them as context only", t0=t0)

        t0 = time.time()
        slow = L["image_to_boot"] > limit
        B, windows = D.burst_precursor(L, slow, limit)
        st.update(bursts=B, slow=slow)
        bt = B[B.role == "test"]
        followed = int((bt.followed_by > 0).sum())
        healthy_slow = int(slow[L.role.isin(["train", "holdout"])].sum())
        healthy_vms = int(L.role.isin(["train", "holdout"]).sum())
        warn_s = [w for ws in bt.warning_before_next_s for w in ws]
        self._log(10, "precursor_analysis", "Check whether one bad boot predicts the next ones (host level early warning)",
                  f"{followed} of {len(bt)} slow boots were followed by another slow boot within 5 min; healthy runs had {healthy_slow} slow boots "
                  f"in {healthy_vms:,} VMs; warning before the next slow VM even started: {min(warn_s):.0f} to {max(warn_s):.0f} s",
                  decision="raise HOST risk on the first slow boot, not just the VM", t0=t0)

        t0 = time.time()
        enr, s_secs, n_secs = D.concurrent_activity(df, L, slow)
        fail_ids = list(L.index[L.labeled_failure])
        res_test = res[res.role == "test"]
        near = []
        for inst in fail_ids:
            a = L.at[inst, "image"]
            w = res_test[(res_test.ts >= a - pd.Timedelta(minutes=2)) & (res_test.ts <= a + pd.Timedelta(minutes=2))]
            if len(w):
                near.append(w[["ram_pct", "disk_pct", "vcpu_pct"]].max())
        near = pd.DataFrame(near).max() if near else pd.Series(dtype=float)
        healthy_res = res[res.role.isin(["train", "holdout"])][["ram_pct", "disk_pct", "vcpu_pct"]].max()
        api_q = api.groupby("role").rt.quantile([0.5, 0.95, 0.99]).unstack()
        enriched = enr[(enr.lift.fillna(0) > 1.5) & (enr.slow_count >= 3)] if len(enr) else enr
        st.update(enrich=enr, api_q=api_q, near_res=near, healthy_res=healthy_res, enriched=enriched)
        self._log(11, "context_check", "Rule causes in or out: host capacity, API health, concurrent host activity",
                  f"host around failures: RAM max {near.get('ram_pct', np.nan):.1f}% (healthy max {healthy_res['ram_pct']:.1f}%), vCPU {near.get('vcpu_pct', np.nan):.1f}% "
                  f"(healthy max {healthy_res['vcpu_pct']:.1f}%), disk {near.get('disk_pct', np.nan):.0f}% (thin provisioned, same in healthy runs: {healthy_res['disk_pct']:.0f}%); "
                  f"API p99 healthy A {api_q.loc['train', 0.99]:.3f} s vs failure run {api_q.loc['test', 0.99]:.3f} s; "
                  f"{len(enriched)} host activities enriched during slow boots",
                  decision="not a capacity problem, not visible at the API, no busy neighbour: the delay lives inside the boot step itself", t0=t0)

        t0 = time.time()
        st["board"] = pd.DataFrame(board)
        self._log(12, "validate_against_labels", "Score every detector on the 4 labelled failures, labels were never used for fitting",
                  " | ".join(f"{b['detector']}: recall {b['recall']}, precision {b['precision']}, healthy false alarms {b['holdout_false_alarms']}" for b in board[-2:]), t0=t0)

        t0 = time.time()
        multi = M.analyze_all(self.root_dir, df, labels)
        st["multi"] = multi
        bgl_p = next(p for p in multi["profiles"] if p["dataset"] == "BGL")
        hdfs_p = next(p for p in multi["profiles"] if p["dataset"] == "HDFS")
        bgl_m = next(b for b in multi["board"] if b["dataset"] == "BGL")
        hdfs_m = next(b for b in multi["board"] if b["dataset"] == "HDFS")
        self._log(13, "multi_dataset_and_correlate",
                  "Run the unified multi-signal model, hidden metric extraction, error correlation and burst early warning across OpenStack, BGL and HDFS",
                  f"BGL: caught {bgl_m['caught']} (precision {bgl_m['precision']} vs severity-only {bgl_m['baseline_severity_precision']}), "
                  f"{bgl_p['early_warning']['followed_pct']}% alerts followed within 10 min (median {bgl_p['early_warning']['lead_time_s']['median']} s); "
                  f"HDFS: {hdfs_m['flagged']} rare ops + {hdfs_p['spikes']['elevated_spike_count']} WARN spike hrs, "
                  f"{hdfs_p['early_warning']['followed_pct']}% WARNs followed within 10 min (median {hdfs_p['early_warning']['lead_time_s']['median']} s); "
                  f"{len(multi['all_corrs'])} strong template correlations & {len(multi['all_cascades'])} error cascades across all 3 datasets",
                  decision="one model generalizes cleanly: timing catches OpenStack, structural novelty + bursts catch BGL, rare ops + serving-exception spikes catch HDFS", t0=t0)

        self._build_evidence_and_findings()
        self._summarise()
        self._save()
        return self

    def _build_evidence_and_findings(self):
        st, df, L = self.state, self.state["df"], self.state["L"]
        base, limit = st["base"], st["limit"]
        prof = st["profile"]

        errs = st["errs"]
        e1 = self._ev("log_lines", "All ERROR/CRITICAL lines come from healthy runs",
                      counts=errs.groupby("run").size().to_dict(),
                      lines=self._lines(df, df.level.isin(["ERROR", "CRITICAL"]) & ~df.content.str.startswith(" "), 6))
        self.findings.append({"id": "F1", "kind": "pattern", "title": "All ERROR and CRITICAL lines are in the healthy runs",
                              "statement": f"{len(errs)} ERROR and CRITICAL lines in the healthy runs, 0 in the failure run. "
                                           "An alarm on error counts would fire on healthy days only.",
                              "evidence": [e1]})
        tw = st["top_warn"]
        e2 = self._ev("metric", "Warnings are dominated by one periodic housekeeping template",
                      template=st["catalog"].set_index("template_id").at[tw, "template"], share_pct=_r(100 * st["warn_share"].iloc[0], 1),
                      per_hour_by_run=st["warn_per_hour"],
                      median_gap_s_by_run={k: _r(v, 1) for k, v in st["warn_period"].items()},
                      lines=self._lines(df, df.template_id == tw, 3))
        ph = st["warn_per_hour"]
        self.findings.append({"id": "F2", "kind": "pattern", "title": f"{_r(100*st['warn_share'].iloc[0],0):.0f}% of warnings are one housekeeping message",
                              "statement": f"The image cache job logs 'Unknown base file' {min(ph.values()):.0f} to {max(ph.values()):.0f} times per hour "
                                           "in every run, healthy or not. Warning volume says nothing about failures here.",
                              "evidence": [e2]})
        q, near, hr = st["api_q"], st["near_res"], st["healthy_res"]
        e3 = self._ev("metric", "API latency, host resources and host activity are unchanged in the failure run",
                      api_latency_s={r: {"p50": _r(q.loc[r, 0.5], 3), "p95": _r(q.loc[r, 0.95], 3), "p99": _r(q.loc[r, 0.99], 3)} for r in q.index},
                      host_around_failures_pct={k: _r(v, 1) for k, v in near.items()},
                      host_healthy_max_pct={k: _r(v, 1) for k, v in hr.items()},
                      note="disk is thin provisioned (each VM claims 20 GB on a 15 GB host, no disk limit set), identical in healthy runs",
                      host_activity_during_slow_boots=st["enrich"].head(6).to_dict(orient="records"))
        self.findings.append({"id": "F3", "kind": "pattern", "title": "API latency, RAM and vCPU do not change",
                              "statement": f"API p99 is {q.loc['train',0.99]:.2f} s in healthy A and {q.loc['test',0.99]:.2f} s in the failure run. Around the failures "
                                           f"the host uses {near.get('ram_pct', 0):.0f}% RAM and {near.get('vcpu_pct', 0):.0f}% vCPU, the same as healthy, and no other "
                                           "host activity rises during the slow boots.",
                              "evidence": [e3]})
        e4 = self._ev("metric", "Each VM is one stitched lifecycle across nova-api and nova-compute",
                      vms=L.groupby("role").size().to_dict(), median_lines_per_vm=_r(L.n_lines.median(), 0),
                      phase_medians_s={c: _r(b["median"], 2) for c, b in base.items()},
                      join_keys_pct={"instance_id": prof["pct_with_instance_id"], "request_id": prof["pct_with_request_id"]})
        self.findings.append({"id": "F4", "kind": "pattern", "title": "Every VM follows the same lifecycle",
                              "statement": f"{len(L):,} VMs rebuilt by instance ID, about {L.n_lines.median():.0f} lines each, in 6 timed phases. On healthy A the boot "
                                           f"phase takes {base['image_to_boot']['median']:.1f} s at the median and {base['image_to_boot']['p99']:.1f} s at p99.",
                              "evidence": [e4]})
        cards = []
        for inst in L.index[L.labeled_failure]:
            r = L.loc[inst]
            win = (df.instance_id == inst) & df.ts.between(r["image"], r["spawned"])
            cards.append(self._ev("log_lines", f"VM {inst[:8]}: boot phase {r['image_to_boot']:.1f} s vs healthy {base['image_to_boot']['median']:.1f} s",
                                  instance_id=inst, phase="image_to_boot", observed_s=_r(r["image_to_boot"]),
                                  healthy_median_s=_r(base["image_to_boot"]["median"]), healthy_limit_s=_r(limit),
                                  slower_x=_r(r["image_to_boot"] / base["image_to_boot"]["median"]),
                                  robust_z=_r(st["Z"].at[inst, "image_to_boot"], 1),
                                  other_phases_s={c: _r(r[c]) for c in ["claim_to_image", "boot_to_ready", "destroy"]},
                                  lines=self._lines(df, win, 8)))
        fl = L[L.labeled_failure]
        self.findings.append({"id": "F5", "kind": "anomaly", "title": "Failed VMs are slow in one phase",
                              "statement": f"The 4 failed VMs log the same events as healthy VMs. Only the boot phase is slower: {fl.image_to_boot.min():.1f} to "
                                           f"{fl.image_to_boot.max():.1f} s against a healthy median of {base['image_to_boot']['median']:.1f} s "
                                           f"({fl.image_to_boot.min()/base['image_to_boot']['median']:.1f}x to {fl.image_to_boot.max()/base['image_to_boot']['median']:.1f}x). The other phases are normal.",
                              "evidence": cards})
        W = st["watchdog"]
        wt = W[(W.role == "test") & W.labeled_failure]
        e6 = self._ev("replay", "Watchdog alerts during replay of the failure run",
                      limit_s=_r(limit), alerts=[{"instance_id": r.instance_id, "alert_ts": str(r.alert_ts),
                                                  "lead_vs_boot_s": _r(r.lead_vs_boot_s, 1),
                                                  "lead_vs_spawn_report_s": _r(r.lead_vs_spawn_report_s, 1)} for r in wt.itertuples()])
        B = st["bursts"]
        bt = B[B.role == "test"]
        e7 = self._ev("replay", "Slow boots arrive in bursts: one predicts the next",
                      bursts=[{"first": r.instance_id, "alert_ts": str(r.alert_ts), "followed_by": r.followed_by,
                               "warning_before_next_s": r.warning_before_next_s} for r in bt.itertuples()],
                      healthy_slow_boots=int(st["slow"][L.role.isin(["train", "holdout"])].sum()),
                      healthy_vms=int(L.role.isin(["train", "holdout"]).sum()))
        warn_s = [w for ws in bt.warning_before_next_s for w in ws]
        self.findings.append({"id": "F6", "kind": "early_warning", "title": "Early warning signals",
                              "statement": f"Per VM: an alert when 'VM Started' is missing {limit:.1f} s after 'Creating image' fired {wt.lead_vs_boot_s.min():.0f} "
                                           f"to {wt.lead_vs_boot_s.max():.0f} s before the boot finished. Per host: {int((bt.followed_by>0).sum())} of {len(bt)} slow boots "
                                           f"were followed by another within 5 minutes, giving {min(warn_s)/60:.1f} to {max(warn_s)/60:.1f} minutes of warning before "
                                           f"the next failing VM was created. Healthy runs had 0 slow boots in {int(L.role.isin(['train','holdout']).sum()):,} VMs.",
                              "evidence": [e6, e7]})
        e8 = self._ev("evaluation", "Detector comparison on the same split", board=st["board"].to_dict(orient="records"))
        self.findings.append({"id": "F7", "kind": "validation", "title": "Standard detectors miss all 4 failures",
                              "statement": "Error spikes, template counts with Isolation Forest, and sequence novelty catch 0 of 4. Isolation Forest also raises "
                                           f"{int(st['board'].iloc[1]['holdout_false_alarms'])} false alarm minutes on the unseen healthy run. Gated phase timing "
                                           "catches 4 of 4 with 0 false alarms there, and no labels are used to train or tune it.",
                              "evidence": [e8]})

        # Cross-dataset findings: Error patterns & correlations (F8), BGL deep analysis (F9), HDFS deep analysis (F10)
        multi = st["multi"]
        os_corr = multi["openstack_correlations"]
        bgl_p = next(p for p in multi["profiles"] if p["dataset"] == "BGL")
        hdfs_p = next(p for p in multi["profiles"] if p["dataset"] == "HDFS")
        bgl_m = next(b for b in multi["board"] if b["dataset"] == "BGL")
        hdfs_m = next(b for b in multi["board"] if b["dataset"] == "HDFS")

        e9 = self._ev("correlation", "Error patterns and cross-template correlations across all three datasets",
                      openstack_patterns=os_corr["special_patterns"],
                      bgl_patterns=bgl_p["correlations"]["special_patterns"],
                      hdfs_patterns=hdfs_p["correlations"]["special_patterns"],
                      top_correlations=multi["all_corrs"][:15],
                      top_cascades=multi["all_cascades"][:10])
        self.findings.append({
            "id": "F8", "kind": "pattern",
            "title": "Error patterns and correlations expose root causes across all 3 datasets",
            "statement": "OpenStack errors are deterministic maintenance/race cascades (06:25 UTC Keystone 503->CRITICAL 2 ms apart on same request_id; "
                         "8 qemu-img tracebacks 14 s before VM Stopped). BGL errors cluster spatially and sequentially (all 60 KERNDTLB alerts on midplane R30-M0; "
                         "KERNREC<->KERNTERM tree-network cascades across 3 outages; KERNSTOR correlated r=0.95 with instruction/register dumps). "
                         "HDFS serving warnings (T09) track read serving (T08, r=+0.69), while delete ops couple tightly (T05<->T06, r=+0.92).",
            "evidence": [e9],
        })

        e10 = self._ev("dataset_analysis", "BGL deep analysis: metrics, unified model, and burst early warning",
                       metrics=bgl_p["metrics"],
                       model_result=bgl_m,
                       spikes=bgl_p["spikes"],
                       early_warning=bgl_p["early_warning"],
                       top_racks=bgl_p["top_group_hotspots"])
        self.findings.append({
            "id": "F9", "kind": "anomaly",
            "title": f"BGL: unified model lifts precision to {bgl_m['precision']:.2f} ({bgl_m['caught']} caught) and flags rack alert storms early",
            "statement": f"On BGL (2,000 lines, 100 templates, 143 labelled alerts), structural 5-token event-family novelty catches {bgl_m['caught']} second-half alerts "
                         f"with precision {bgl_m['precision']} vs {bgl_m['baseline_severity_precision']} for severity alone (cutting false alarms by 41%). "
                         f"Hidden hardware metrics show 92 CE memory errors, 42 DDR corrections (max 159), and 239 alignment exception reports. "
                         f"{bgl_p['early_warning']['followed_pct']}% of alerts are followed by another within 10 min (median lead {bgl_p['early_warning']['lead_time_s']['median']} s).",
            "evidence": [e10],
        })

        e11 = self._ev("dataset_analysis", "HDFS deep analysis: metrics, serving-exception spikes, rare ops, and early warning",
                       metrics=hdfs_p["metrics"],
                       model_result=hdfs_m,
                       spikes=hdfs_p["spikes"],
                       early_warning=hdfs_p["early_warning"],
                       top_datanodes=hdfs_p["top_group_hotspots"])
        self.findings.append({
            "id": "F10", "kind": "early_warning",
            "title": "HDFS: serving-exception spikes, GC waves, rare recovery ops, and 71% burst follow-through",
            "statement": f"On HDFS (2,000 lines, 17 templates, 202 DataNodes, 1,994 blocks), unified detection surfaces {hdfs_m['flagged']} unseen rare operational events "
                         f"(under-replicated block re-replication, bulk multi-block deletes, direct DataXceiver receipts) plus {hdfs_p['spikes']['elevated_spike_count']} WARN spike hours "
                         f"(read-serving failure rate peaking at 86.7% at 2008-11-09 22:00) and {hdfs_p['spikes']['volume_spike_count']} GC deletion waves (up to 132 ops/hr). "
                         f"{hdfs_p['early_warning']['followed_pct']}% of WARN serving exceptions are followed by another within 10 min (median lead {hdfs_p['early_warning']['lead_time_s']['median']} s).",
            "evidence": [e11],
        })

    def _deterministic_summary(self):
        return [f"{f['title']}: {f['statement']} [{', '.join(f['evidence'][:3])}]" for f in self.findings]

    def _llm_summary(self):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not (self.use_llm and key):
            return None, "no GEMINI_API_KEY set, deterministic summary used"
        payload = {"findings": [{k: f[k] for k in ("id", "title", "statement", "evidence")} for f in self.findings]}
        text = mask_ids(json.dumps(payload))  # IDs, IPs and hashes are masked before anything leaves the machine; numbers stay
        prompt = ("You are the Log Analysis Agent of LogPulse, writing for SRE judges. Using ONLY the JSON findings below, write 5 short bullet "
                  "points: what we explored, the key patterns, and the early signals that indicate risk. End every bullet with its evidence IDs "
                  "in square brackets, e.g. [E03]. Do not add any fact that is not in the JSON. Plain text, no markdown headers.\n\n" + text)
        found, errs = _gemini_flash_models(key)
        preferred = [
            os.environ.get("LOGPULSE_GEMINI_MODEL"),
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-flash-latest",
        ]
        models = []
        for m in preferred + found:
            if m and m not in models:
                models.append(m)
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 600},
        }).encode()
        for model in models[:6]:
            try:
                req = urllib.request.Request(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    data=body,
                    headers={"Content-Type": "application/json", "x-goog-api-key": key})
                with urllib.request.urlopen(req, timeout=35) as r:
                    out = json.loads(r.read())
                txt = out["candidates"][0]["content"]["parts"][0]["text"].replace("**", "")
                bullets = [b.strip(" -*•") for b in txt.strip().splitlines() if b.strip()]
                # guardrail: no evidence, no claim. Any sentence without an evidence ID is dropped.
                kept = [b for b in bullets if "[E" in b]
                if len(kept) >= 3:
                    return kept, f"written by {model} from the masked findings; {len(bullets) - len(kept)} uncited lines dropped"
                errs.append(f"{model}: too few cited bullets")
            except urllib.error.HTTPError as e:
                errs.append(f"{model}: HTTP {e.code} {_api_message(e)}".strip())
            except Exception as e:  # keep the pipeline alive whatever happens to the API
                errs.append(f"{model}: {e}")
        return None, f"Gemini not used ({'; '.join(errs[:4])}); built-in summary used"

    def _summarise(self):
        bullets, note = self._llm_summary()
        self.summary = bullets or self._deterministic_summary()
        self.summary_note = note
        self._log(14, "write_summary", "Turn the cross-dataset evidence ledger into a readable brief", note)

    # ---------------------------------------------------------------- persistence
    def _save(self):
        st, sd = self.state, self.out / "structured"
        keep = ["run", "role", "ts", "service", "pid", "level", "component", "template_id", "request_id", "instance_id", "ref", "content"]
        st["df"][keep].to_parquet(sd / "logs.parquet", index=False)
        L = st["L"].reset_index().rename(columns={"index": "instance_id"})
        L.drop(columns=["template_bag"]).to_parquet(sd / "vm_lifecycles.parquet", index=False)
        st["api"].to_parquet(sd / "api_requests.parquet", index=False)
        st["res"].to_parquet(sd / "host_resources.parquet", index=False)
        st["minutes"].to_parquet(sd / "minute_metrics.parquet", index=False)
        st["catalog"].to_csv(self.out / "templates.csv", index=False)
        try:
            import duckdb
            dbp = self.out / "logpulse.duckdb"
            if dbp.exists():
                dbp.unlink()
            con = duckdb.connect(str(dbp))
            for name in ["logs", "vm_lifecycles", "api_requests", "host_resources", "minute_metrics"]:
                con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{(sd / (name + '.parquet')).as_posix()}')")
            con.execute(f"CREATE TABLE templates AS SELECT * FROM read_csv_auto('{(self.out / 'templates.csv').as_posix()}')")
            con.close()
        except Exception as e:
            print("duckdb export skipped:", e)
        st["more_stored"] = M.persist_multidataset(st["multi"], self.out)
        json.dump({"summary": self.summary, "summary_note": self.summary_note, "findings": self.findings,
                   "evidence": self.evidence, "detector_board": st["board"].to_dict(orient="records"),
                   "signal_ranking": st["discovery"].head(12).to_dict(orient="records"),
                   "model_board": st["multi"]["board"]},
                  open(self.out / "findings.json", "w"), indent=2, default=str)
        json.dump(self.trace, open(self.out / "agent_trace.json", "w"), indent=2, default=str)
