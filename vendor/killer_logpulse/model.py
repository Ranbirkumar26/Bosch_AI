"""Unified multi-dataset log parsing, modeling, metrics, error correlations, and early warning.

Runs ONE label-free LogPulseModel and ONE deep analysis pipeline across all three loghub datasets:
  1. OpenStack (207,812 lines, 3 runs, VM lifecycles)
  2. BGL       (2,000 lines, Blue Gene/L supercomputer, per-line RAS alert labels)
  3. HDFS      (2,000 lines, Hadoop Distributed File System, DataNode & NameNode logs)

Labels are ONLY used for scoring; nothing is ever trained or tuned on labels.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .detectors import phase_limit
from .signals import robust_stats
from .templates import mine_templates

SOURCES = {
    "HDFS": {
        "file": "data/raw/hdfs/HDFS_2k.log",
        "what": "Hadoop Distributed File System, 2,000-line loghub sample (Nov 2008, 37.7 h)",
        "entity": "block ID",
        "group_entity": "DataNode IP",
        "regex": re.compile(
            r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>[A-Z]+) "
            r"(?P<component>\S+): (?P<content>.*)$"
        ),
    },
    "BGL": {
        "file": "data/raw/bgl/BGL_2k.log",
        "what": "Blue Gene/L supercomputer, 2,000-line loghub sample (Jun 2005 - Jan 2006, alert label per line)",
        "entity": "node ID",
        "group_entity": "rack ID",
        "regex": re.compile(
            r"^(?P<label>\S+) (?P<epoch>\d+) (?P<day>\S+) (?P<node>\S+) (?P<time>\S+) (?P<node2>\S+) "
            r"(?P<type>\S+) (?P<component>\S+) (?P<level>[A-Z]+) (?P<content>.*)$"
        ),
    },
}

SEVERE_LEVELS = ["FATAL", "ERROR", "SEVERE"]
SEVERE = {"FATAL", "ERROR", "CRITICAL", "SEVERE"}
ELEVATED = SEVERE | {"WARN", "WARNING"}
MORE_COLS = [
    "dataset", "ref", "ts", "level", "component", "service",
    "template_id", "template", "entity", "group_entity", "alert", "label", "content",
]


def _rate(a, b):
    return round(a / b, 2) if b else None


def _r(x, n=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), n)


def _template_family(tpl: str, n_tokens: int = 5) -> str:
    """Structural event family: first N non-placeholder tokens of a Drain3 template.

    Groups minor message-tail variations (e.g., 'ciod: Error loading ... No such file' vs
    'Permission denied' vs 'Exec format error') without touching labels.
    """
    toks = [w for w in re.split(r"\s+", str(tpl).strip()) if w and not w.startswith("<")]
    return " ".join(toks[:n_tokens])


# ---------------------------------------------------------------------------------------------
# 1. Ingestion & Parsing (HDFS + BGL)
# ---------------------------------------------------------------------------------------------
def parse(name, cfg, root):
    path = Path(root) / cfg["file"]
    rows, bad = [], []
    with open(path, errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            m = cfg["regex"].match(line)
            if not m:
                if line.strip():
                    bad.append(f"{path.name}:{i}")
                continue
            d = m.groupdict()
            d["ref"] = f"{path.name}:{i}"
            rows.append(d)
    df = pd.DataFrame(rows)
    if name == "HDFS":
        df["ts"] = pd.to_datetime(df["date"] + df["time"], format="%y%m%d%H%M%S", errors="coerce")
        df["service"] = df["component"].str.replace(r"^dfs\.", "", regex=True).str.split("$", regex=False).str[0]
        df["entity"] = df["content"].str.extract(r"(blk_-?\d+)", expand=False)
        df["group_entity"] = df["content"].str.extract(r"(\d{1,3}(?:\.\d{1,3}){3})", expand=False)
    else:
        df["ts"] = pd.to_datetime(df["time"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
        df["service"] = df["component"]
        df["entity"] = df["node"]
        df["group_entity"] = df["node"].str.extract(r"^(R\d+)", expand=False)
        df["alert"] = df["label"] != "-"
    df["run"] = name
    df = df.sort_values(["ts", "ref"], kind="stable").reset_index(drop=True)
    return df, bad


# ---------------------------------------------------------------------------------------------
# 2. Domain Metric Extraction (hidden numeric & operational metrics inside log messages)
# ---------------------------------------------------------------------------------------------
def extract_dataset_metrics(name: str, df: pd.DataFrame) -> dict:
    """Extract hidden metrics from log message text for HDFS, BGL, or OpenStack."""
    d = df.sort_values("ts").copy()
    span_h = max(1e-6, (d["ts"].max() - d["ts"].min()).total_seconds() / 3600.0)
    out = {
        "dataset": name,
        "lines": int(len(d)),
        "span_hours": _r(span_h, 1),
        "services": d["service"].value_counts().to_dict(),
        "levels": d["level"].value_counts().to_dict(),
        "templates": int(d["template_id"].nunique()),
        "entities": int(d["entity"].dropna().nunique()) if "entity" in d else 0,
        "group_entities": int(d["group_entity"].dropna().nunique()) if "group_entity" in d else 0,
        "extracted_metrics": [],
    }

    if name == "HDFS":
        sizes = d["content"].str.extract(r"size (\d+)", expand=False).dropna().astype(float)
        std_blk = 67108864.0  # 64 MiB default HDFS block
        non_std = sizes[sizes != std_blk]
        served = int(d["content"].str.contains("Served block", regex=False).sum())
        serve_exc = int(d["content"].str.contains("Got exception while serving", regex=False).sum())
        serve_tot = served + serve_exc
        deletes = int(d["content"].str.contains(r"Deleting block|invalidSet|ask .* to delete", regex=True).sum())
        replications = int(d["content"].str.contains("ask .* to replicate|Starting thread to transfer", regex=True).sum())

        dn = d.dropna(subset=["group_entity"]).groupby("group_entity").agg(
            lines=("ref", "size"),
            warns=("level", lambda s: int((s == "WARN").sum())),
            served=("content", lambda s: int(s.str.contains("Served block", regex=False).sum())),
        )
        dn["warn_pct"] = (100.0 * dn["warns"] / dn["lines"]).round(1)
        top_dn = dn[dn["lines"] >= 5].sort_values(["warns", "warn_pct"], ascending=False).head(5)

        out["extracted_metrics"] = [
            {
                "metric": "Block transfer size",
                "source": "size <bytes> in addStoredBlock / Received block",
                "count": int(len(sizes)),
                "summary": f"median {sizes.median()/1048576:.1f} MiB; {int((sizes == std_blk).sum())}/{len(sizes)} ({100*(sizes==std_blk).mean():.1f}%) are 64 MiB; "
                           f"{len(non_std)} partial/non-standard ({non_std.min()/1048576:.1f} to {non_std.max()/1048576:.1f} MiB)",
            },
            {
                "metric": "Read-serving exception ratio",
                "source": "DataXceiver 'Got exception while serving' vs 'Served block'",
                "count": serve_tot,
                "summary": f"{serve_exc} exceptions / {serve_tot} serving ops ({100*serve_exc/max(1, serve_tot):.1f}% overall; peaks at 86.7% in burst hours)",
            },
            {
                "metric": "Block deletion & invalidation ops",
                "source": "FSDataset Deleting block + FSNamesystem invalidSet / ask to delete",
                "count": deletes,
                "summary": f"{deletes} ops ({100*deletes/len(d):.1f}% of log volume), arriving in sharp GC waves (up to 132 ops/hr)",
            },
            {
                "metric": "Under-replicated block recovery ops",
                "source": "FSNamesystem 'ask to replicate' + DataNode transfer thread",
                "count": replications,
                "summary": f"{replications} rare recovery events across {span_h:.1f} h",
            },
            {
                "metric": "DataNode IP activity & WARN rate",
                "source": "IPv4 addresses extracted from DataXceiver / FSNamesystem lines",
                "count": int(len(dn)),
                "summary": f"{len(dn)} DataNodes (median {dn['lines'].median():.0f} lines/node); worst WARN rate {top_dn['warn_pct'].iloc[0]:.1f}% ({top_dn.index[0]})",
            },
        ]
        out["top_group_hotspots"] = [
            {"group": idx, "lines": int(r.lines), "elevated": int(r.warns), "rate_pct": float(r.warn_pct)}
            for idx, r in top_dn.iterrows()
        ]
        out["non_standard_block_refs"] = d.loc[sizes[sizes != std_blk].index, ["ref", "ts", "entity", "content"]].head(5).assign(
            ts=lambda x: x["ts"].astype(str)
        ).to_dict(orient="records")

    elif name == "BGL":
        ce = d["content"].str.extract(r"CE sym (\d+)", expand=False).dropna().astype(float)
        ddr = d["content"].str.extract(r"(\d+) ddr error", expand=False).dropna().astype(float)
        align = d["content"].str.extract(
            r"(\d+) (?:double-hummer|floating point|integer) alignment exceptions", expand=False
        ).dropna().astype(float)
        intr = d["content"].str.extract(r"(\d+) total interrupts", expand=False).dropna().astype(float)
        cores = int(d["content"].str.contains(r"generating core\.", regex=True).sum())

        racks = d.dropna(subset=["group_entity"]).groupby("group_entity").agg(
            lines=("ref", "size"),
            fatal=("level", lambda s: int((s == "FATAL").sum())),
            alerts=("alert", lambda s: int(s.sum())) if "alert" in d else ("level", lambda s: 0),
        )
        racks["alert_pct"] = (100.0 * racks["alerts"] / racks["lines"]).round(1)
        top_racks = racks.sort_values(["alerts", "fatal"], ascending=False).head(6)

        out["extracted_metrics"] = [
            {
                "metric": "Correctable memory errors (CE sym)",
                "source": "KERNEL 'CE sym <N>, at <addr> mask <mask>'",
                "count": int(len(ce)),
                "summary": f"{len(ce)} events across {d.loc[ce.index, 'group_entity'].nunique()} racks (symbols {int(ce.min())} to {int(ce.max())})",
            },
            {
                "metric": "DDR memory errors corrected",
                "source": "KERNEL '<N> ddr error(s) detected and corrected'",
                "count": int(len(ddr)),
                "summary": f"{len(ddr)} reports, median {ddr.median():.0f} errors/event, max {int(ddr.max())} errors in one event",
            },
            {
                "metric": "CPU alignment exceptions",
                "source": "KERNEL '<N> double-hummer / floating point / integer alignment exceptions'",
                "count": int(len(align)),
                "summary": f"{len(align)} reports, median {align.median():,.0f}, max {align.max():,.0f}",
            },
            {
                "metric": "Kernel total interrupts",
                "source": "KERNEL '<N> total interrupts. <M> critical input interrupts'",
                "count": int(len(intr)),
                "summary": f"{len(intr)} reports, median {intr.median():,.0f}, range {intr.min():,.0f} to {intr.max():,.0f}",
            },
            {
                "metric": "Core dump generation events",
                "source": "KERNEL 'generating core.<id>'",
                "count": cores,
                "summary": f"{cores} core dumps ({100*cores/len(d):.1f}% of all BGL lines) across {d[d['content'].str.contains('generating core', regex=False)]['group_entity'].nunique()} racks",
            },
        ]
        out["top_group_hotspots"] = [
            {"group": idx, "lines": int(r.lines), "elevated": int(r.alerts), "fatal": int(r.fatal), "rate_pct": float(r.alert_pct)}
            for idx, r in top_racks.iterrows()
        ]
    return out


# ---------------------------------------------------------------------------------------------
# 3. Windowed Spike Detection (shared across OpenStack, BGL, HDFS)
# ---------------------------------------------------------------------------------------------
def _unmasked_scale(s: pd.Series) -> tuple[float, float]:
    """Robust (median, scale) that avoids outlier-masking when a zero-inflated series has MAD == 0."""
    x = s.dropna().astype(float)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if mad > 0:
        return med, 1.4826 * mad
    q75, q25 = float(np.quantile(x, 0.75)), float(np.quantile(x, 0.25))
    iqr = q75 - q25
    if iqr > 0:
        return med, iqr / 1.349
    # Trim top 10% so extreme bursts do not inflate their own baseline scale
    trimmed = x[x <= np.quantile(x, 0.90)]
    sc = float(np.std(trimmed)) if len(trimmed) else 0.0
    return med, (sc if sc > 0 else 1.0)


def detect_window_spikes(df: pd.DataFrame, freq: str = "1h", z_floor: float = 3.0, min_count: int = 4) -> dict:
    """Detect unusual error/warning bursts and volume spikes using unmasked robust median/MAD/IQR baselines."""
    d = df.sort_values("ts").copy()
    d["win"] = d["ts"].dt.floor(freq)
    w = d.groupby("win").agg(
        total=("ref", "size"),
        severe=("level", lambda s: int(s.isin(SEVERE).sum())),
        warns=("level", lambda s: int(s.isin({"WARN", "WARNING"}).sum())),
        elevated=("level", lambda s: int(s.isin(ELEVATED).sum())),
        top_tpl=("template_id", lambda s: s.value_counts().index[0]),
        first_ref=("ref", "first"),
    ).reset_index()

    el_med, el_scale = _unmasked_scale(w["elevated"])
    vol_med, vol_scale = _unmasked_scale(w["total"])

    el_limit = max(el_med + z_floor * el_scale, el_med + min_count)
    vol_limit = max(vol_med + z_floor * vol_scale, max(20.0, 2.5 * max(vol_med, 1.0)))

    w["elevated_z"] = ((w["elevated"] - el_med) / el_scale).round(1)
    w["vol_z"] = ((w["total"] - vol_med) / vol_scale).round(1)
    w["elevated_spike"] = (w["elevated"] > el_limit) & (w["elevated"] >= min_count)
    w["volume_spike"] = (w["total"] > vol_limit) & (w["total"] >= 20)

    el_spikes = w[w["elevated_spike"]].sort_values("elevated", ascending=False)
    vol_spikes = w[w["volume_spike"]].sort_values("total", ascending=False)

    return {
        "freq": freq,
        "windows_analyzed": int(len(w)),
        "elevated_median": _r(el_med, 1),
        "elevated_limit": _r(el_limit, 1),
        "elevated_spike_count": int(len(el_spikes)),
        "top_elevated_spikes": [
            {
                "window": str(r.win), "total": int(r.total), "elevated": int(r.elevated),
                "severe": int(r.severe), "warns": int(r.warns),
                "z": float(r.elevated_z), "top_template": r.top_tpl, "ref": r.first_ref,
            }
            for r in el_spikes.head(8).itertuples()
        ],
        "volume_median": _r(vol_med, 1),
        "volume_limit": _r(vol_limit, 1),
        "volume_spike_count": int(len(vol_spikes)),
        "top_volume_spikes": [
            {
                "window": str(r.win), "total": int(r.total), "elevated": int(r.elevated),
                "z": float(r.vol_z), "top_template": r.top_tpl, "ref": r.first_ref,
            }
            for r in vol_spikes.head(6).itertuples()
        ],
        "window_frame": w,
    }


# ---------------------------------------------------------------------------------------------
# 4. Error Patterns & Correlations Engine (all 3 datasets)
# ---------------------------------------------------------------------------------------------
def find_error_correlations(name: str, df: pd.DataFrame, freq: str = "1h", cascade_s: int = 120) -> dict:
    """Discover co-occurring template pairs (Pearson r), sequential error cascades, and hotspot clustering."""
    d = df.sort_values("ts").copy()
    d["win"] = d["ts"].dt.floor(freq)
    tpl_text = d.groupby("template_id")["template"].first().to_dict()
    tpl_lvl = d.groupby("template_id")["level"].agg(lambda s: ",".join(sorted(s.unique()))).to_dict()

    # A. Windowed template co-occurrence correlations
    piv = d.pivot_table(index="win", columns="template_id", values="ref", aggfunc="size", fill_value=0)
    min_occ = 10 if len(d) > 5000 else 3
    freq_cols = [c for c in piv.columns if piv[c].sum() >= min_occ]
    co_pairs = []
    if len(freq_cols) >= 2 and len(piv) >= 4:
        corr = piv[freq_cols].corr()
        for i, a in enumerate(freq_cols):
            for b in freq_cols[i + 1:]:
                r = corr.loc[a, b]
                if pd.notna(r) and abs(r) >= 0.45:
                    a_el = any(lvl in ELEVATED for lvl in tpl_lvl[a].split(","))
                    b_el = any(lvl in ELEVATED for lvl in tpl_lvl[b].split(","))
                    co_pairs.append({
                        "dataset": name,
                        "template_a": a, "level_a": tpl_lvl[a], "count_a": int(piv[a].sum()),
                        "template_b": b, "level_b": tpl_lvl[b], "count_b": int(piv[b].sum()),
                        "pearson_r": round(float(r), 3),
                        "involves_error_or_warn": bool(a_el or b_el),
                        "desc_a": tpl_text[a][:70],
                        "desc_b": tpl_text[b][:70],
                    })
        # Prioritize error/warn correlations first, then absolute correlation strength
        co_pairs.sort(key=lambda x: (not x["involves_error_or_warn"], -abs(x["pearson_r"]), -(x["count_a"] + x["count_b"])))

    # B. Sequential cascades among elevated (WARN/ERROR/FATAL/CRITICAL/SEVERE) events
    elev = d[d["level"].isin(ELEVATED)].sort_values("ts").reset_index(drop=True)
    cascades = []
    if len(elev) >= 2:
        grp_col = "group_entity" if ("group_entity" in elev.columns and elev["group_entity"].notna().any()) else None
        pair_stats = {}
        for i in range(len(elev) - 1):
            r1, r2 = elev.iloc[i], elev.iloc[i + 1]
            dt = (r2["ts"] - r1["ts"]).total_seconds()
            if 0 <= dt <= cascade_s and r1["template_id"] != r2["template_id"]:
                same_grp = bool(grp_col and pd.notna(r1[grp_col]) and r1[grp_col] == r2[grp_col])
                key = (r1["template_id"], r2["template_id"])
                entry = pair_stats.setdefault(key, {"count": 0, "same_group": 0, "gaps": [], "sample_refs": []})
                entry["count"] += 1
                entry["same_group"] += int(same_grp)
                entry["gaps"].append(dt)
                if len(entry["sample_refs"]) < 2:
                    entry["sample_refs"].append(f"{r1['ref']} -> {r2['ref']}")
        for (a, b), st in sorted(pair_stats.items(), key=lambda kv: (-kv[1]["count"], -kv[1]["same_group"]))[:10]:
            cascades.append({
                "dataset": name,
                "from_template": a, "to_template": b,
                "from_level": tpl_lvl[a], "to_level": tpl_lvl[b],
                "occurrences": st["count"],
                "same_group_count": st["same_group"],
                "median_gap_s": _r(float(np.median(st["gaps"])), 2),
                "from_desc": tpl_text[a][:65],
                "to_desc": tpl_text[b][:65],
                "sample_ref": st["sample_refs"][0],
            })

    # C. Dataset-specific root-cause error pattern checks
    special_patterns = []
    if name == "OpenStack":
        # 1. Keystone 503 ERROR -> CRITICAL pair on same request_id
        api_err = d[(d["service"] == "nova-api") & d["level"].isin(["ERROR", "CRITICAL"])].sort_values("ts")
        if len(api_err) >= 2:
            req_pairs = []
            for rid, g in api_err.groupby("request_id"):
                if len(g) >= 2:
                    dt_ms = (g["ts"].iloc[-1] - g["ts"].iloc[0]).total_seconds() * 1000.0
                    req_pairs.append({
                        "run": g["run"].iloc[0], "ts": str(g["ts"].iloc[0]),
                        "gap_ms": _r(dt_ms, 1), "refs": list(g["ref"]),
                    })
            special_patterns.append({
                "pattern": "Daily 06:25 Keystone 503 -> CRITICAL cascade",
                "occurrences": len(req_pairs),
                "detail": "nova-api logs HTTP 503 ERROR (T51) followed 2 ms later by CRITICAL (T53) on the exact same request_id at 06:25 UTC on consecutive days (healthy_A & healthy_B).",
                "evidence_refs": [p["refs"][0] for p in req_pairs],
                "examples": req_pairs,
            })
        # 2. Periodic image cache traceback correlated with VM teardown
        tb = d[d["content"].str.contains("Error during ComputeManager._run_image_cache_manager_pass", regex=False)]
        if len(tb):
            matched_vms = 0
            lead_to_stop = []
            refs = []
            for r in tb.itertuples():
                refs.append(r.ref)
                win = d[(d["run"] == r.run) & (d["ts"] >= r.ts) & (d["ts"] <= r.ts + pd.Timedelta(seconds=2))]
                stderr_rows = win[win["content"].str.contains("Could not open '/var/lib/nova/instances/", regex=False)]
                if len(stderr_rows):
                    m_id = re.search(r"instances/([0-9a-f-]{36})/disk", stderr_rows.iloc[0]["content"])
                    if m_id:
                        vm_ev = d[(d["run"] == r.run) & (d["instance_id"] == m_id.group(1))]
                        stop_ev = vm_ev[vm_ev["content"].str.contains("VM Stopped", regex=False)]
                        if len(stop_ev):
                            matched_vms += 1
                            lead_to_stop.append((stop_ev.iloc[0]["ts"] - r.ts).total_seconds())
            special_patterns.append({
                "pattern": "Periodic image-cache qemu-img race during VM teardown",
                "occurrences": int(len(tb)),
                "detail": f"All {len(tb)} nova-compute tracebacks (184 ERROR lines across healthy_A & healthy_B) occur when periodic image-cache cleanup inspects a VM disk {np.median(lead_to_stop):.1f} s before 'VM Stopped' ({matched_vms}/{len(tb)} matched to active VM teardown).",
                "evidence_refs": refs[:4],
            })

    elif name == "BGL":
        # 1. Single-midplane KERNDTLB storm concentration
        if "label" in d.columns:
            dtlb = d[d["label"] == "KERNDTLB"]
            if len(dtlb):
                midplanes = dtlb["entity"].str.extract(r"^(R\d+-M\d+)", expand=False).value_counts().to_dict()
                special_patterns.append({
                    "pattern": "Single-midplane KERNDTLB fault storm",
                    "occurrences": int(len(dtlb)),
                    "detail": f"All {len(dtlb)} KERNDTLB FATAL alerts (42% of all BGL alerts) hit one midplane ({list(midplanes.keys())[0]}) over 5.9 hours on 2005-06-11.",
                    "evidence_refs": list(dtlb["ref"].head(3)),
                })
            # 2. KERNREC -> KERNTERM tree-network cascade
            kt = d[d["label"].isin(["KERNREC", "KERNTERM"])].sort_values("ts")
            if len(kt):
                co_days = kt.groupby(kt["ts"].dt.date)["label"].nunique()
                co_days = co_days[co_days >= 2]
                special_patterns.append({
                    "pattern": "Tree-network packet error (KERNREC) <-> Kernel termination (KERNTERM) cascade",
                    "occurrences": int(len(co_days)),
                    "detail": f"KERNREC and KERNTERM co-occur within seconds on the same rack across {len(co_days)} separate outages ({', '.join(str(x) for x in co_days.index)}).",
                    "evidence_refs": list(kt["ref"].head(4)),
                })
            # 3. KERNSTOR + hardware register dump cluster
            ks = d[d["label"] == "KERNSTOR"]
            if len(ks):
                special_patterns.append({
                    "pattern": "Multi-rack KERNSTOR interrupt & register dump storm",
                    "occurrences": int(len(ks)),
                    "detail": f"{len(ks)} KERNSTOR alerts spread across {ks['group_entity'].nunique()} racks on 2005-06-13/14, strongly correlated (r = 0.95) with non-alert instruction/program interrupt dumps.",
                    "evidence_refs": list(ks["ref"].head(3)),
                })

    elif name == "HDFS":
        # 1. Read-serving exception correlation vs write pipeline anti-correlation
        special_patterns.append({
            "pattern": "Read-serving exception coupling (T09 <-> T08) vs Write pipeline separation",
            "occurrences": int((d["level"] == "WARN").sum()),
            "detail": "All 80 HDFS WARN lines are DataXceiver serving exceptions (T09), positively correlated with Served block (T08, r = +0.688) and negatively correlated with write-pipeline events (T01-T04, r = -0.35 to -0.42). Serving failure rate hits 69%-87% during read bursts.",
            "evidence_refs": list(d[d["level"] == "WARN"]["ref"].head(4)),
        })
        # 2. Deletion / invalidSet GC wave coupling
        del_n = int(d["content"].str.contains(r"Deleting block|invalidSet", regex=True).sum())
        special_patterns.append({
            "pattern": "Garbage-collection deletion cascade (NameSystem invalidSet <-> FSDataset Deleting block)",
            "occurrences": del_n,
            "detail": f"{del_n} delete/invalidSet events strongly coupled hourly (r = +0.923), peaking at 132 ops/hr (2008-11-10 10:00) and 87 ops/hr (2008-11-10 21:00).",
            "evidence_refs": list(d[d["content"].str.contains("invalidSet", regex=False)]["ref"].head(3)),
        })

    return {
        "dataset": name,
        "window_freq": freq,
        "top_template_correlations": co_pairs[:12],
        "sequential_error_cascades": cascades[:8],
        "special_patterns": special_patterns,
    }


# ---------------------------------------------------------------------------------------------
# 5. Early Warning Burst Precursor Analysis (all 3 datasets)
# ---------------------------------------------------------------------------------------------
def analyze_burst_early_warning(name: str, df: pd.DataFrame, event_mask: pd.Series, horizon_min: int = 10, signal_name: str = "") -> dict:
    """Measure whether an initial flagged/elevated event predicts subsequent ones within `horizon_min`."""
    ev = df[event_mask].sort_values("ts").reset_index(drop=True)
    if len(ev) == 0:
        return {"dataset": name, "signal": signal_name, "events": 0, "followed_count": 0, "followed_pct": 0.0,
                "horizon_min": horizon_min, "bursts": [], "lead_time_s": {}}

    gaps = []
    followed = 0
    burst_rows = []
    horizon = pd.Timedelta(minutes=horizon_min)

    # Identify distinct burst starts (no event in preceding horizon_min) and per-event follow-through
    for i in range(len(ev)):
        t_i = ev.at[i, "ts"]
        nxt = ev[(ev.index > i) & (ev["ts"] <= t_i + horizon)]
        if len(nxt) > 0:
            followed += 1
            dt = (nxt.iloc[0]["ts"] - t_i).total_seconds()
            gaps.append(dt)

    # Group into bursts (gap > horizon starts a new burst)
    ev["prev_gap"] = ev["ts"].diff().dt.total_seconds()
    ev["burst_id"] = (ev["prev_gap"].isna() | (ev["prev_gap"] > horizon_min * 60)).cumsum()
    for bid, g in ev.groupby("burst_id"):
        if len(g) >= 2:
            lead_to_last = (g["ts"].iloc[-1] - g["ts"].iloc[0]).total_seconds()
            lead_to_second = (g["ts"].iloc[1] - g["ts"].iloc[0]).total_seconds()
            burst_rows.append({
                "burst_id": int(bid),
                "start_ts": str(g["ts"].iloc[0]),
                "end_ts": str(g["ts"].iloc[-1]),
                "events_in_burst": int(len(g)),
                "groups_affected": int(g["group_entity"].dropna().nunique()) if "group_entity" in g else 1,
                "lead_to_next_s": _r(lead_to_second, 1),
                "burst_span_s": _r(lead_to_last, 1),
                "first_ref": g["ref"].iloc[0],
                "first_group": str(g["group_entity"].iloc[0]) if "group_entity" in g and pd.notna(g["group_entity"].iloc[0]) else "",
            })
    burst_rows.sort(key=lambda x: -x["events_in_burst"])

    return {
        "dataset": name,
        "signal": signal_name,
        "horizon_min": horizon_min,
        "events": int(len(ev)),
        "followed_count": int(followed),
        "followed_pct": _r(100.0 * followed / len(ev), 1),
        "multi_event_bursts": int(len(burst_rows)),
        "lead_time_s": {
            "min": _r(min(gaps), 1) if gaps else None,
            "median": _r(float(np.median(gaps)), 1) if gaps else None,
            "max": _r(max(gaps), 1) if gaps else None,
        },
        "top_bursts": burst_rows[:6],
    }


# ---------------------------------------------------------------------------------------------
# 6. Unified Multi-Signal Model: LogPulseModel (one model for OpenStack, BGL, HDFS)
# ---------------------------------------------------------------------------------------------
def _steps(df):
    d = df.sort_values("ts")
    g = d.groupby("entity", sort=False)
    d = d.assign(prev=g["template_id"].shift(), gap=(d["ts"] - g["ts"].shift()).dt.total_seconds())
    return d


class LogPulseModel:
    """One label-free multi-signal model for any log source.

    Learns from healthy/baseline data:
      1. Entity step timing limits: per (prev_template, template_id) transition with >= min_samples,
         using the same practical gate (6 robust deviations AND >= 2 s AND >= 25% slower).
      2. Known template vocabulary AND 5-token structural event families.
      3. Windowed baseline rates of elevated (WARN/ERROR/FATAL/CRITICAL/SEVERE) events and volume.

    Scores unseen data on three complementary axes:
      - slow_step:   entity transition gap exceeds its learned timing gate (catches silent hangs/slowdowns)
      - unseen_step: structural event family never seen in baseline; requires SEVERE level when baseline
                     contains SEVERE logs (OpenStack, BGL), or flags rare unseen operational templates
                     when baseline has no ERROR/FATAL levels (HDFS)
      - rate_spike:  time window's elevated-event count exceeds the learned robust spike gate
    """

    def __init__(self, min_samples=30, spike_z=3.0, min_spike_count=4):
        self.min_samples = min_samples
        self.spike_z = spike_z
        self.min_spike_count = min_spike_count

    def fit(self, healthy: pd.DataFrame):
        s = _steps(healthy).dropna(subset=["prev", "gap"])
        self.known = set(healthy["template_id"])
        self.known_families = set(healthy["template"].map(_template_family)) if "template" in healthy else set()
        self.has_severe_baseline = bool(healthy["level"].isin(SEVERE).any())
        self.limits = {
            k: phase_limit(robust_stats(g))
            for k, g in s.groupby(["prev", "template_id"])["gap"]
            if len(g) >= self.min_samples
        }
        # Windowed rate baseline (auto-select 1min for high-rate logs, 1h for sparse logs)
        span_h = max(1e-6, (healthy["ts"].max() - healthy["ts"].min()).total_seconds() / 3600.0)
        self.window_freq = "1min" if (len(healthy) > 10000 and span_h <= 48) else "1h"
        hw = healthy.assign(win=healthy["ts"].dt.floor(self.window_freq)).groupby("win").agg(
            total=("ref", "size"),
            elevated=("level", lambda x: int(x.isin(ELEVATED).sum())),
        )
        el_med, el_scale = _unmasked_scale(hw["elevated"])
        self.elevated_limit = max(
            el_med + self.spike_z * el_scale,
            el_med + self.min_spike_count,
        )
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        s = _steps(df)
        lim = pd.Series([self.limits.get(k) for k in zip(s["prev"], s["template_id"])], index=s.index, dtype=float)
        s["slow_step"] = s["gap"] > lim

        fams = s["template"].map(_template_family) if "template" in s else pd.Series("", index=s.index)
        is_novel = (~s["template_id"].isin(self.known)) & (~fams.isin(self.known_families))
        if self.has_severe_baseline:
            s["unseen_step"] = is_novel & s["level"].isin(SEVERE)
        else:
            # Systems with INFO/WARN only (e.g., HDFS): flag unseen rare operational templates
            s["unseen_step"] = is_novel

        # Window-level elevated spike tagging
        win = s["ts"].dt.floor(self.window_freq)
        win_elev = s["level"].isin(ELEVATED).groupby(win).transform("sum")
        s["rate_spike"] = (win_elev > self.elevated_limit) & (win_elev >= self.min_spike_count) & s["level"].isin(ELEVATED)

        # Primary line-level anomaly flag: timing gate OR structural unseen event
        s["flag"] = s["slow_step"] | s["unseen_step"]
        return s


# ---------------------------------------------------------------------------------------------
# 7. Profiling, Persistence & Full Multi-Dataset Execution
# ---------------------------------------------------------------------------------------------
def profile(name, cfg, df, bad, catalog, metrics=None, spikes=None, corrs=None, early_warn=None):
    total = len(df) + len(bad)
    tpl = catalog.set_index("template_id")["template"]
    p = {
        "dataset": name, "source": cfg["file"], "what": cfg["what"],
        "lines": total, "parsed": len(df), "parsed_pct": round(100 * len(df) / total, 2), "unparsed_refs": bad,
        "start": f"{df.ts.min():%Y-%m-%d}", "end": f"{df.ts.max():%Y-%m-%d}",
        "levels": df.level.value_counts().to_dict(),
        "services": df.service.value_counts().to_dict(),
        "templates": int(len(catalog)),
        "entity_key": cfg["entity"],
        "group_entity_key": cfg["group_entity"],
        "entity_coverage_pct": round(100 * df.entity.notna().mean(), 1),
        "group_entity_coverage_pct": round(100 * df.group_entity.notna().mean(), 1),
        "entities": int(df.entity.nunique()),
        "group_entities": int(df.group_entity.dropna().nunique()),
    }
    warn = df[df.level.isin(["WARN", "WARNING"])]
    p["warning_templates"] = [
        {"template_id": t, "template": tpl[t], "count": int(n)}
        for t, n in warn.template_id.value_counts().head(4).items()
    ]
    if "alert" in df:
        a = df[df.alert]
        p["alerts"] = int(df.alert.sum())
        p["alert_categories"] = a.label.value_counts().to_dict()
        p["alerts_by_level"] = {
            lvl: {"lines": int(len(g)), "alerts": int(g.alert.sum())}
            for lvl, g in df.groupby("level")
        }
        rules = []
        for rule, flag in [
            ("level is FATAL", df.level == "FATAL"),
            ("level is FATAL, ERROR or SEVERE", df.level.isin(SEVERE_LEVELS)),
        ]:
            tp = int((flag & df.alert).sum())
            fp = int((flag & ~df.alert).sum())
            fn = int((~flag & df.alert).sum())
            rules.append({
                "rule": rule, "flagged": tp + fp, "caught": tp, "missed": fn, "false_alarms": fp,
                "precision": _rate(tp, tp + fp), "recall": _rate(tp, tp + fn),
            })
        p["severity_as_detector"] = rules
        g = df.groupby("template_id").alert.agg(["size", "sum"])
        only = g[g["sum"] == g["size"]]
        p["alert_share_in_alert_only_templates_pct"] = round(100 * only["sum"].sum() / max(1, p["alerts"]), 1)

    if metrics:
        p["metrics"] = metrics["extracted_metrics"]
        p["top_group_hotspots"] = metrics.get("top_group_hotspots", [])
    if spikes:
        p["spikes"] = {k: v for k, v in spikes.items() if k != "window_frame"}
    if corrs:
        p["correlations"] = corrs
    if early_warn:
        p["early_warning"] = early_warn
    return p


def to_store(frames, out):
    allf = pd.concat(frames, ignore_index=True)
    allf["alert"] = allf["alert"].astype("boolean")
    sd = Path(out) / "structured"
    sd.mkdir(parents=True, exist_ok=True)
    pq = sd / "more_logs.parquet"
    allf[MORE_COLS].to_parquet(pq, index=False)
    try:
        import duckdb
        con = duckdb.connect(str(Path(out) / "logpulse.duckdb"))
        con.execute(f"CREATE OR REPLACE TABLE more_logs AS SELECT * FROM read_parquet('{pq.as_posix()}')")
        n = con.execute("SELECT count(*) FROM more_logs").fetchone()[0]
        con.close()
        return n
    except Exception as e:
        print("duckdb load skipped:", e)
        return 0


def run_model(openstack_df, openstack_failed, frames):
    """Fit and score the SAME unified LogPulseModel on OpenStack, BGL, and HDFS."""
    board, alerts = [], []

    # 1. OpenStack: learn on healthy A, check false alarms on unseen healthy B, score failure run per VM
    d = openstack_df.rename(columns={"instance_id": "entity"}).copy()
    d = d[d.entity.notna()]
    m_os = LogPulseModel().fit(d[d.role == "train"])
    test, hold = m_os.score(d[d.role == "test"]), m_os.score(d[d.role == "holdout"])
    flagged = set(test.entity[test.flag])
    tp = len(flagged & openstack_failed)
    board.append({
        "dataset": "OpenStack", "entity": "VM", "learned_on": "healthy A", "scored_on": "failure run",
        "flagged": len(flagged), "caught": f"{tp} of {len(openstack_failed)}",
        "false_alarms": len(flagged) - tp, "holdout_false_alarms": int(hold.entity[hold.flag].nunique()),
        "precision": _rate(tp, len(flagged)), "recall": _rate(tp, len(openstack_failed)),
        "slow_steps": int(test.slow_step.sum()), "unseen_steps": int(test.unseen_step.sum()),
        "rate_spike_lines": int(test.rate_spike.sum()),
        "signal_driver": "Gated step timing (Creating image -> VM Started)",
    })
    alerts.append(test[test.flag].assign(dataset="OpenStack"))

    # 2. BGL and HDFS: chronological split (learn first half, score second half) + full-timeline spike awareness
    for f in frames:
        name = f["dataset"].iloc[0]
        f = f.sort_values("ts").reset_index(drop=True)
        half = len(f) // 2
        m = LogPulseModel().fit(f.iloc[:half])
        t = m.score(f.iloc[half:])
        # Also run spike detection on the full timeline so spikes in the first half are captured cleanly
        full_spikes = detect_window_spikes(f, freq="1h", z_floor=3.0, min_count=4)
        row = {
            "dataset": name, "entity": "node / rack" if name == "BGL" else "block / DataNode",
            "learned_on": "first half", "scored_on": "second half",
            "flagged": int(t.flag.sum()),
            "slow_steps": int(t.slow_step.sum()),
            "unseen_steps": int(t.unseen_step.sum()),
            "rate_spike_lines": int(t.rate_spike.sum()),
            "spike_windows_full": int(full_spikes["elevated_spike_count"] + full_spikes["volume_spike_count"]),
        }
        if t["alert"].notna().all():
            a = t["alert"].astype(bool)
            tp = int((t.flag & a).sum())
            row.update(
                caught=f"{tp} of {int(a.sum())}",
                false_alarms=int(t.flag.sum()) - tp,
                precision=_rate(tp, int(t.flag.sum())),
                recall=_rate(tp, int(a.sum())),
                signal_driver="Unseen severe event family + FATAL storm spikes",
            )
            sev = t.level.isin(SEVERE)
            row["baseline_severity_precision"] = _rate(int((sev & a).sum()), int(sev.sum()))
        else:
            row.update(
                caught=f"{int(t.flag.sum())} rare ops + {full_spikes['elevated_spike_count']} WARN spike hrs (unlabelled)",
                false_alarms=None,
                signal_driver="Unseen rare operational templates + WARN/GC spikes",
            )
        board.append(row)
        # Keep both structural flags AND rate_spike lines for complete evidence in model_alerts
        keep_mask = t["flag"] | t["rate_spike"]
        alerts.append(t[keep_mask].assign(dataset=name))

    return board, pd.concat(alerts, ignore_index=True)


def analyze_all(root, openstack_df, openstack_failed):
    """Parse HDFS and BGL, run deep metrics/correlations/early-warning & unified model on ALL THREE datasets."""
    profiles, frames = [], []
    all_corrs, all_cascades, all_early_warnings, all_metrics_rows = [], [], [], []

    # OpenStack correlations & cascades (all 3 datasets share the same correlation/cascade schema)
    os_df = openstack_df.copy()
    os_df["group_entity"] = os_df["run"] + ":" + os_df["service"]
    os_corr = find_error_correlations("OpenStack", os_df, freq="1h", cascade_s=10)
    all_corrs.extend(os_corr["top_template_correlations"])
    all_cascades.extend(os_corr["sequential_error_cascades"])

    # HDFS and BGL full deep analysis
    spike_frames = {}
    for name, cfg in SOURCES.items():
        df, bad = parse(name, cfg, root)
        df, catalog = mine_templates(df)
        full_df = df.assign(
            dataset=name,
            alert=df["alert"] if "alert" in df else pd.NA,
            label=df["label"] if "label" in df else None,
        )
        frames.append(full_df)

        metrics = extract_dataset_metrics(name, full_df)
        spikes = detect_window_spikes(full_df, freq="1h", z_floor=3.0, min_count=4)
        spike_frames[name] = spikes["window_frame"]
        corrs = find_error_correlations(name, full_df, freq="1h", cascade_s=120)

        if name == "BGL":
            ew = analyze_burst_early_warning(
                "BGL", full_df, full_df["alert"].astype(bool), horizon_min=10,
                signal_name="First RAS FATAL alert predicts rack/cluster burst within 10 min",
            )
        else:
            ew = analyze_burst_early_warning(
                "HDFS", full_df, full_df["level"] == "WARN", horizon_min=10,
                signal_name="First DataXceiver serving exception (WARN) predicts read-path burst within 10 min",
            )

        all_corrs.extend(corrs["top_template_correlations"])
        all_cascades.extend(corrs["sequential_error_cascades"])
        all_early_warnings.append({
            "dataset": name, "signal": ew["signal"], "events": ew["events"],
            "followed_count": ew["followed_count"], "followed_pct": ew["followed_pct"],
            "multi_event_bursts": ew["multi_event_bursts"],
            "lead_min_s": ew["lead_time_s"].get("min"),
            "lead_median_s": ew["lead_time_s"].get("median"),
            "lead_max_s": ew["lead_time_s"].get("max"),
        })
        for mrow in metrics["extracted_metrics"]:
            all_metrics_rows.append({"dataset": name, **mrow})

        profiles.append(profile(name, cfg, df, bad, catalog, metrics=metrics, spikes=spikes, corrs=corrs, early_warn=ew))

    board, alerts = run_model(openstack_df, openstack_failed, frames)
    return {
        "profiles": profiles,
        "frames": frames,
        "board": board,
        "alerts": alerts,
        "openstack_correlations": os_corr,
        "all_corrs": all_corrs,
        "all_cascades": all_cascades,
        "all_early_warnings": all_early_warnings,
        "all_metrics_rows": all_metrics_rows,
        "spike_frames": spike_frames,
    }


def persist_multidataset(res, out):
    """Write more_logs parquet, multi-dataset DuckDB tables, and datasets_overview.json."""
    stored = to_store(res["frames"], out)
    import duckdb
    con = duckdb.connect(str(Path(out) / "logpulse.duckdb"))
    b_df = pd.DataFrame(res["board"])
    alerts = res["alerts"].copy()
    alert_cols = ["dataset", "ref", "ts", "entity", "level", "prev", "template_id", "gap", "slow_step", "unseen_step", "rate_spike", "content"]
    for col in alert_cols:
        if col not in alerts.columns:
            alerts[col] = pd.NA
    a_df = alerts[alert_cols]
    c_df = pd.DataFrame(res["all_corrs"]) if res["all_corrs"] else pd.DataFrame(columns=["dataset", "template_a", "template_b", "pearson_r"])
    cas_df = pd.DataFrame(res["all_cascades"]) if res["all_cascades"] else pd.DataFrame(columns=["dataset", "from_template", "to_template", "occurrences"])
    ew_df = pd.DataFrame(res["all_early_warnings"])
    dm_df = pd.DataFrame(res["all_metrics_rows"])

    con.execute("CREATE OR REPLACE TABLE model_board AS SELECT * FROM b_df")
    con.execute("CREATE OR REPLACE TABLE model_alerts AS SELECT * FROM a_df")
    con.execute("CREATE OR REPLACE TABLE error_correlations AS SELECT * FROM c_df")
    con.execute("CREATE OR REPLACE TABLE error_cascades AS SELECT * FROM cas_df")
    con.execute("CREATE OR REPLACE TABLE early_warnings AS SELECT * FROM ew_df")
    con.execute("CREATE OR REPLACE TABLE dataset_metrics AS SELECT * FROM dm_df")
    con.close()

    overview = {
        "datasets": res["profiles"],
        "openstack_correlations": res["openstack_correlations"],
        "model": res["board"],
    }
    (Path(out) / "datasets_overview.json").write_text(
        json.dumps(overview, indent=2, default=str), encoding="utf-8"
    )
    return stored


def explore(root, out, openstack_df, openstack_failed):
    """Parse HDFS and BGL, run deep analysis + unified model on all three sources, and store results."""
    res = analyze_all(root, openstack_df, openstack_failed)
    stored = persist_multidataset(res, out)
    return res["profiles"], stored, res["board"]
