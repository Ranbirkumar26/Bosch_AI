import numpy as np
import pandas as pd
MILESTONES = [
    ("claim", "Attempting claim"),
    ("image", "Creating image"),
    ("vm_started", "VM Started (Lifecycle Event)"),
    ("spawned", "Instance spawned successfully"),
    ("terminate", "Terminating instance"),
    ("destroyed", "Instance destroyed successfully"),
    ("vm_stopped", "VM Stopped (Lifecycle Event)"),
]
PHASES = [
    ("claim", "image", "claim_to_image", "Resource claim to image creation"),
    ("image", "vm_started", "image_to_boot", "Image creation and hypervisor boot"),
    ("vm_started", "spawned", "boot_to_ready", "Network plug and resume"),
    ("spawned", "terminate", "ready_to_delete", "VM lifetime until delete request"),
    ("terminate", "destroyed", "destroy", "Hypervisor destroy"),
    ("destroyed", "vm_stopped", "stop_confirm", "Stop event confirmation"),
]
PHASE_LABEL = {p[2]: p[3] for p in PHASES}

def api_requests(df: pd.DataFrame) -> pd.DataFrame:
    api = df[df["content"].str.contains(r'" status: \d+ len: \d+ time: [\d.]+$', regex=True)].copy()
    ext = api["content"].str.extract(r'"(?P<method>[A-Z]+) (?P<path>\S+) HTTP/[\d.]+" status: (?P<status>\d+) '
                                     r'len: (?P<len>\d+) time: (?P<rt>[\d.]+)$')
    api = api.join(ext)
    api["status"] = api["status"].astype(int)
    api["rt"] = api["rt"].astype(float)
    api["endpoint"] = (api["path"].str.replace(r"[0-9a-f]{8}-[0-9a-f-]{27}", "{id}", regex=True)
                       .str.replace(r"/v2/[0-9a-f]{32}", "/v2/{tenant}", regex=True)
                       .str.replace(r"\?.*$", "", regex=True))
    return api[["run", "role", "ts", "ref", "service", "method", "endpoint", "status", "rt", "request_id", "instance_id"]]


def took_metrics(df: pd.DataFrame) -> pd.DataFrame:
    t = df[df["content"].str.contains(r"Took [\d.]+ seconds to", regex=True)].copy()
    ext = t["content"].str.extract(r"Took (?P<seconds>[\d.]+) seconds to (?P<what>spawn|build|destroy|deallocate)")
    t = t.join(ext).dropna(subset=["what"])
    t["seconds"] = t["seconds"].astype(float)
    return t[["run", "role", "ts", "ref", "instance_id", "what", "seconds"]]


def resource_views(df: pd.DataFrame) -> pd.DataFrame:
    r = df[df["content"].str.contains("Final resource view", regex=False)].copy()
    ext = r["content"].str.extract(r"phys_ram=(?P<phys_ram>\d+)MB used_ram=(?P<used_ram>\d+)MB "
                                   r"phys_disk=(?P<phys_disk>\d+)GB used_disk=(?P<used_disk>\d+)GB "
                                   r"total_vcpus=(?P<total_vcpus>\d+) used_vcpus=(?P<used_vcpus>\d+)")
    r = r.join(ext).dropna(subset=["phys_ram"])
    for c in ["phys_ram", "used_ram", "phys_disk", "used_disk", "total_vcpus", "used_vcpus"]:
        r[c] = r[c].astype(float)
    r["ram_pct"] = 100 * r["used_ram"] / r["phys_ram"]
    r["disk_pct"] = 100 * r["used_disk"] / r["phys_disk"]
    r["vcpu_pct"] = 100 * r["used_vcpus"] / r["total_vcpus"]
    return r[["run", "role", "ts", "ref", "ram_pct", "disk_pct", "vcpu_pct", "used_ram", "used_disk", "used_vcpus"]]


def lifecycles(df: pd.DataFrame, labels: set) -> pd.DataFrame:
    """One row per VM: milestone timestamps, raw refs, and phase durations in seconds."""
    x = df.dropna(subset=["instance_id"])
    parts = []
    for name, needle in MILESTONES:
        hit = x[x["content"].str.contains(needle, regex=False)]
        first = hit.sort_values("ts").groupby("instance_id").first()
        parts.append(first[["ts"]].rename(columns={"ts": name}))
        parts.append(first[["ref"]].rename(columns={"ref": name + "_ref"}))
    L = pd.concat(parts, axis=1)
    meta = x.groupby("instance_id").agg(run=("run", "first"), role=("role", "first"),
                                         n_lines=("ref", "size"),
                                         n_templates=("template_id", "nunique"),
                                         template_bag=("template_id", lambda s: "|".join(sorted(s))))
    L = L.join(meta)
    for a, b, col, _ in PHASES:
        L[col] = (L[b] - L[a]).dt.total_seconds()
    took = took_metrics(df).pivot_table(index="instance_id", columns="what", values="seconds", aggfunc="first")
    took.columns = [f"took_{c}" for c in took.columns]
    L = L.join(took)
    L["labeled_failure"] = L.index.isin(labels)
    L = L[L["claim"].notna() & L["vm_started"].notna()]  # complete creation path only
    return L.sort_values("claim")


def minute_frame(df: pd.DataFrame, api: pd.DataFrame) -> pd.DataFrame:
    """Per run, per minute aggregates used for spike style detectors."""
    d = df.copy()
    d["minute"] = d["ts"].dt.floor("min")
    g = d.groupby(["run", "role", "minute"])
    m = pd.DataFrame({
        "lines": g.size(),
        "errors": g["level"].apply(lambda s: int(s.isin(["ERROR", "CRITICAL"]).sum())),
        "warnings": g["level"].apply(lambda s: int((s == "WARNING").sum())),
    })
    a = api.copy()
    a["minute"] = a["ts"].dt.floor("min")
    ga = a.groupby(["run", "role", "minute"])
    m["api_p95"] = ga["rt"].quantile(0.95)
    m["api_req"] = ga.size()
    m["api_404_rate"] = ga["status"].apply(lambda s: float((s == 404).mean()))
    m["api_5xx"] = ga["status"].apply(lambda s: int((s >= 500).sum()))
    return m.reset_index().fillna({"api_req": 0, "api_5xx": 0})


def template_minute_matrix(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["run", "role", "ts", "template_id"]].copy()
    d["minute"] = d["ts"].dt.floor("min")
    return d.pivot_table(index=["run", "role", "minute"], columns="template_id", values="ts",
                         aggfunc="size", fill_value=0)


def robust_stats(x: pd.Series) -> dict:
    x = x.dropna().astype(float)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad if mad > 0 else float(np.std(x) or 1e-9)
    return {"median": med, "scale": scale, "p99": float(np.quantile(x, 0.99)),
            "max": float(x.max()), "n": int(len(x))}
