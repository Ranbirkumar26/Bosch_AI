"""Service health: one status per server or service, from what the agents already found. No new analysis here.
Status, worst first: Incident > At risk > Watch > Healthy. Everything reflects HISTORICAL logs, as of the time shown.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
RANK = {"Incident": 3, "At risk": 2, "Watch": 1, "Healthy": 0}
RECENT = timedelta(days=7)      # a status looks only at the last 7 days of the data; older trouble does not stay red


def _load(path, default):
    p = OUT / path
    return json.load(open(p, encoding="utf-8")) if p.exists() else default


def board(dataset, verdicts=(), limit=24):
    """-> dict(items=[{name, status, reason, as_of, section}], hidden=n). BGL is grouped by midplane."""
    if dataset not in ("BGL", "OpenStack", "HDFS"):
        raise ValueError("unknown dataset")
    key = (lambda s: str(s)[:6]) if dataset == "BGL" else str
    items = {}
    summary = _load(f"log_agent/{dataset}.json", {})
    forecasts = _load(f"risk/{dataset}.json", {}).get("forecasts", [])
    incidents = _load(f"incidents_corr/{dataset}.json", [])
    when = lambda t: datetime.fromisoformat(str(t)[:19])
    stamps = [f["window_start"] for f in summary.get("findings", [])] + [f["at"] for f in forecasts] + [i["end"] for i in incidents]
    latest = max(map(when, stamps), default=None)

    def put(name, status, reason, as_of, section):
        name = key(name)
        if dataset == "BGL" and (not name.startswith("R") or name[3:5] != "-M"):
            return                                                  # not a midplane (service cards, link cards)
        if status != "Healthy" and latest and when(as_of) < latest - RECENT:
            status, reason, as_of, section = "Healthy", "nothing in the last 7 days of data (it had earlier trouble)", latest, "anomalies"
        old = items.get(name)
        if old is None or RANK[status] > RANK[old["status"]]:
            items[name] = dict(name=name, status=status, reason=reason, as_of=str(as_of)[:16], section=section)

    for service in summary.get("services", {}) if dataset != "BGL" else []:
        put(service, "Healthy", "no problem flagged", summary["time_range"][1], "anomalies")
    for f in summary.get("findings", []):
        if f["type"] != "normal_spike":
            put(f["service"] if dataset != "BGL" else f["server"], "Watch", f["story"]["what"], f["window_start"], "anomalies")
    false_alarms = {(v["server"], v["at"]) for v in verdicts if v["dataset"] == dataset and v["verdict"] == "false_alarm"}
    for f in forecasts:
        if f["tier"] == "Low":
            continue
        why = "; ".join(w["text"] for w in f["why"][:2]) or "rising warnings"
        if (f["server"], f["at"]) in false_alarms:
            put(f["server"], "Watch", "risk forecast marked false alarm by a reviewer", f["at"], "risk")
        else:
            put(f["server"], "At risk", f"{f['tier']} risk: {why}", f["at"], "risk")
    shared = []                       # one fault hitting many nodes is ONE problem: its own tile, not a red tile everywhere
    for i in sorted(incidents, key=lambda i: i["end"], reverse=True):      # newest reason wins
        if i["severity"] != "High":
            continue
        if len(i["servers"]) >= 20:
            if latest and when(i["end"]) >= latest - RECENT:
                shared.append(i)
            for s in i["servers"]:
                put(s, "Healthy", "no problem of its own (see the shared fault tile)", latest, "incidents")
            continue
        for s in i["servers"]:
            if not str(s).startswith("blk_"):
                put(s, "Incident", i["meaning"], i["end"], "incidents")
    ordered = sorted(items.values(), key=lambda x: (-RANK[x["status"]], x["name"]))
    if shared:
        widest = max(len(i["servers"]) for i in shared)
        ordered.insert(0, dict(name="Shared fault", status="Incident", as_of=shared[0]["end"][:16], section="incidents",
                               reason=f"{len(shared)} time(s), up to {widest} nodes at once: {shared[0]['meaning']}"))
    return dict(dataset=dataset, items=ordered[:limit], hidden=max(len(ordered) - limit, 0),
                counts={s: sum(x["status"] == s for x in ordered) for s in RANK},
                note=f"Historical logs: status covers the 7 days up to {str(latest)[:16]}, not the present.")
