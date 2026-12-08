import re

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

MASKS = [
    (r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "UUID"),
    (r"\b[0-9a-f]{32,40}\b", "HEX"),
    (r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "IP"),
    (r"\b\d+(?:\.\d+)?(?:MB|GB|KB)\b", "SIZE"),
    (r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?![A-Za-z_])", "NUM"),
]
_COMPILED = [(re.compile(p), f"<{m}>") for p, m in MASKS]


def mask(text: str) -> str:
    for rx, rep in _COMPILED:
        text = rx.sub(rep, text)
    return text


def mine_templates(df: pd.DataFrame, sim_th: float = 0.5, depth: int = 5):
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.masking_instructions = [MaskingInstruction(p, m) for p, m in MASKS]
    cfg.profiling_enabled = False
    miner = TemplateMiner(config=cfg)

    # mine on "component + message" so identical text from different components stays separate
    keyed = df["component"] + " " + df["content"]
    masked = keyed.map(mask)
    cache = {}
    for msg in masked.unique():
        cache[msg] = miner.add_log_message(msg)["cluster_id"]
    cluster = masked.map(cache)

    clusters = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    counts = cluster.value_counts()
    order = {cid: f"T{rank:02d}" for rank, cid in enumerate(counts.index, 1)}
    out = df.copy()
    out["template_id"] = cluster.map(order)
    out["template"] = cluster.map(clusters)
    catalog = (out.groupby(["template_id", "template"]).agg(
        count=("ref", "size"),
        services=("service", lambda s: ",".join(sorted(s.unique()))),
        levels=("level", lambda s: ",".join(sorted(s.unique()))),
        first_seen_run=("run", "first"),
    ).reset_index().sort_values("count", ascending=False))
    return out, catalog
