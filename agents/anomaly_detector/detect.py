"""Steps 1-6: prepare, rare templates, robust z, gate, events, alert budget."""
from datetime import timedelta

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from .config import SIGNALS, Config


def prepare(windows: pl.DataFrame, cfg: Config):
    """Keep only detector inputs, fill empty windows with zeros, return (grid, split time)."""
    counts = ["total", "errors", "unique_templates", "new_templates"]
    w = windows.select("ts", "rack", *counts).filter(pl.col("rack") != "UNKNOWN")
    step = timedelta(minutes=cfg.window_min)
    t0, t1 = w["ts"].min(), w["ts"].max()
    times = pl.DataFrame({"ts": pl.datetime_range(t0, t1, step, eager=True)}) \
        .with_columns(pl.col("ts").cast(w.schema["ts"]))
    grid = (
        w.select("rack").unique().join(times, how="cross")
        .join(w, on=["rack", "ts"], how="left")
        .with_columns(pl.col(c).fill_null(0).cast(pl.Int64) for c in counts)
        .with_columns(
            pl.when(pl.col("total") > 0).then(pl.col("errors") / pl.col("total")).otherwise(0.0).alias("error_ratio"),
            pl.col("total").log1p().alias("log_total"))
        .sort("rack", "ts")
    )
    split = t0 + int((t1 - t0) / step * cfg.train_fraction) * step
    return grid, split


def add_rare_templates(w: pl.DataFrame, logs: pl.LazyFrame, common: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Lines whose message family was rare or unseen in the TRAINING period, per window.

    common = template IDs that are not rare (wording.common_template_ids, learned before the split).
    """
    logs = logs.filter(pl.col("parse_ok")).select("ts", "rack", "template_id")
    rare = (
        logs.join(common.lazy(), on="template_id", how="anti")
        .group_by("rack", pl.col("ts").dt.truncate(f"{cfg.window_min}m"))
        .agg(pl.len().cast(pl.Int64).alias("rare_templates"))
        .collect()
        .with_columns(pl.col("ts").cast(w.schema["ts"]))
    )
    return (w.join(rare, on=["rack", "ts"], how="left")
            .with_columns(pl.col("rare_templates").fill_null(0)).sort("rack", "ts"))


def _z_one_rack(x: np.ndarray, b: int, floor: float):
    """Median and z of each value against the b values BEFORE it. NaN while warming up."""
    med = np.full(len(x), np.nan)
    z = np.full(len(x), np.nan)
    if len(x) <= b:
        return med, z
    med[b:] = pl.Series(x).rolling_median(window_size=b).to_numpy()[b - 1:-1]
    z[b:] = 0.0
    above = np.nonzero(x > med)[0]          # only these can have a positive z (NaN compares False)
    past = sliding_window_view(x, b)        # past[i - b] = x[i-b : i], current value excluded
    for chunk in np.array_split(above, max(1, len(above) // 5000)):
        if len(chunk):
            mad = np.median(np.abs(past[chunk - b] - med[chunk, None]), axis=1)
            z[chunk] = (x[chunk] - med[chunk]) / np.maximum(1.4826 * mad, floor)
    return med, z


def robust_z(w: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Adds {signal}_baseline and z_{signal}, per rack. w must be sorted by rack, ts."""
    parts = []
    for part in w.partition_by("rack", maintain_order=True):
        cols = []
        for c, floor in cfg.mad_floor.items():
            med, z = _z_one_rack(part[c].to_numpy().astype(float), cfg.baseline_windows, floor)
            cols += [pl.Series(f"{c}_baseline", med, nan_to_null=True), pl.Series(f"z_{c}", z, nan_to_null=True)]
        parts.append(part.with_columns(cols))
    out = pl.concat(parts)
    return out.with_columns(
        pl.when(pl.col(cnt) >= k).then(pl.col(f"z_{c}")).otherwise(0.0).alias(f"z_{c}")
        for c, (cnt, k) in cfg.min_count.items())


def fuse(w: pl.DataFrame, z_hard: float, cfg: Config, signals=SIGNALS, gate: bool = True) -> pl.DataFrame:
    w = w.with_columns(pl.max_horizontal(pl.col(f"z_{c}").fill_null(0.0) for c in signals).alias("z_max"))
    spike = (pl.col("z_log_total").fill_null(0.0) > cfg.spike_volume_z) & (pl.col("z_max") < cfg.z_soft)
    w = w.with_columns((spike if gate else pl.lit(False)).alias("is_load_spike"))
    w = w.with_columns(((pl.col("z_max") >= z_hard) & ~pl.col("is_load_spike")).alias("flag"))
    # "serious" = the error share itself jumped; any other flag is only worth watching.
    return w.with_columns((pl.col("flag") & (pl.col("z_error_ratio").fill_null(0.0) >= z_hard)).alias("serious"))


def to_events(w: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Merge flagged windows of one rack that start <= merge_gap_min apart.

    alert_time = end of the first flagged window: the earliest moment the alert could really be raised.
    level is decided by that first window, so it never uses later data. When a "watch" run turns serious,
    a new "serious" event starts there.
    """
    gap = pl.duration(minutes=cfg.merge_gap_min)
    step = pl.duration(minutes=cfg.window_min)
    f = w.filter(pl.col("flag")).sort("rack", "ts").with_columns(
        ((pl.col("rack") != pl.col("rack").shift()) | (pl.col("ts").diff() > gap))
        .fill_null(True).alias("new_run")
    ).with_columns(pl.col("new_run").cum_sum().alias("run")).with_columns(
        (pl.col("new_run") | (pl.col("serious") & (pl.col("serious").cum_sum().over("run") == 1)))
        .cum_sum().alias("event"))
    events = (
        f.group_by("event", "rack")
        .agg(pl.col("ts").min().alias("start"), (pl.col("ts").max() + step).alias("end"),
             (pl.col("ts").min() + step).alias("alert_time"), pl.col("z_max").max().alias("score"),
             pl.when(pl.col("serious").sort_by("ts").first()).then(pl.lit("serious"))
             .otherwise(pl.lit("watch")).alias("level"))
        .sort("start", "rack")
    )
    return cooldown(events, cfg)


def cooldown(events: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Hold back repeat alerts on one rack for cooldown_min. Past-only.

    A "watch" waits for any earlier kept alert; a "serious" one waits only for an earlier serious one.
    """
    quiet = timedelta(minutes=cfg.cooldown_min)
    last_any, last_serious, keep = {}, {}, []
    for rack, t, level in zip(events["rack"], events["alert_time"], events["level"]):
        last = last_serious if level == "serious" else last_any
        keep.append(rack not in last or t - last[rack] >= quiet)
        if keep[-1]:
            last_any[rack] = t
            if level == "serious":
                last_serious[rack] = t
    return events.filter(pl.Series(keep, dtype=pl.Boolean))


def alert_moments(events: pl.DataFrame, cfg: Config) -> int:
    """Events on any rack starting within merge_gap_min of each other count once."""
    n, anchor = 0, None
    for t in events["start"].sort():
        if anchor is None or t - anchor > timedelta(minutes=cfg.merge_gap_min):
            n, anchor = n + 1, t
    return n


def budget_loop(w: pl.DataFrame, split, cfg: Config):
    """Tighten z_hard until training alert moments/day fit the budget. Returns (z_hard, decisions)."""
    train = w.filter(pl.col("ts") < split)
    days = max((split - w["ts"].min()).total_seconds() / 86400, 1.0)
    z, log = cfg.z_hard, []
    for attempt in range(cfg.budget_max_tries + 1):
        rate = alert_moments(to_events(fuse(train, z, cfg), cfg), cfg) / days
        if rate <= cfg.budget_per_day:
            log.append(f"{rate:.2f} alert moments/day <= {cfg.budget_per_day:g} -> keep z_hard {z:g}")
            break
        if attempt == cfg.budget_max_tries:
            log.append(f"{rate:.2f}/day > {cfg.budget_per_day:g}: budget exceeded, emitting with z_hard {z:g}")
            break
        log.append(f"{rate:.2f}/day > {cfg.budget_per_day:g} -> z_hard {z:g} -> {z + cfg.budget_step:g}")
        z += cfg.budget_step
    return z, log
