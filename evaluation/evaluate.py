"""Shared evaluator. The ONLY place the answer key (failure episodes) is used.

events:   columns rack, alert_time
episodes: columns start, end, main_rack
Test period only. An alert is "early" if raised in [episode start - lead, episode start).
alert_time is the END of the flagged window, so an alert is "right" if that window overlaps
[episode start - lead, episode end]. "Detected" = warned early or flagged while it happened.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import timedelta
from itertools import accumulate
from statistics import median

import polars as pl


def _index(episodes):
    """Sorted starts plus the running latest end, to answer 'does any episode cover t?' quickly."""
    eps = sorted(episodes, key=lambda e: e["start"])
    return [e["start"] for e in eps], list(accumulate((e["end"] for e in eps), max))


def _matches(index, t, lead, window) -> bool:
    starts, latest_end = index
    i = bisect_right(starts, t + lead)
    return i > 0 and latest_end[i - 1] >= t - window


def _first_in(times, lo, hi):
    """First time in [lo, hi), or None."""
    i = bisect_left(times, lo)
    return times[i] if i < len(times) and times[i] < hi else None


def evaluate(events: pl.DataFrame, episodes: pl.DataFrame, test_start, test_end, lead_min: int = 60, window_min: int = 5) -> dict:
    lead = timedelta(minutes=lead_min)
    window = timedelta(minutes=window_min)
    ev = sorted(((r["alert_time"], r["rack"]) for r in events.iter_rows(named=True) if r["alert_time"] >= test_start))
    eps = [r for r in episodes.iter_rows(named=True) if r["start"] >= test_start]
    times = [t for t, _ in ev]
    rack_times, rack_eps = defaultdict(list), defaultdict(list)
    for t, r in ev:
        rack_times[r].append(t)
    for e in eps:
        rack_eps[e["main_rack"]].append(e)

    any_hit, same_hit, on_time, scorable, leads, same_leads = 0, 0, 0, 0, [], []
    detected = 0
    for ep in eps:
        first = _first_in(times, ep["start"] - lead, ep["start"])
        if first:
            any_hit += 1
            leads.append((ep["start"] - first).total_seconds() / 60)
        else:
            i = bisect_left(times, ep["start"])
            on_time += i < len(times) and times[i] <= ep["end"]
        if ep["main_rack"] != "UNKNOWN":
            scorable += 1
            times_here = rack_times.get(ep["main_rack"], [])
            i = bisect_left(times_here, ep["start"] - lead)
            detected += i < len(times_here) and times_here[i] <= ep["end"] + window
            mine = _first_in(rack_times.get(ep["main_rack"], []), ep["start"] - lead, ep["start"])
            if mine:
                same_hit += 1
                same_leads.append((ep["start"] - mine).total_seconds() / 60)

    all_index = _index(eps)
    by_rack = {r: _index(v) for r, v in rack_eps.items()}
    useful = sum(_matches(all_index, t, lead, window) for t, _ in ev)
    useful_same = sum(r in by_rack and _matches(by_rack[r], t, lead, window) for t, r in ev)
    days = max((test_end - test_start).total_seconds() / 86400, 1e-9)
    n = len(ev)
    return {
        "episodes_test": len(eps), "events_test": n,
        "early_recall_any_rack": round(any_hit / len(eps), 3) if eps else None,
        "early_recall_same_rack": round(same_hit / scorable, 3) if scorable else None,
        "episodes_scorable_same_rack": scorable,
        "episodes_excluded_same_rack": len(eps) - scorable,
        "caught_on_time_only": on_time,
        "detected_recall_same_rack": round(detected / scorable, 3) if scorable else None,
        "precision_any_rack": round(useful / n, 3) if n else None,
        "precision_same_rack": round(useful_same / n, 3) if n else None,
        "false_alarms_per_day_same_rack": round((n - useful_same) / days, 2),
        "median_lead_min_any_rack": round(median(leads), 1) if leads else None,
        "median_lead_min_same_rack": round(median(same_leads), 1) if same_leads else None,
    }


def failure_moments(episodes: pl.DataFrame, gap_min: int = 10) -> list[dict]:
    """Episodes starting within gap_min of the previous one (any rack) form one failure moment."""
    gap, out = timedelta(minutes=gap_min), []
    for e in sorted(episodes.iter_rows(named=True), key=lambda e: e["start"]):
        if out and e["start"] - out[-1]["last_start"] <= gap:
            m = out[-1]
            m["end"], m["last_start"] = max(m["end"], e["end"]), e["start"]
            m["racks"].add(e["main_rack"])
        else:
            out.append({"start": e["start"], "end": e["end"], "last_start": e["start"], "racks": {e["main_rack"]}})
    return out


def _alert_moments(times, gap) -> int:
    n, anchor = 0, None
    for t in times:
        if anchor is None or t - anchor > gap:
            n, anchor = n + 1, t
    return n


def evaluate_moments(events: pl.DataFrame, episodes: pl.DataFrame, test_start, test_end, lead_min: int = 60,
                     window_min: int = 5, gap_min: int = 10) -> dict:
    """Main unit: failure MOMENTS, so one failure hitting 64 racks counts once, not 64 times.

    A moment is warned early / detected if an alert on one of ITS racks comes in [start - lead, start) /
    [start - lead, end + window]. An alert is right if its rack belongs to a moment and its window
    overlaps [moment start - lead, moment end].
    """
    lead, window, gap = timedelta(minutes=lead_min), timedelta(minutes=window_min), timedelta(minutes=gap_min)
    moments = [m for m in failure_moments(episodes, gap_min) if test_start <= m["start"] < test_end]
    ev = sorted((r["alert_time"], r["rack"]) for r in events.iter_rows(named=True)
                if test_start <= r["alert_time"] < test_end)
    times = [t for t, _ in ev]
    early = detected = 0
    leads, right = [], set()
    for m in moments:
        lo = bisect_left(times, m["start"] - lead)
        mine = [i for i in range(lo, bisect_right(times, m["end"] + window)) if ev[i][1] in m["racks"]]
        right.update(mine)
        before = [i for i in mine if times[i] < m["start"]]
        detected += bool(mine)
        if before:
            early += 1
            leads.append((m["start"] - times[before[0]]).total_seconds() / 60)
    days = max((test_end - test_start).total_seconds() / 86400, 1e-9)
    n, k = len(ev), len(moments)
    return {
        "failure_moments": k, "failure_moments_per_day": round(k / days, 2),
        "alerts_per_day": round(n / days, 1), "alert_moments_per_day": round(_alert_moments(times, gap) / days, 1),
        "early_recall": round(early / k, 3) if k else None,
        "detected_recall": round(detected / k, 3) if k else None,
        "precision": round(len(right) / n, 3) if n else None,
        "median_lead_min": round(median(leads), 1) if leads else None,
    }
