"""Planted-case tests. Run:  python tests/test_detector.py  (also works under pytest)."""
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.anomaly_detector.config import Config  # noqa: E402
from agents.anomaly_detector.detect import fuse, prepare, robust_z, to_events  # noqa: E402
from agents.anomaly_detector.run import run  # noqa: E402

T0 = datetime(2005, 6, 1, tzinfo=timezone.utc)
SPIKE = 400  # window index, after the 288-window warm-up


def flat(n=500, **at_spike) -> pl.DataFrame:
    """One rack: 50 lines and 0-1 errors per window, with optional values planted at SPIKE."""
    cols = {"total": np.full(n, 50), "errors": np.arange(n) % 2, "unique_templates": np.full(n, 8),
            "new_templates": np.zeros(n, dtype=int)}
    for k, v in at_spike.items():
        cols[k][SPIKE] = v
    return pl.DataFrame({"ts": [T0 + timedelta(minutes=5 * i) for i in range(n)], "rack": ["R01"] * n, **cols})


def detect(windows):
    cfg = Config()
    w, _ = prepare(windows, cfg)
    w = robust_z(w.with_columns(pl.lit(0, dtype=pl.Int64).alias("rare_templates")), cfg)
    scored = fuse(w, cfg.z_hard, cfg)
    return scored, to_events(scored, cfg)


def test_error_spike_gives_one_event():
    _, ev = detect(flat(errors=20))
    assert ev.height == 1 and ev["start"][0] == T0 + timedelta(minutes=5 * SPIKE)


def test_load_spike_is_suppressed():
    scored, ev = detect(flat(total=250, errors=5, unique_templates=16))
    assert ev.height == 0
    assert scored["is_load_spike"].sum() == 1


def test_repeat_alerts_on_one_rack_are_held_back():
    w = flat(errors=20)
    again = pl.col("ts") == T0 + timedelta(minutes=5 * (SPIKE + 6))     # 30 min later
    later = pl.col("ts") == T0 + timedelta(minutes=5 * (SPIKE + 24))    # 2 h later
    w = w.with_columns(pl.when(again | later).then(20).otherwise(pl.col("errors")).alias("errors"))
    _, ev = detect(w)
    assert ev.height == 2


def test_serious_alert_gets_through_after_a_watch():
    for gap in (1, 6):  # errors jump 5 min or 30 min after a new-message alert
        w = flat(new_templates=5).with_columns(
            pl.when(pl.col("ts") == T0 + timedelta(minutes=5 * (SPIKE + gap))).then(20)
            .otherwise(pl.col("errors")).alias("errors"))
        _, ev = detect(w)
        assert ev["level"].to_list() == ["watch", "serious"]


def test_reworded_message_is_not_rare():
    from agents.anomaly_detector.wording import common_template_ids
    old, new = "total of <*> ddr error(s) detected and corrected", "total of <*> ddr error(s) detected and corrected over <*> seconds"
    logs = pl.DataFrame({"ts": [T0] * 6 + [T0 + timedelta(days=9)], "parse_ok": [True] * 7,
                         "template_id": ["T1"] * 6 + ["T2"]})
    templates = pl.DataFrame({"template_id": ["T1", "T2", "T3"], "template": [old, new, "brand new message <*>"]})
    common = common_template_ids(logs.lazy(), T0 + timedelta(days=1), 5, templates)
    assert sorted(common["template_id"]) == ["T1", "T2"]      # T2 is new wording of T1, T3 stays rare


def test_baseline_excludes_current_window():
    scored, _ = detect(flat(total=5000))
    assert scored["log_total_baseline"][SPIKE] == np.log1p(50)
    assert scored["z_log_total"][287] is None and scored["z_log_total"][288] is not None  # 24 h warm-up


def test_detector_never_reads_the_answer_key():
    for name in ("config.py", "detect.py", "evidence.py"):
        code = (ROOT / "agents" / "anomaly_detector" / name).read_text(encoding="utf-8")
        for banned in ("is_alert", '"label"', '"alerts"', "alert_share", "failure_episodes", "evaluat"):
            assert banned not in code, f"{name} mentions {banned}"


def test_anomaly_records_match_the_contract():
    required = {"anomaly_id", "service", "level", "window", "signal", "observed", "baseline", "score", "method",
                "contributions", "is_load_spike", "top_templates", "evidence_log_ids", "evidence_status",
                "blast_radius", "detector_version", "threshold"}
    with tempfile.TemporaryDirectory() as tmp:
        data, w = Path(tmp), flat(errors=20)
        w.write_parquet(data / "windows_5m_rack.parquet")
        ts = T0 + timedelta(minutes=5 * SPIKE, seconds=30)
        pl.DataFrame({"log_id": [f"L-{i}" for i in range(20)], "line_no": range(20), "ts": [ts] * 20,
                      "rack": ["R01"] * 20, "template_id": ["T1"] * 20, "message": ["boom"] * 20,
                      "is_error": [True] * 20, "parse_ok": [True] * 20}).write_parquet(data / "logs.parquet")
        state = {"data_dir": str(data), "out_dir": str(data / "out")}
        first = run(state)
        (a,) = first["anomalies"]
        assert set(a) == required
        assert a["level"] == "serious"
        assert a["service"] == "R01" and len(a["evidence_log_ids"]) == 5 and a["evidence_status"] == "ok"
        assert run(state) == first  # second call comes from the cache



def test_one_failure_on_many_racks_is_one_moment():
    from evaluation.evaluate import evaluate_moments
    t = T0 + timedelta(days=1)
    eps = pl.DataFrame({"start": [t, t + timedelta(minutes=2), t + timedelta(minutes=4), t + timedelta(hours=5)],
                        "end": [t + timedelta(minutes=1)] * 3 + [t + timedelta(hours=5, minutes=1)],
                        "main_rack": ["R01", "R02", "R03", "R09"]})
    ev = pl.DataFrame({"rack": ["R02", "R05"], "alert_time": [t - timedelta(minutes=20), t + timedelta(hours=2)]})
    m = evaluate_moments(ev, eps, T0, T0 + timedelta(days=2))
    assert m["failure_moments"] == 2 and m["early_recall"] == 0.5 and m["precision"] == 0.5
    assert m["median_lead_min"] == 20.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
