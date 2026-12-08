"""The hand-off Parquet files: names, types and internal consistency. Data is SYNTHETIC (scripts/synth_bgl.py)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from handoff.contract import read_contract_table, write_contract
from handoff.data_prep import build_bgl_table
from scripts.synth_bgl import generate


@pytest.fixture(scope="module")
def contract(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    generate(d / "s.log", days=10, n_racks=8, n_episodes=25, seed=3)
    table, templates, profile = build_bgl_table(d / "s.log", backend="mini")
    out = d / "processed"
    write_contract(table, templates, profile, out)
    return out, table


def test_the_two_minute_check_with_polars(contract):
    pl = pytest.importorskip("polars")
    D, _ = contract
    w = pl.read_parquet(D / "windows_5m_rack.parquet")
    assert {"ts", "rack", "total", "errors", "unique_templates", "new_templates", "error_ratio", "alerts"} <= set(w.columns)
    assert str(w["ts"].dtype).startswith("Datetime") and w["ts"].dtype.time_zone == "UTC"
    l = pl.scan_parquet(D / "logs.parquet").collect_schema()
    assert {"ts", "rack", "template_id", "log_id", "message", "is_error", "parse_ok", "label", "is_alert",
            "level", "component", "node", "is_repeat", "line_no", "unix_ts", "type", "midplane"} <= set(l.names())
    e = pl.read_parquet(D / "failure_episodes.parquet")
    assert {"episode_id", "start", "end", "alert_lines", "main_rack", "main_category", "sample_log_ids"} <= set(e.columns)
    g = pl.read_parquet(D / "windows_1m_global.parquet")
    assert list(g.columns)[:8] == list(w.columns)[:8] and g["rack"].unique().to_list() == ["ALL"]


def test_windows_are_consistent_with_logs(contract):
    D, _ = contract
    logs = pd.read_parquet(D / "logs.parquet")
    w5, w1 = pd.read_parquet(D / "windows_5m_rack.parquet"), pd.read_parquet(D / "windows_1m_global.parquet")
    ok = logs[logs["parse_ok"] & logs["ts"].notna()]
    for w in (w5, w1):
        assert w["total"].sum() == len(ok)
        assert w["errors"].sum() == ok["is_error"].sum()
        assert w["alerts"].sum() == ok["is_alert"].sum()
        assert np.allclose(w["error_ratio"], w["errors"] / w["total"])
        assert (w["ts"].dt.second == 0).all()
    assert w5["new_templates"].sum() == w1["new_templates"].sum() == ok["template_id"].nunique()
    assert (w5["ts"].dt.minute % 5 == 0).all()


def test_logs_file_is_clean(contract):
    D, table = contract
    logs = pd.read_parquet(D / "logs.parquet")
    assert len(logs) == len(table) and logs["log_id"].is_unique and logs["log_id"].str.startswith("L-").all()
    bad = logs[~logs["parse_ok"]]
    assert len(bad) >= 3 and bad["template_id"].isna().all() and bad["ts"].isna().all()
    assert (logs.loc[logs["parse_ok"], "message"].str.len() > 0).all()
    assert logs["ts"].dt.tz is not None
    assert logs["is_repeat"].dtype == bool


def test_episodes_file_points_at_real_alert_lines(contract):
    D, _ = contract
    logs, eps = pd.read_parquet(D / "logs.parquet"), pd.read_parquet(D / "failure_episodes.parquet")
    assert len(eps) > 10 and eps["episode_id"].is_unique and (eps["end"] >= eps["start"]).all()
    idx = logs.set_index("log_id")
    for ids, rack in zip(eps["sample_log_ids"], eps["main_rack"]):
        assert 1 <= len(ids) <= 5
        assert idx.loc[list(ids), "is_alert"].all() and (idx.loc[list(ids), "rack"] == rack).all()


def test_profile_has_the_choices_downstream_agents_need(contract):
    import json

    p = json.loads((contract[0] / "profile.json").read_text())
    assert p["episode_gap_min"] == 30 and p["episode_scope"] == "rack" and p["contract_version"] == "1.0"
    assert isinstance(p["daily_cycle"], bool) and len(p["daily_cycle_detail"]["hourly_share_utc"]) == 24
    assert "UNKNOWN" in p["alert_share_by_rack"] or len(p["alert_share_by_rack"]) > 3


def test_round_trip_into_the_internal_layout(contract):
    D, table = contract
    t, tpl, prof = read_contract_table(D)
    assert len(t) == len(table) and t["is_alert"].sum() == table["is_alert"].sum()
    assert {"tid", "severity", "alert_tag", "ts_epoch", "rack"} <= set(t.columns) and "event_id" in tpl.columns


def test_store_helpers(contract, monkeypatch):
    pytest.importorskip("duckdb")
    import store

    D, _ = contract
    monkeypatch.setenv("LOGPULSE_PROCESSED", str(D))
    store._con.cache_clear()
    eps = pd.read_parquet(D / "failure_episodes.parquet")
    e = eps.iloc[0]
    start = e["start"] - pd.Timedelta(hours=1)
    rows = store.get_logs(e["main_rack"], start, e["start"] + pd.Timedelta(minutes=30), limit=5)
    assert 1 <= len(rows) <= 5 and all(r["rack"] == e["main_rack"] for r in rows)
    assert not any(k in rows[0] for k in ("is_alert", "label"))  # evidence must not carry labels
    wm = store.get_window_metrics(e["main_rack"], start, e["end"])
    assert len(wm) > 0 and {"ts", "total", "errors", "new_templates"} <= set(wm.columns)
    tt = store.top_templates(e["main_rack"], start, e["end"], k=3)
    assert 1 <= len(tt) <= 3 and tt[0]["n"] >= tt[-1]["n"]
    assert store.get_episode(e["episode_id"])["main_rack"] == e["main_rack"]
    assert store.get_episode(99999) is None


def test_contract_details_from_the_spec(contract):
    D, _ = contract
    logs, w = pd.read_parquet(D / "logs.parquet"), pd.read_parquet(D / "windows_5m_rack.parquet")
    eps = pd.read_parquet(D / "failure_episodes.parquet")
    assert logs["template_id"].dropna().str.match(r"^T\d+$").all()
    tpl = pd.read_parquet(D / "templates.parquet")
    assert set(logs["template_id"].dropna()) <= set(tpl["template_id"])
    assert not w.duplicated(["ts", "rack"]).any() and (w["errors"] <= w["total"]).all()
    assert {"hour", "weekday", "top_error_component"} <= set(w.columns)
    # counting is_error lines per (rack, window) must equal errors
    ok = logs[logs["parse_ok"]].copy()
    ok["w"] = ok["ts"].dt.floor("5min")
    cnt = ok.groupby(["rack", "w"])["is_error"].sum()
    m = w.set_index(["rack", "ts"])["errors"]
    assert (cnt.reindex(m.index).fillna(0).astype(int) == m).all()
    assert str(eps["episode_id"].dtype).startswith("int") and eps["episode_id"].is_unique
    assert set(eps["main_rack"]) <= set(logs["rack"])
    assert set(w["rack"]) <= set(logs["rack"])
