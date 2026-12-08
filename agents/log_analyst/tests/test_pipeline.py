"""End-to-end tests. The BGL-format file here is SYNTHETIC (scripts/synth_bgl.py): these tests
prove the code is correct and leak-free, they say nothing about accuracy on real data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent1 import run_agent1
from handoff.data_prep import build_bgl_table
from handoff.episodes import build_episodes
from scripts.synth_bgl import generate

SAMPLES = Path(__file__).resolve().parents[1] / "data/raw/samples"


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    path = d / "synthetic_bgl.log"
    generate(path, days=12, n_racks=8, n_episodes=30, seed=1)
    table, templates, profile = build_bgl_table(path, backend="mini")
    return path, table, templates, profile


def test_agent1_stats_are_consistent_on_real_sample(tmp_path):
    r = run_agent1(SAMPLES / "BGL_2k.log", out_dir=tmp_path / "o", backend="mini", plots=True)
    s = r.summary
    assert s["total_records"] == 2000 == s["parsed_success"] + s["parsed_partial"] + s["parse_failed"]
    assert sum(s["severity_distribution"].values()) == s["parsed_success"] + s["parsed_partial"]
    assert r.templates["count"].sum() == s["parsed_success"] + s["parsed_partial"]
    assert r.window_features()["total_events"].sum() == s["parsed_success"]
    assert s["dataset_labels"] == {"normal": 1857, "abnormal": 143}  # as counted in the LogHub sample
    for f in ["events.csv", "events.jsonl", "templates.csv", "window_features.csv", "summary.json",
              "summary.txt", "parse_failures.csv", "templates_registry.json", "plots/events_over_time.png"]:
        assert (tmp_path / "o" / f).exists(), f
    first = json.loads((tmp_path / "o/events.jsonl").read_text().splitlines()[0])
    assert {"dataset", "timestamp", "source", "component", "severity", "event_id", "event_template",
            "parameters", "raw_message", "label", "parse_status"} <= set(first)
    ev = r.evidence(severity="FATAL", limit=2)
    assert len(ev) == 2 and ev[0]["raw_message"].count(" FATAL ") == 1


def test_agent1_openstack_sample(tmp_path):
    r = run_agent1(SAMPLES / "OpenStack_2k.log", out_dir=tmp_path / "o", backend="mini", plots=False)
    assert r.dataset == "openstack" and r.summary["parse_failed"] == 0
    assert r.summary["dataset_labels"] == {}  # no labels in this file -> none invented


def test_malformed_lines_survive_the_whole_pipeline(synth):
    _, table, _, profile = synth
    assert profile["parse_failures"] >= 3 and len(table) == profile["lines_read"]
    assert (~table["parse_ok"]).sum() == profile["parse_failures"]
    assert table.loc[~table["parse_ok"], "tid"].isna().all()


def test_episodes(synth):
    _, table, _, _ = synth
    eps = build_episodes(table, gap_min=30)
    assert 20 <= len(eps) <= 40
    assert (eps["end_epoch"] >= eps["start_epoch"]).all() and eps["episode_id"].is_unique
