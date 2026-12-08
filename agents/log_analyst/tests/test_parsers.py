"""Parser tests. Sample lines are REAL lines copied from LogHub's BGL_2k.log / OpenStack_2k.log.
Malformed lines are synthetic on purpose (marked as such)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ingestion.log_loader import detect_dataset, iter_event_frames
from parsers import get_parser
from processing import cleaner

SAMPLES = Path(__file__).resolve().parents[1] / "data/raw/samples"

BGL_NORMAL = ("- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 "
              "R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected")
BGL_ALERT = ("KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 "
             "R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt")
OS_HTTP = ('nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server '
           '[req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] '
           '10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829')


def test_bgl_normal_line():
    r = get_parser("bgl").parse_line(BGL_NORMAL, 1)
    assert r["parse_status"] == "success"
    assert r["source"] == "R02-M1-N0-C:J12-U11" and r["component"] == "KERNEL"
    assert r["severity"] == "INFO" and r["label"] == "normal" and r["label_detail"] == "-"
    assert r["timestamp_epoch"] == pytest.approx(1117838570.675872, abs=1e-6)
    assert r["fields"]["rack"] == "R02" and r["fields"]["midplane"] == "R02-M1"
    assert r["raw_message"] == BGL_NORMAL


def test_bgl_alert_line_keeps_original_label():
    r = get_parser("bgl").parse_line(BGL_ALERT, 2)
    assert r["label"] == "abnormal" and r["label_scope"] == "line" and r["label_detail"] == "KERNDTLB"
    assert r["severity"] == "FATAL"


def test_openstack_http_fields():
    r = get_parser("openstack").parse_line(OS_HTTP, 1)
    assert r["parse_status"] == "success" and r["ts_quality"] == "assumed_utc"
    f = r["fields"]
    assert f["response_time_s"] == pytest.approx(0.2477829) and f["http_status"] == 200
    assert f["request_id"].startswith("req-38101a0b") and f["service"] == "nova-api"
    assert r["label"] is None  # the 2k sample has no labels: never invent one


def test_malformed_lines_are_kept_not_dropped():  # synthetic inputs
    p = get_parser("bgl")
    for raw, err in [("", "empty_line"), ("   ", "empty_line"), ("###corrupted###", "no_regex_match")]:
        r = p.parse_line(raw, 7)
        assert r["parse_status"] == "failed" and r["parse_error"] == err and r["raw_message"] == raw
    bad_epoch = BGL_NORMAL.replace("1117838570", "99999999999")
    r = p.parse_line(bad_epoch, 8)
    assert r["parse_status"] == "partial" and np.isnan(r["timestamp_epoch"]) and "epoch" in r["parse_error"]
    assert r["component"] == "KERNEL"  # the rest of the line is still usable


def test_encoding_noise_is_cleaned_for_parsing_but_kept_in_raw():  # synthetic
    noisy = "﻿" + BGL_NORMAL + "\x00\x01"
    r = get_parser("bgl").parse_line(noisy, 1)
    assert r["parse_status"] == "success" and r["raw_message"] == noisy


def test_file_level_label_from_filename_openstack():
    p = get_parser("openstack", source_file="data/openstack_abnormal.log")
    r = p.parse_line(OS_HTTP, 1)
    assert r["label"] == "abnormal" and r["label_scope"] == "file"


@pytest.mark.parametrize("name,fname,csv", [("bgl", "BGL_2k.log", "BGL_2k.log_structured.csv"),
                                            ("openstack", "OpenStack_2k.log", "OpenStack_2k.log_structured.csv")])
def test_matches_loghub_structured_csv(name, fname, csv):
    """Our fields agree with LogHub's own parse of the same 2000 real lines."""
    assert detect_dataset(SAMPLES / fname) == name
    df = pd.concat(list(iter_event_frames(SAMPLES / fname, name)), ignore_index=True)
    ref = pd.read_csv(SAMPLES / csv)
    assert len(df) == len(ref) == 2000
    assert (df["parse_status"] == "success").mean() > 0.999
    assert (df["severity_raw"].to_numpy() == ref["Level"].to_numpy()).all()
    assert (df["component"].to_numpy() == ref["Component"].to_numpy()).all()
    norm = lambda s: s.astype(str).str.split().str.join(" ")
    assert (norm(df["message"]).to_numpy() == norm(ref["Content"]).to_numpy()).all()


def test_exact_duplicates_are_flagged_not_deleted():  # synthetic
    from ingestion.log_loader import records_to_frame

    p = get_parser("bgl")
    df = records_to_frame([p.parse_line(BGL_NORMAL, 1), p.parse_line(BGL_NORMAL, 2), p.parse_line(BGL_ALERT, 3),
                           p.parse_line("", 4), p.parse_line("", 5)])
    df["is_duplicate"] = cleaner.mark_duplicates(df)
    assert df["is_duplicate"].tolist() == [False, True, False, False, False]  # blanks are not "duplicate events"
    assert len(df) == 5
