import pandas as pd
import pytest

from config.dataset_configs import get_config
from processing.event_extractor import (Masker, TemplateExtractor, TemplateRegistry, annotate_events,
                                        build_template_table, extract_parameters)


def _extract(messages, backend="mini"):
    cfg = get_config("bgl")
    masker, ex = Masker(cfg), TemplateExtractor(backend=backend)
    masked = [masker(m) for m in messages]
    ex.fit(masked)
    return [ex.assign(m) for m in masked], ex


def test_users_receiving_block_example():
    """The example from the task description."""
    out, _ = _extract(["Receiving block blk_123", "Receiving block blk_456", "Receiving block blk_789"])
    assert {t for _, t in out} == {"Receiving block <*>"}
    assert len({e for e, _ in out}) == 1
    assert extract_parameters("Receiving block <*>", "Receiving block blk_123") == {"p1": "blk_123"}


def test_masking_numbers_ips_hex_and_bgl_nodes():
    m = Masker(get_config("bgl"))
    assert m("CE sym 2, at 0x1b85c980, mask 0x05") == "CE sym <*>, at <*>, mask <*>"
    assert m("connect to 172.16.96.116:33569 failed") == "connect to <*> failed"
    assert m("fault on R02-M1-N0-C:J12-U11 now") == "fault on <*> now"
    assert m("a   b\t c") == "a b c"


def test_event_ids_are_stable_across_runs_via_registry(tmp_path):
    msgs = ["disk 1 failed", "disk 2 failed", "link up on port 3", "link up on port 4"]
    cfg = get_config("bgl")
    masker = Masker(cfg)
    reg = TemplateRegistry()
    ex1 = TemplateExtractor("mini", registry=reg)
    ids1 = [ex1.assign(masker(m))[0] for m in msgs]
    reg.save(tmp_path / "reg.json")
    # second run sees the messages in a different order but loads the same registry
    ex2 = TemplateExtractor("mini", registry=TemplateRegistry.load(tmp_path / "reg.json"))
    ids2 = [ex2.assign(masker(m))[0] for m in reversed(msgs)][::-1]
    assert ids1 == ids2 and ids1[0] == ids1[1] and ids1[2] == ids1[3] and ids1[0] != ids1[2]


def test_empty_message_gets_its_own_template():
    out, _ = _extract(["", "something happened"])
    assert out[0][1] == "<EMPTY>" and out[1][1] == "something happened"


def test_annotate_events_fills_columns_and_template_table():
    from ingestion.log_loader import records_to_frame
    from parsers import get_parser

    lines = [f"- {1117838570 + i} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.5{i}.000001 R02-M1-N0-C:J12-U11 "
             f"RAS KERNEL INFO {i + 3} double-hummer alignment exceptions" for i in range(5)] + ["not a log line"]
    p = get_parser("bgl")
    df = records_to_frame([p.parse_line(l, i + 1) for i, l in enumerate(lines)])
    df, ex = annotate_events(df, get_config("bgl"), TemplateExtractor("mini"))
    assert df["event_id"].iloc[:5].nunique() == 1 and df["event_id"].iloc[5] is None
    assert df["event_template"].iloc[0] == "<*> double-hummer alignment exceptions"
    assert df["parameters"].iloc[0] == {"p1": "3"}
    t = build_template_table(df)
    assert len(t) == 1 and t["count"].iloc[0] == 5


def test_drain3_backend_if_installed():
    pytest.importorskip("drain3")
    out, ex = _extract(["Receiving block blk_123", "Receiving block blk_456"], backend="drain3")
    assert ex.backend_name == "drain3" and out[0][1] == "Receiving block <*>"
