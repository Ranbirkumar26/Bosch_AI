from backend.app.logpulse.parser import normalize_template, parse_log_text


def test_parser_preserves_original_line_numbers_after_blank_lines() -> None:
    content = "\n2026-12-07T09:00:01Z node INFO ok\n\n2026-12-07T09:00:04Z node ERROR failed\n"

    lines = parse_log_text(content)

    assert [line.original_line_no for line in lines] == [1, 2, 3, 4]
    assert lines[3].severity == "error"


def test_normalization_keeps_message_shape_and_removes_volatile_values() -> None:
    template = normalize_template("Connection failed for server 192.168.1.10 req-abcd-1234 in 42 ms")

    assert "<ip>" in template
    assert "<num>" in template
    assert "connection failed" in template


def test_parser_extracts_hdfs_block_session() -> None:
    lines = parse_log_text("2026-12-07T09:00:01Z DataNode ERROR blk_-900001 ChecksumException")

    assert lines[0].session_id == "blk_-900001"
    assert lines[0].severity == "error"
