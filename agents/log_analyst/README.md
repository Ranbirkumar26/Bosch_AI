# LogPulse Agent 1: log analysis (BGL, OpenStack)

Agent 1 only does LOG ANALYSIS: it parses raw logs into one shared schema, extracts event templates, counts activity per
rack and time window, and hands clean Parquet files to the other agents. It does NOT detect anomalies or predict failures
(that is Agent 2 and later). Hadoop can be added later with one `DatasetConfig` plus a small parser subclass.

## Quick start

```bash
pip install -r requirements.txt           # pyarrow is REQUIRED (Parquet hand-off); drain3 is optional
python -m pytest -q                        # the Drain3 test is skipped if drain3 is missing

# 1) Real BGL: rough 200k-line slice first, then the whole file (same columns)
python run.py parse --input data/raw/BGL.log --max-lines 200000 --out data/processed
python run.py parse --input data/raw/BGL.log --out data/processed

# 2) Optional smoke test on SYNTHETIC data (proves the install works; contents are not real)
python run.py synth --out data/raw/synthetic_bgl.log
python run.py parse --input data/raw/synthetic_bgl.log --out data/processed_synth

# 3) Full schema + JSON/CSV exports + plots for any supported dataset (e.g. OpenStack)
python run.py agent1 --input data/raw/samples/OpenStack_2k.log --out outputs/openstack
```

## Hand-off files for the other agents (`data/processed/`)

All Parquet, all UTC real datetimes. Column names are the contract; change them only in `handoff/contract.py`.

| File | Columns |
|---|---|
| `windows_5m_rack.parquet` | `ts, rack, total, errors, unique_templates, new_templates, alerts, error_ratio, hour, weekday, top_error_component`. One row per (ts, rack); empty windows omitted. |
| `logs.parquet` | `log_id` (`L-<line_no>`), `ts, rack, template_id` (`T88`), `message, is_error, parse_ok, line_no, unix_ts, label, is_alert, level, type, component, node, midplane, is_repeat` |
| `failure_episodes.parquet` | EVALUATION ONLY: `episode_id` (int), `start, end, alert_lines, main_rack, main_category, sample_log_ids` (+ `n_racks, duration_min`) |
| `profile.json` | `daily_cycle` (bool), `episode_gap_min`, `episode_scope`, `alert_share_by_rack`, definitions |
| `windows_1m_global.parquet` | same columns, 1-minute windows, `rack = "ALL"` |
| `templates.parquet/.csv` | `template_id, template, count, ...` |
| `store.py` | `get_logs(rack, start, end, template_id=None, limit=20)`, `top_templates(rack, start, end, k=3)`, `get_window_metrics`, `get_episode` |

Rules: `label`/`is_alert`/`alerts` are evaluation-only. `errors` == number of `is_error` lines in the window (ERROR/SEVERE/FATAL/FAILURE). Unparsable lines stay in logs with `parse_ok=false`.

## What each module does

| Module | Purpose |
|---|---|
| `config/dataset_configs.py` | Per-dataset line regex, timestamp recipe, severity map, masking rules, label rules |
| `common/schema.py` | The shared event schema (one row per log line, nothing dropped) |
| `parsers/` | `BaseParser` + `BGLParser`, `OpenStackParser`. One line in, one record out; never raises |
| `ingestion/log_loader.py` | Streaming reader (.log/.txt/.gz), dataset auto-detection, chunked DataFrames, evidence lookup |
| `processing/cleaner.py`, `normalizer.py` | Encoding/whitespace cleaning, duplicate FLAGGING, severity and UTC-epoch normalisation |
| `processing/event_extractor.py` | Masking, Drain3 (or built-in MiniDrain), stable event ids via a registry, `<*>` parameter extraction |
| `analytics/log_statistics.py` | Descriptive stats, per-window counts, plots (no anomaly decisions) |
| `agent1.py` | `run_agent1()` + `Agent1Result`: the interface other agents call |
| `handoff/data_prep.py` | Streaming parse of the FULL BGL file into a compact table |
| `handoff/contract.py` | Writes/reads the hand-off Parquet files above |
| `store.py` | DuckDB query helpers over the hand-off files |
| `handoff/episodes.py` | Groups the dataset's own alert lines into failure episodes (answer key for evaluation only) |

## Knobs

`--sim-th 0.4/0.6` fewer/more templates (aim for roughly 100-400). Add masks in `config/dataset_configs.py` when one message
shows up as many near-identical templates. `--freq-min`, `--gap-min`, `--scope rack|global` control windows and episodes.
Check `profile.json -> episodes`: tens to a few hundred episodes is healthy; a handful means the gap is too long.

## What was and was not verified (honest status)

* Verified on the real LogHub 2k samples: all 2000 BGL and 2000 OpenStack lines parse, and level, component and message equal LogHub's own parse.
  BGL template grouping vs LogHub's templates: purity 0.985, completeness 1.0 (built-in MiniDrain).
* The hand-off pipeline was tested on SYNTHETIC BGL-format data (a 632k-line file ran in about 50 s using about 1.3 GB). **The full real BGL file has NOT been run yet.**
* Not run in the build sandbox: the Drain3 backend (`pip install drain3`, then `--backend drain3`) and `api/main.py` (needs `fastapi`).
* Timestamps: BGL epoch is treated as UTC; OpenStack has no time zone, so UTC is assumed and flagged by `ts_quality="assumed_utc"`.
* `SEVERE -> ERROR` and `FAILURE -> FATAL` are assumptions; the raw level is always kept in `severity_raw`.
* Exact duplicate lines are flagged (`is_repeat` / `is_duplicate`), not removed, because repeated lines can be the storm signal itself.
