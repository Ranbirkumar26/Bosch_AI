# Day 2 merge: what was added to Bosch_AI, and why

Base: [Ranbirkumar26/Bosch_AI](https://github.com/Ranbirkumar26/Bosch_AI) (all agents, LangGraph workflow, API, React dashboard, lab).
Added, without changing how any existing agent works:

| Added | From | Where | Why |
|---|---|---|---|
| **Agent 2: per-rack anomaly detector** (robust z vs each rack's own last 24 h, 5-min windows, load-spike gate, serious/watch levels, log-line evidence) | [Harshal6516/Bosch-hackathon](https://github.com/Harshal6516/Bosch-hackathon) | `agents/anomaly_detector/`, `agents/agent2_bridge.py` | Runs on all 4.7M BGL lines. Skill 0.47 in this Evaluator's own measure. On the same data and scoring: 86% of failure moments caught, serious alerts 69% right, 15-21x random |
| **Agent 1 (BGL → Parquet)** used by Agent 2 | same | `agents/log_analyst/` | Produces `data/processed/*.parquet` |
| **Slow-boot detector + watchdog** (VM lifecycle phase timing, practical gate) | [Killerhunks/LogPulse](https://github.com/Killerhunks/LogPulse) | `vendor/killer_logpulse/` (copied unchanged), `agents/openstack_boot_bridge.py` | The only detector that catches the 4 labelled OpenStack failures: 4 of 4, 0 false alarms on an unseen healthy run |
| Shared evaluator (failure moments, random baselines) and the 3-team BGL comparison | Harshal6516/Bosch-hackathon | `evaluation/`, `analysis/` | One honest way to score every detector |

## Small changes to existing files (all additive)
- `agents/evaluator.py`: `REG` lists `E_bgl_rack` and `F_openstack_boot`; their findings cite their own raw lines
  (`SELF_CITED`), and OpenStack citations from F are checked against the raw file (`raw_line_ok`).
- `agents/correlation.py`: `team_signals_agent2()` (BGL, server = rack) and `team_signals_boot()` (OpenStack, entity = VM)
  feed the Correlation Agent through the existing `TEAM` hook; a dataset whose upstream output is missing is skipped
  instead of stopping the agent.
- `agents/run_demo.py`: two workflow steps after the Log Analysis Agent: "Anomaly Agent (rack)" and "Slow-boot Agent".
- `app/api.py`: rows E and F in `/api/models`; new `/api/compare` (three-team BGL comparison).
- `requirements-app.txt`: `polars`, `duckdb`, `tzdata`. `Dockerfile`: copies `evaluation/` and `vendor/`.

## Data (not in Git)
```
data/raw/bgl/BGL.log                          full BGL (LogHub)
data/raw/openstack/openstack_{normal1,normal2,abnormal}.log, anomaly_labels.txt
data/processed/*.parquet                      Agent 1 output (python -m agents.log_analyst.run ... on BGL.log)
data/anomaly_rack/                            Agent 2 output (written by agents/agent2_bridge.py; cached)
loghub/{BGL,HDFS,OpenStack}/*_2k.log(_structured.csv)   LogHub samples for the Log Analysis Agent's parser check
```

## Run the new parts
```
python agents/agent2_bridge.py          # -> outputs/E_bgl_rack_{findings.jsonl,metrics.json,signals.json}
python agents/openstack_boot_bridge.py  # -> outputs/F_openstack_boot_{findings.jsonl,metrics.json}
python agents/correlation.py            # incidents now include "Agent 2 (rack)" and "Slow-boot detector (Killerhunks)"
python agents/evaluator.py              # agent_trust.json: E_bgl_rack skill 0.47, F_openstack_boot skill 1.00 (n = 4)
python -m pytest tests/test_anomaly_rack.py
```
Then `python agents/run_demo.py` as before (the other steps need the team's trained outputs in `outputs/`).

## Honest limits of the added parts
- Agent 2 detects; it does not predict: on racks that are still quiet, its score does not forecast the next hour (skill ≈ 0).
  61% of BGL failure moments leave no log line on that rack in the hour before.
- Watch alerts are noisy (7% right); serious alerts carry the precision.
- When a failure hits all 64 racks in the same 5 minutes, the "root cause" chosen by the Correlation Agent is only the
  first rack by name: read it as "system-wide", not as a cause.
- The slow-boot result rests on 4 labelled failures in one run; its gate was set while checking the healthy hold-out run.
