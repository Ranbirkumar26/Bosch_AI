# LogPulse demo (Day 1: anomaly detection)

## Start (from Bosch_AI/, two terminals)
    python -m uvicorn app.api:app --host 127.0.0.1 --port 8000        # terminal 1: backend
    cd Dashboard_code/01a24f45-*/frontend && npm run dev              # terminal 2: dashboard
Open http://127.0.0.1:5173 (team dashboard). http://127.0.0.1:8000 is a plain backup page.
Once only: `python agents/log_agent.py` (about 1 min).

## Pipeline (Docker Desktop running). Data is kept in a Docker volume, so after a reboot only start the containers:
    cd pipeline && docker compose --env-file ../.env up -d
First time (or to reload everything):
    docker compose --env-file ../.env up -d kafka elasticsearch kibana
    python setup_elastic.py                                    # users + Kibana data views
    docker compose --env-file ../.env up -d vector             # 609,820 numbered lines into Kafka
    python indexer.py                                          # Kafka -> Elasticsearch, about 2 min
Kibana: http://127.0.0.1:5601, user `elastic`, password = ELASTIC_PASSWORD in `.env` (never show it on screen).
In Kibana pick Discover > "LogPulse anomalies" and set the time range to 2005-2018 (the logs are historical).

## 3-minute story
1. "These are real LogHub logs: HDFS, OpenStack, BGL." Show dataset cards.
2. "Raw text becomes structured records and keeps its line number." Show raw vs structured, click a line link.
3. "We learn the normal level, then flag departures." BGL tab, trend chart.
4. "Error spikes, new error patterns, early warnings, and harmless volume spikes that we do NOT alarm on." Open one
   High finding, click a cited line.
5. "On BGL we check against its own labels, which the detector never sees: 15 of 16 alert bursts flagged; 69% of flagged
   windows contain real alerts, against 14% of all windows."
6. Ask "Why did error spikes happen?" and "Which services caused most warnings?"
7. "At scale: Vector parses and masks, Kafka buffers and allows replay, Elasticsearch indexes, RAG answers with citations."
   Only say the pipeline is running if the stack cards show it running.

## Honest limits (say them if asked)
- This runs on one laptop on sample files, not a live stream and not 100 GB/day.
- Retrieval is keyword search (no embeddings yet). Counting questions are database aggregations, not the LLM.
- OpenStack template grouping is only about 51% accurate against LogHub's sample (HDFS 100%, BGL 97%).
- Early signals preceded 20 of 39 BGL spikes, not all.
- Lead times of 19/42/4/8 minutes are on SYNTHETIC metrics.
- The VM sequence model result is an early result on an easy dataset.
- Team models: D (BGL line) F1 0.91 on all 4.7M lines, but misses alert types never seen in training. C (HDFS LSTM) F1 0.79
  to 0.84. B (time windows) is weak (F1 0.10): only 10 abnormal windows exist. A is 1.00 on an easy benchmark.
- Multi-line tracebacks are separate lines in the pipeline index (the agent joins them).

## Sizing for 100 GB/day (estimate, not measured)
- Average 1.2 MB/s; plan for 3-5x peaks (about 6 MB/s).
- 30 days = 3 TB raw. Logs often compress about 10x: roughly 300 GB for a compressed raw archive.
- Searchable index: plan on the order of the raw size per copy, so several TB with one replica: a 3+ node Elasticsearch
  cluster with daily indices and a 30-day delete policy.
- Kafka: partitions by service, 2-3 days retention for replay.
None of this retention or clustering is implemented in the demo.

## Explainability (XAI): what to say
- "Every anomaly says what happened in English, why it was flagged, and what it could point to."
- Why flagged: seen vs usual vs alarm level, which event types drive it, and a counterfactual ("without this event it
  would not have alarmed"). These are the detector's own numbers, so they are exact.
- Sequence model: shows what it expected instead of what happened. Line model: shows the words that pushed the score.
- What it points to: a rule list we wrote (`agents/causes.json`), or an LLM guess marked unverified. It is a pointer,
  not a proven root cause. Do not say "the system found the root cause".

## If asked "why Elasticsearch, the plan said OpenSearch?"
"Both fit the same pipeline. We chose Elasticsearch for Kibana's observability and security views and built-in user
security." Our demo uses the free tier: Elastic's machine-learning anomaly detection is paid, so detection is our own.
TLS is off because everything runs on localhost.

## Day 2: correlate, predict, recommend
    python agents/correlation.py && python agents/prediction.py        # about 1 min; then restart the backend
    python pipeline/indexer.py                                         # publishes incidents and risk to Kafka + Elasticsearch

Story: Risk Forecast > Synthetic scenarios (warnings 3-26 min before scripted failures) > Incidents > Synthetic scenarios
(nova-scheduler fails first, api and compute follow) > actions with "why" and "not known".

Say honestly:
- Real BGL: the model beats the simple baselines (PR-AUC 0.064 against 0.012) but is NOT reliable: precision about 1%,
  High-risk forecasts came true 1 of 4, and it never warned while a server was still silent. Warned before 24 of 62 failures.
- Synthetic: warned before 9 of 18 failures, typically 14 minutes ahead, few false alarms. Synthetic data.
- Correlation: 16 of 16 scripted incidents grouped with the right root cause. Same generator and a hand-written
  service dependency map, so it is a check of the logic, not of real-world accuracy.
- OpenStack and HDFS forecasts are a trend rule and are marked NOT VALIDATED.
- Actions are suggestions for a person. Nothing is executed.

## Live lab: real CPU and memory readings (Risk Forecast > "Live lab")
    python agents/prediction_lab.py        # recordings: data/lab (train), lab_quiet (choose), lab_test (test)
BGL has no CPU/memory readings, so we recorded our own: a toy service in limited containers, faults started on purpose.
48 FRESH test runs, recorded after the fixes below, logs only -> logs + CPU/memory:
- failures warned in advance: 15 of 31 -> 23 of 31; memory leak 0 of 8 -> 8 of 8.
- sudden crash: 0 of 8 both ways. It gives no warning and we do not claim one.
- false alarms in healthy runs: 3 of 17. Before the fixes it was 9 of 18. Two causes found and fixed: our test service
  logged an idle second as "1000 ms", and a harmless memory-hungry job looked like a leak.
- a second service shape never trained on (24 runs): 12 of 16 warned, no false alarm in 8 healthy runs.
- memory-full guess: typically within 1 s, only because our leak grows evenly. A response-time guess was tried and
  dropped: its error (about 10 s) is bigger than the warning itself (about 7 s).
One line to say: "Metrics turn memory leaks from invisible into predictable; they do not help with sudden crashes."

## Day 2 Milestone 2: end-to-end demo (5 minutes)
Before the review (about 4 minutes): `python agents/run_demo.py` (add `--publish` if Docker is running), restart the
backend, open http://127.0.0.1:5173. Do not run it during the talk.

1. Workflow strip (30 s): "Raw logs go in on the left, actions come out on the right. Each box is one agent, with what it
   produced and how long it took in the last full run."
2. Live replay > Memory leak > Play (90 s): "The logs say nothing at all. The memory reading climbs, the agent raises an
   alarm with its reason and an action, and about half a minute later the container is killed."
3. Live replay > Sudden crash (20 s): "No warning. A sudden crash gives no earlier sign, and we do not pretend it does."
4. Real logs (BGL) tab (90 s): first say "We picked this case because it came true; 1 of the 8 strongest forecasts did."
   Then walk cards 1 to 6, press Confirm on card 4 (human in the loop; recorded, not used to retrain). Say: "Errors were already loud here, so this forecasts that trouble
   continues on that server; it came true 6 minutes later. Overall BGL precision is only about 1%."
5. Ask the Logs: "What will fail next?" (30 s).

Say honestly: the replay is a recorded run, not live; the lab service is a toy and the faults were triggered on purpose;
3 of 17 healthy lab runs still had a false alarm; in the batch path the agents run in sequence (a LangGraph graph) and
exchange files, only the live lab path runs them as separate services.

Team models in correlation: D (BGL lines) and C (HDFS blocks) now feed the Correlation Agent; only models that pass the
Evaluator's trust gate. Incidents show "found by". Good example (Incidents > BGL): about a thousand I/O nodes lost their
link to the same address within 3 minutes, found from D's lines. A is not connected (its logs have no timestamps), B on
real OpenStack fails the trust gate. D's results file holds only 5,000 flagged lines.

## Elasticsearch: what we use
- Full-text search with highlighting inside Ask the Logs ("Found by Elasticsearch full-text search"), counts, users/roles.
- Kibana dashboard "LogPulse overview": http://127.0.0.1:5601/app/dashboards#/view/logpulse-overview
  (create: `python pipeline/setup_elastic.py && python pipeline/kibana_dashboard.py`).
- Lifecycle policy `logpulse-30d` (roll over daily, delete after 30 days) manages the live data stream
  `logs-logpulse-live`. The historical `logs` index has no policy on purpose: its age would delete the demo data.
  We have NOT watched a deletion happen (it takes 30 days). One node, no replicas.
- Anomaly detection, root cause, explanations and the assistant are ours, not Elastic's paid features.

## Live agents over Kafka
    python agents/live.py memory_leak        # then open dashboard > "Live (Kafka)"
Collector, detector, predictor, correlator, recommender and archiver are separate processes. Lab service only.

## Survives a reboot
    cd pipeline && docker compose --env-file ../.env up -d app      # dashboard + API on http://127.0.0.1:8000

## The BGL attempt
- Gradient boosting and more history features were tried, chosen on validation only; neither beat the current model.
- Correlation on synthetic data gives 16 of 16 even with only the service link found in real logs (api <-> compute).

## Why the two weak results are weak (measured)
**Real BGL forecast**
- 33 of the 62 failures in the test period started in hours when 5 or more midplanes failed together (a shared file
  system mount). 15 of the 28 failure hours had almost no warning anywhere in the system during the 3 hours before.
- 32 of 62 failures had no warning on that midplane in the previous 3 hours.
- The test failures are nearly all one kind (62 of 65), and the validation period had only one of that kind, so the
  alarm level was set on different failures. Failures also became much rarer (1.35% of hours, later 0.16%).
- So the limit is mostly the data: much of it gives no earlier sign.

**Lab false alarms (the 17 seen before the fix, all explained)**
- 9: a bug in our test service: a second in which no request arrived was logged as "1000 ms". Fixed.
- 8: a harmless job that takes a lot of memory looked like a leak.

Person E (Evaluator) is now covered by us; nothing is waiting to be merged.

## Stretch goals (where to click)
- Root cause with evidence graph: Incidents section, and BGL story card 3.
- Time to failure: Replay or Live tab, "memory full in about N s" (straight-line guess).
- Natural language: Ask the Logs, "What's wrong with my logs?".
- Service health and risk: tiles under the agent strip (status covers the last 7 days of the data).
- Agent framework: LangGraph runs the workflow (`agents/run_demo.py`) and the question answering (`agents/rag.py`).
  The live agents are separate processes talking over Kafka. CrewAI is not used.

## The brief: scenarios, data, scope
Show it in Evaluator > "Brief coverage" (`agents/coverage.py` reads every number from `outputs/`).
- Errors rising before a failure: partial. The lab shows it; the real BGL forecast is weak.
- CPU/memory rising: covered in the lab, with faults we injected.
- One root cause behind many services: covered on scripted incidents; real logs have no root-cause labels.
- Response-time spike before an outage: covered in the lab.
- Normal spikes versus anomalies: partial. 33 quiet BGL volume spikes, 1 held real alerts; 2 of 8 lab bursts raised a
  false alarm.
- Data: HDFS (2,000-line sample for the log agent, full set for team model C), BGL (400,000 lines), OpenStack. None of
  them has CPU or memory readings.
- Out of scope, kept out: monitoring platform, Dynatrace/Grafana, production link, Kubernetes, shared infrastructure.

