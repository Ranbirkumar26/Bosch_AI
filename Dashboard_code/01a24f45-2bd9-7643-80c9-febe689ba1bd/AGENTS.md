# LogPulse Project Notes

## Decision log

- 2026-12-07: Day-1 goal is a working anomaly-localisation MVP, not deep model research.
- 2026-12-07: Backend shell is FastAPI, frontend shell is React/Vite.
- 2026-12-07: Five agents are internal model-service wrappers: OpenStack sequence, OpenStack time-series, HDFS session, BGL line localizer, and Evaluator.
- 2026-12-07: Ingest and parser are modules, not agents.
- 2026-12-07: Real datasets are primary integration targets: OpenStack/Kalaki, HDFS, and BGL. Synthetic data is retained for fixtures, demo fallback, and CPU/memory/latency trends.
- 2026-12-07: Line-number preservation is mandatory. Every finding must include `lineStart` and `lineEnd`.
- 2026-12-07: LLM narrative is optional and evidence-only. It must never decide anomaly status.

## Deferred features

- "Full deep learning model training for OpenStack, HDFS and BGL."
- "Live production integration."
- "Grafana, Dynatrace or Kubernetes integration."
- "Long-running model registry and benchmark dashboard."
- "Embedding-based semantic log retrieval."
- "Multi-user auth and persistence beyond day-1 local JSON/in-memory state."
