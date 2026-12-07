# LogPulse training + agent contract

Run everything from `training/`. Outputs land in `../outputs/` (`*_metrics.json`, `*_findings.jsonl`, `models/`).
Colab: `!git clone <your repo>` (or upload the folder), `%cd training`, `!pip -q install scikit-learn pandas pyarrow joblib torch`.

## Rules for everyone
1. Output = `Finding` records from `common.py`. Do not invent fields. Score 0..1, higher = more anomalous.
2. Train on NORMAL only (A, B, C). D is supervised on BGL line labels.
3. Threshold from VAL, metrics on TEST only. Never tune on test.
4. Keep file + line numbers in findings. Ids are only valid inside their own dataset.
5. Report seed variance: rerun 3 seeds, put mean/std in your note to the benchmark owner.

## Findings that change the plan
- **OpenStack loghub: 195 of 198 abnormal sequences are byte-identical to normal ones** (only 24 unique normal sequences).
  Sequence-only detection cannot work there (our run: PR-AUC 0.21 = base rate). Use it only to show this ceiling.
- **OpenStack Kalaki: 0 overlap, F1 0.997** with the LSTM. Looks too clean: each failure type is its own scenario file.
  Treat as an easy benchmark, and validate on raw logs (Agent B) before trusting it.
- AIT `*_train` files hold only 1% of normal data (19 OpenStack sessions). We re-split normal 60/20/20 by id hash.
- HDFS PCA baseline: F1 0.75 (precision 0.60). LSTM should beat it. Try it.

## Person A: OpenStack sequence agent
Script `a_openstack_sequence.py --kalaki` (default loghub shows the ceiling). Model: DeepLog LSTM (`seq_lstm.py`).
Deliver: `A_openstack_seq_kalaki_findings.jsonl` + metrics + model.
Do next: (1) tune hidden size / epochs / MAXLEN, 3 seeds; (2) per-event surprise already in `evidence` (event index);
map event index -> raw line via `outputs/openstack_parsed.parquet` (from B) grouped by instance id;
(3) check calibration: score 0.9 should mean ~90th pct of normal val scores.
Do NOT claim generality from Kalaki alone.

## Person B: OpenStack time-series agent
Script `b_openstack_timeseries.py --raw-dir <dir with openstack_*.log + anomaly_labels>` (Zenodo OpenStack.tar.gz).
Deliver: `openstack_parsed.parquet` (SHARED: everyone's line lookup), `B_openstack_ts_findings.jsonl`, metrics, model.
Do next: (1) check the label source (anomaly_labels format was not verified; script falls back to file-level labels and warns);
(2) compare z-score baseline vs IsolationForest, try PCA/LSTM-AE; (3) add the synthetic CPU/mem/latency metrics later
(not in this script). Verify windows really contain positives in val/test (printed `(n, n_abnormal)`).

B, second script: `python synth_metrics.py` then `python b_synth_detector.py` (synthetic CPU/mem/latency/errors, scenarios
S1-S5, ground truth in `outputs/incidents.json`). Seasonal-residual features + IsolationForest + max-|z| ensemble + 3-minute
sustain rule. Current: minute F1 0.78, all 4 incidents detected before failure (lead 19/42/4/8 min), 0 of 108 decoy minutes alarmed,
~0.38 false-alarm min/hour/service. Metrics are SYNTHETIC; say so. Real-log B (above) stays the honest baseline.
Open: S3 lead is only 4 min; root-cause service must come from the Evaluator (first alarm service is not always root cause).

## Person C: HDFS agent
Script `c_hdfs.py --model pca` (CPU) and `--model lstm` (Colab GPU). Deliver findings + metrics for the better one.
Do next: beat PCA F1 0.75; try event-count + sequence-length features; report precision at recall 0.95.
HDFS also tests generalisation of the approach, not transfer of the model.

## Person D: BGL line agent
Script `d_bgl_line.py --log BGL.log` (Zenodo BGL.tar.gz, 4.7M lines, use `--max-lines` if Colab RAM dies).
Deliver: `D_bgl_line_findings.jsonl` (top 5000 test lines), metrics, model, and `score_lines(texts)` working.
Do next: (1) honest line-level F1 on time-ordered test; (2) ablate context (0 vs 2 previous lines);
(3) BGL is NOT trusted on OpenStack/HDFS lines. For OpenStack localisation the Evaluator uses Agent A's per-event
surprise + template rarity instead. D proves the localisation idea on BGL.
(The synthetic BGL smoke test gave F1 1.0: meaningless, only proves the code runs.)

## Person E: Evaluator agent
No model. Start now with `common.fake_findings()`. Build, in order:
1. Loader: read all `*_findings.jsonl`, group by (dataset, unit/time overlap). Never join across datasets.
2. Fusion (deterministic): per-agent reliability weight = benchmark F1/PR-AUC; combine calibrated scores; flag disagreement
   and investigate it, do not average it away. Down-weight agents with a known ceiling (A on loghub).
3. Delegation: pick top sessions/windows, fetch original lines from `openstack_parsed.parquet`, call localiser.
4. Final diagnosis record: file, session, line numbers, text, scores, evidence, which agents agreed.
5. Add LLM narrative last (free API -> Ollama -> rules), only from cited evidence; validate every cited line exists.

## Person F (benchmark, yours)
Read all `*_metrics.json`; leaderboard per level (session / window / line are separate tables, never one ranking).
Add lead time and false alarms/hour for B once windows have timestamps.
