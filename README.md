# LogPulse: predictive incident intelligence

A multi-agent system that reads system logs, flags anomalies, links related alarms into incidents, predicts likely
failures and recommends preventive actions. Every alert is explained in plain English and backed by the exact log
lines. It runs on free or local AI models, and a person decides what to do.

`DEMO.md` holds the demo script, the measured results and the honest limits. `LogPulse.pptx` is the five-minute deck.

## What is where
- `agents/`: log analysis, evaluator, correlation, prediction, recommendation, grader, service health, question
  answering, live agents. LangGraph orchestrates the workflow (`run_demo.py`) and the question answering (`rag.py`)
- `training/`: the model training scripts (see `training/README.md`)
- `pipeline/`: Vector, Kafka, Elasticsearch and Kibana (`docker-compose.yml`), indexer, setup scripts
- `app/api.py`: backend. `Dashboard_code/*/frontend`: React dashboard
- `lab/`: a small service run in limited containers to record real CPU and memory readings
- `tests/`: run each file with `python tests/<name>.py`

## Not in this repository
Datasets, model outputs, trained models and the `.env` file. A fresh clone shows nothing until you add the data and run
the steps below.

## Out of scope, and kept out
- No full monitoring platform. Kafka, Elasticsearch and Kibana are a single-node local store for the demo.
- No Dynatrace or Grafana integration, no production connection, no Kubernetes or multi-cluster setup.
- Nothing touches shared infrastructure: every port binds to 127.0.0.1.

## Setup
Needs Python 3.12, Node 22, Docker Desktop, and (optional) Ollama with `qwen2.5:7b-instruct`.

    pip install -r requirements-app.txt scipy python-pptx playwright
    pip install torch                        # only to train the sequence models
    cd Dashboard_code/*/frontend && npm ci && cd ../../..

Data (run from the repository root):

    git clone https://github.com/logpai/loghub.git
    git clone https://github.com/ait-aecid/anomaly-detection-log-datasets.git
    bash Dashboard_code/*/scripts/fetch_datasets.sh

Download the full `BGL` and `OpenStack` archives linked from the LogHub README and unpack them to
`data/raw/bgl/BGL.log` and `data/raw/openstack/openstack_{normal1,normal2,abnormal}.log`.

Create `.env` in the root (never commit it):

    GEMINI_API_KEY=            # all three keys are optional; without them Ollama, then rules, are used
    OPENROUTER_API_KEY=
    GROQ_API_KEY=
    ELASTIC_PASSWORD=          # choose your own strong values for these five
    KIBANA_PASSWORD=
    KIBANA_KEY=                # 32 characters or more
    LOGPULSE_WRITER_PASSWORD=
    LOGPULSE_READER_PASSWORD=

## Run
1. Train the models (`training/README.md`); their results go to `outputs/`.
2. Pipeline:

        cd pipeline
        docker compose --env-file ../.env up -d kafka elasticsearch kibana
        python setup_elastic.py && python kibana_dashboard.py
        docker compose --env-file ../.env up -d vector
        python indexer.py
        cd ..

3. Record the lab runs once (about 2 hours), as training, validation and test sets:

        python lab/run_lab.py 8 1 && python lab/run_lab.py 8 9
        LAB_DIR=lab_quiet LAB_PARALLEL=2 python lab/run_lab.py 8 17
        LAB_DIR=lab_test LAB_PARALLEL=2 python lab/run_lab.py 8 33
4. Run every agent: `python agents/run_demo.py --publish`
5. Dashboard and API: `cd pipeline && docker compose --env-file ../.env up -d app`, then open http://127.0.0.1:8000
6. Live agents over Kafka: `python agents/live.py memory_leak`

Everything binds to localhost. TLS is off and there is no login on the dashboard: do not expose it to a network.
