# LogPulse

Predictive incident intelligence MVP for historical logs. The day-1 build focuses on anomaly localisation:

```text
log collection -> suspicious session/window -> exact lines -> evidence-backed diagnosis
```

## Run locally

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pytest
uvicorn backend.app.api.main:app --reload
```

In another shell:

```bash
cd frontend
npm install
npm run dev
```

Backend API runs at `http://127.0.0.1:8000`. Frontend runs at `http://127.0.0.1:5173`.

## Dataset imports

Synthetic fixtures work immediately. To fetch external data targets:

```bash
./scripts/fetch_datasets.sh
```

The app looks under `data/external` for LogHub/AIT/OpenStack files. If not present, import endpoints return a structured error and the synthetic fixtures still work.
