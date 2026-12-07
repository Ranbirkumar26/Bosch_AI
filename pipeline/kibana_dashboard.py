"""One Kibana dashboard over the indices we already fill: "LogPulse overview".
    python pipeline/kibana_dashboard.py      (after setup_elastic.py made the data views; password from .env, never printed)
"""
import base64
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from llm_client import load_env  # noqa: E402

load_env()
KB = "http://127.0.0.1:5601"


def panel(key, title, index, field, kind="pie", query="", size=10):
    """one classic Kibana visualisation: count of records split by a field."""
    aggs = [{"id": "1", "type": "count", "schema": "metric", "params": {}},
            {"id": "2", "type": "terms", "schema": "bucket" if kind == "table" else "segment",
             "params": {"field": field, "size": size, "order": "desc", "orderBy": "1"}}]
    params = {"pie": {"type": "pie", "addTooltip": True, "addLegend": True, "legendPosition": "right", "isDonut": True,
                      "labels": {"show": True, "values": True, "last_level": True, "truncate": 100}},
              "table": {"perPage": size, "showPartialRows": False, "showTotal": False, "percentageCol": ""}}[kind]
    return {"type": "visualization", "id": f"logpulse-{key}",
            "attributes": {"title": title, "uiStateJSON": "{}", "description": "",
                           "visState": json.dumps({"title": title, "type": kind, "aggs": aggs, "params": params}),
                           "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(
                               {"query": {"language": "kuery", "query": query}, "filter": [],
                                "indexRefName": "kibanaSavedObjectMeta.searchSourceJSON.index"})}},
            "references": [{"name": "kibanaSavedObjectMeta.searchSourceJSON.index", "type": "index-pattern", "id": index}]}


PANELS = [
    panel("severity", "Log records by severity", "logs", "severity"),
    panel("errors", "Services with the most errors", "logs", "service", "table", 'severity : ("ERROR" or "FATAL")'),
    panel("findings", "Anomalies by type", "findings", "type"),
    panel("incidents", "Incidents by kind of cause", "incidents", "category"),
    panel("risk", "Risk forecasts by tier", "risk", "tier"),
    panel("causes", "What anomalies could point to", "findings", "category", "table"),
]


def dashboard():
    layout, refs = [], []
    for i, p in enumerate(PANELS):
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, p["id"]))
        layout.append({"panelIndex": key, "type": "visualization", "panelRefName": f"panel_{key}", "embeddableConfig": {},
                       "gridData": {"x": (i % 2) * 24, "y": (i // 2) * 15, "w": 24, "h": 15, "i": key}})
        refs.append({"name": f"{key}:panel_{key}", "type": "visualization", "id": p["id"]})
    return {"type": "dashboard", "id": "logpulse-overview",
            "attributes": {"title": "LogPulse overview", "description": "Logs, anomalies, incidents and risk (historical data)",
                           "panelsJSON": json.dumps(layout), "optionsJSON": json.dumps({"useMargins": True}),
                           "timeRestore": True, "timeFrom": "2005-01-01T00:00:00.000Z", "timeTo": "now",
                           "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"language": "kuery", "query": ""}, "filter": []})}},
            "references": refs}


def main():
    ndjson = "\n".join(json.dumps(o) for o in [*PANELS, dashboard()])
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"logpulse.ndjson\"\r\n"
            f"Content-Type: application/ndjson\r\n\r\n{ndjson}\r\n--{boundary}--\r\n").encode()
    auth = "Basic " + base64.b64encode(f"elastic:{os.environ['ELASTIC_PASSWORD']}".encode()).decode()
    req = urllib.request.Request(KB + "/api/saved_objects/_import?overwrite=true", body,
                                 {"Authorization": auth, "kbn-xsrf": "logpulse", "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read())
    if not res["success"]:
        raise SystemExit(f"import failed: {[(e['id'], e['error']['type']) for e in res.get('errors', [])]}")
    print(f"imported {res['successCount']} objects: {KB}/app/dashboards#/view/logpulse-overview")


if __name__ == "__main__":
    main()
