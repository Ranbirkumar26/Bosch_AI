"""One-time: set Kibana's password, create a write-only-ish indexer user and a read-only API user, add Kibana data views.
    python pipeline/setup_elastic.py        (passwords come from .env, never printed)
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from llm_client import load_env  # noqa: E402

load_env()
ES, KB = "http://127.0.0.1:9200", "http://127.0.0.1:5601"
AUTH = "Basic " + base64.b64encode(f"elastic:{os.environ['ELASTIC_PASSWORD']}".encode()).decode()


def call(url, method="GET", body=None, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None,
                                 {"Authorization": AUTH, "Content-Type": "application/json", **(headers or {})}, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def wait(url, what, seconds=240):
    end = time.time() + seconds
    while time.time() < end:
        try:
            call(url)
            return
        except Exception:
            time.sleep(4)
    raise SystemExit(f"{what} did not come up in {seconds}s")


wait(ES + "/_cluster/health", "Elasticsearch")
call(ES + "/_security/user/kibana_system/_password", "POST", {"password": os.environ["KIBANA_PASSWORD"]})
NAMES = ["logs", "findings", "incidents", "risk"]
for role, privs in (("logpulse_writer", ["create_index", "write", "read", "maintenance", "view_index_metadata"]),
                    ("logpulse_reader", ["read", "view_index_metadata"])):
    call(f"{ES}/_security/role/{role}", "PUT", {"indices": [{"names": NAMES, "privileges": privs}]})
    call(f"{ES}/_security/user/{role}", "PUT", {"password": os.environ[role.upper() + "_PASSWORD"], "roles": [role]})
print("Elasticsearch users ready")
if "--no-kibana" in sys.argv:
    raise SystemExit
try:
    wait(KB + "/api/status", "Kibana")
    for name, title in (("logs", "LogPulse logs"), ("findings", "LogPulse anomalies"), ("incidents", "LogPulse incidents"), ("risk", "LogPulse risk forecasts")):
        try:
            call(KB + "/api/data_views/data_view", "POST",
                 {"data_view": {"id": name, "title": name, "name": title, "timeFieldName": "@timestamp"}, "override": True},
                 {"kbn-xsrf": "logpulse"})
        except urllib.error.HTTPError as e:
            print("data view", name, "HTTP", e.code)
    print("Kibana ready: http://127.0.0.1:5601  (user: elastic, password: ELASTIC_PASSWORD in .env)")
except SystemExit as e:
    print(e, "- run this script again later for the data views")
