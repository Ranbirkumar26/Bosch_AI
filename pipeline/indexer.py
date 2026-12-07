"""Kafka (structured.logs) -> Drain3 EventId/EventTemplate -> OpenSearch Elasticsearch index `logs`. Then findings -> `anomaly.findings`.
    python pipeline/indexer.py            # consumes until the topic is quiet for 20 s
Document id = dataset|file|lineNumber, so replaying the topic never duplicates lines.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from kafka import KafkaConsumer, KafkaProducer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
import log_agent as L  # noqa: E402
from llm_client import load_env  # noqa: E402

load_env()

OS_URL, KAFKA = "http://127.0.0.1:9200", "127.0.0.1:9092"
KW = {"type": "keyword"}
MAPPING = {"settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "5s"},
           "mappings": {"properties": {"dataset": KW, "file": KW, "service": KW, "severity": KW, "EventId": KW, "host": KW,
                                       "lineNumber": {"type": "integer"}, "lineStart": {"type": "integer"}, "lineEnd": {"type": "integer"},
                                       "timestamp": {"type": "date"}, "content": {"type": "text"},
                                       # ECS names, so Kibana's Logs/Observability and Security views understand the data
                                       "@timestamp": {"type": "date"}, "message": {"type": "text"},
                                       "log": {"properties": {"level": KW}}, "raw": {"type": "text", "index": False},
                                       "EventTemplate": {"type": "text", "fields": {"kw": {"type": "keyword", "ignore_above": 512}}}}}}


def http(method, path, body=None, ctype="application/json"):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    auth = base64.b64encode(f"logpulse_writer:{os.environ['LOGPULSE_WRITER_PASSWORD']}".encode()).decode()
    req = urllib.request.Request(OS_URL + path, data, {"Content-Type": ctype, "Authorization": "Basic " + auth}, method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"{}")


def bulk(index, docs):
    body = "".join(json.dumps({"index": {"_index": index, "_id": i}}) + "\n" + json.dumps(d) + "\n" for i, d in docs)
    for attempt in range(5):
        try:
            r = http("POST", "/_bulk", body.encode(), "application/x-ndjson")
            if r.get("errors"):
                bad = [x["index"]["error"] for x in r["items"] if x["index"].get("error")][:2]
                raise RuntimeError(f"bulk errors: {bad}")
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503) or attempt == 4:
                raise
            time.sleep(2 ** attempt)                                   # back-pressure from OpenSearch


def publish_day2(producer):
    """Correlation and Prediction Agent outputs -> Kafka topics `incidents`, `risk.predictions` and Elasticsearch."""
    extra = {"incidents": [], "risk": []}
    for p in sorted((ROOT / "outputs" / "incidents_corr").glob("*.json")):
        if p.stem != "metrics":
            for i in json.load(open(p, encoding="utf-8")):
                extra["incidents"].append((i["id"], {**i, "@timestamp": i["start"].replace(" ", "T")}))
    for p in sorted((ROOT / "outputs" / "risk").glob("*.json")):
        r = json.load(open(p, encoding="utf-8"))
        for n, f in enumerate(r["forecasts"], 1):
            doc = {**f, "dataset": r["dataset"], "validated": r["validated"]}
            if f["at"][:2] == "20":                                   # lab runs are timed in seconds, not calendar dates
                doc["@timestamp"] = f["at"][:19].replace(" ", "T")
            extra["risk"].append((f"{r['dataset']}-{n}", doc))
    for index, docs in extra.items():
        flat = {"dynamic": False, "properties": {"@timestamp": {"type": "date"}, "dataset": KW, "severity": KW, "tier": KW, "server": KW,
                                                 "root_cause": KW, "category": KW, "summary": {"type": "text"}}}
        try:
            http("PUT", f"/{index}", {"settings": {"number_of_replicas": 0}, "mappings": flat})
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
        for _, d in docs:
            producer.send("incidents" if index == "incidents" else "risk.predictions", d)
        if docs:
            bulk(index, docs)
        print(f"published {len(docs)} {index} documents")
    producer.flush()


def main():
    for index, body in (("logs", MAPPING), ("findings", {"settings": {"number_of_replicas": 0},
                                "mappings": {"dynamic": False, "properties": {
                                    "@timestamp": {"type": "date"}, "dataset": KW, "type": KW, "severity": KW, "service": KW,
                                    "server": KW, "reason": {"type": "text"}, "category": KW, "cause": {"type": "text"}}}})):
        try:
            http("PUT", f"/{index}", body)
        except urllib.error.HTTPError as e:
            if e.code != 400:                                          # 400 = already exists
                raise
    consumer = KafkaConsumer("structured.logs", bootstrap_servers=KAFKA, group_id=os.environ.get("INDEXER_GROUP", "indexer"), auto_offset_reset="earliest",
                             enable_auto_commit=False, max_poll_records=5000,
                             value_deserializer=lambda b: json.loads(b))
    miners, batch, total, t0 = {}, [], 0, time.time()

    def flush():
        nonlocal batch, total
        if batch:
            bulk("logs", batch)
            consumer.commit()                                          # commit only after OpenSearch has the batch
            total += len(batch)
            batch = []

    def records():
        """explicit poll loop: flush + commit only between polls, so an offset is never committed before it is stored."""
        quiet = 0.0
        while quiet < 20:
            polled = consumer.poll(timeout_ms=2000)
            quiet = 0 if polled else quiet + 2
            for msgs in polled.values():
                yield from msgs
            flush()

    for msg in records():
        d = msg.value
        d.pop("message", None); d.pop("source_type", None); d.pop("host_name", None)
        d["severity"] = L.SEV.get(d.get("severity"), d.get("severity") or "UNPARSED")
        if d.get("parsed"):
            tm = miners.setdefault(d["dataset"], L.miner(d["dataset"]))
            r = tm.add_log_message(d["content"])
            d["EventId"], d["EventTemplate"] = f"E{r['cluster_id']}", r["template_mined"]
        if not str(d.get("timestamp", "")).startswith(("19", "20")):
            d.pop("timestamp", None)
        d["message"], d["log"] = d["content"], {"level": str(d["severity"]).lower()}
        if d.get("timestamp"):
            d["@timestamp"] = d["timestamp"]
        batch.append((f"{d['dataset']}|{d['file']}|{d['lineNumber']}", d))
        if len(batch) >= 5000:                                          # large polls: store early, commit after the poll
            bulk("logs", batch)
            total += len(batch)
            batch = []
    http("POST", "/logs/_refresh")
    secs = time.time() - t0
    print(f"indexed {total} this run in {secs:.0f}s; index now holds {http('GET', '/logs/_count')['count']} documents")

    producer = KafkaProducer(bootstrap_servers=KAFKA, value_serializer=lambda o: json.dumps(o).encode())
    docs = []
    for p in sorted((ROOT / "outputs" / "log_agent").glob("*.json")):
        s = json.load(open(p, encoding="utf-8"))
        for f in s["findings"]:
            doc = {**f, "dataset": s["dataset"], "@timestamp": f["window_start"].replace(" ", "T"),
                   "category": f["points_to"]["category"], "cause": f["points_to"]["cause"]}
            producer.send("anomaly.findings", doc)
            docs.append((f["id"], doc))
    producer.flush()
    if docs:
        bulk("findings", docs)
    publish_day2(producer)
    print(f"published {len(docs)} findings to Kafka anomaly.findings and Elasticsearch")


if __name__ == "__main__":
    main()
