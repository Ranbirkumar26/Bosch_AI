from pathlib import Path


def test_synthetic_dataset_and_evaluation_flow(client) -> None:
    dataset_resp = client.post(
        "/api/datasets/synthetic",
        json={"scenario": "openstack_kalaki", "lineCount": 120, "seed": 7},
    )
    assert dataset_resp.status_code == 200
    dataset_id = dataset_resp.json()["id"]

    explore_resp = client.get(f"/api/datasets/{dataset_id}/explore")
    assert explore_resp.status_code == 200
    exploration = explore_resp.json()
    assert "severity" in exploration["fields"]
    assert "severities" in exploration
    assert exploration["services"]

    eval_resp = client.post("/api/evaluations", json={"datasetId": dataset_id, "topK": 5})

    assert eval_resp.status_code == 200
    payload = eval_resp.json()
    assert payload["findings"]
    assert payload["trends"]
    assert payload["risks"]
    assert all("lineStart" in item and "lineEnd" in item for item in payload["findings"])


def test_upload_rejects_empty_file(client) -> None:
    response = client.post("/api/datasets/upload", files={"file": ("empty.log", b"")})

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "empty_file"


def test_upload_fixture_flow(client, fixture_root: Path) -> None:
    content = (fixture_root / "injection_corpus.log").read_bytes()
    dataset_resp = client.post("/api/datasets/upload", files={"file": ("injection_corpus.log", content)})
    assert dataset_resp.status_code == 200

    eval_resp = client.post("/api/evaluations", json={"datasetId": dataset_resp.json()["id"], "topK": 5})
    assert eval_resp.status_code == 200
    assert eval_resp.json()["summary"]["findingCount"] >= 1


def test_missing_external_import_returns_structured_error(client) -> None:
    response = client.post("/api/datasets/import", json={"source": "openstack_kalaki", "maxLines": 100})

    assert response.status_code in {200, 404}
    if response.status_code == 404:
        assert response.json()["detail"]["code"] == "dataset_not_found"


def test_milestone_dashboard_reads_loghub_samples(client) -> None:
    for dataset_id in ("hdfs", "openstack", "bgl"):
        response = client.get(f"/api/milestone1/{dataset_id}")
        assert response.status_code == 200
        payload = response.json()

        assert payload["dataset"]["id"] == dataset_id
        assert payload["summary"]["totalLogLines"] == 2000
        assert payload["summary"]["uniqueServicesComponents"] >= 1
        assert len(payload["rawStructuredSamples"]) == 5
        assert {"timestamp", "component", "eventId", "content"} <= set(payload["rawStructuredSamples"][0])
        assert payload["keyServices"]
        assert payload["topWarningErrorEvents"]
        assert payload["trends"]
        assert [tier["name"] for tier in payload["architecture"]] == ["Book", "Page", "Line"]
        assert [tool["name"] for tool in payload["productionToolchain"]] == [
            "Vector",
            "Kafka",
            "OpenSearch",
            "RAG",
        ]
