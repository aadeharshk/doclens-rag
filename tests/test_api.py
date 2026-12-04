from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_health_builds_default_index():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["chunks"] > 0


def test_retrieval_only_query_returns_cited_sources_and_latency():
    r = client.post("/query", json={"question": "How many paid leave days per year?", "generate_answer": False})
    body = r.json()
    assert r.status_code == 200
    assert body["answer"] is None and len(body["sources"]) == 4
    assert any("Leave Policy" in s["label"] for s in body["sources"])
    assert body["retrieval_ms"] >= 0


def test_upload_replaces_index_and_validates_input():
    r = client.post("/documents", files={"files": ("note.txt", b"## Wifi\nThe office wifi password rotates every Monday.", "text/plain")})
    assert r.status_code == 200 and r.json()["files"] == ["note.txt"]
    top = client.post("/query", json={"question": "When does the wifi password change?", "generate_answer": False}).json()
    assert "Monday" in top["sources"][0]["text"]
    assert client.post("/query", json={"question": "hi", "mode": "bad"}).status_code == 422
    assert client.post("/documents", files={"files": ("x.exe", b"..", "application/octet-stream")}).status_code == 415


def test_metrics_reports_latency_percentiles():
    m = client.get("/metrics").json()
    assert m["requests"] >= 1 and m["retrieval_latency_ms"]["p50"] is not None
