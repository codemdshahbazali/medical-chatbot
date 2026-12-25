import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from support import (
    build_indexes,
    doc,
    local_client,
    local_settings,
    use_fake_models,
    use_pipeline,
    write_pdf,
)

from medical_chatbot import main
from medical_chatbot.config import Settings

client = TestClient(main.app)

SNAPSHOT = Path(__file__).parent / "snapshots" / "openapi.json"


def failing(question, top_n=None):
    raise RuntimeError("secret detail")


def test_openapi_schema_matches_snapshot():
    assert main.app.openapi() == json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_health():
    response = client.get("/health")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_retrieve_returns_documents_and_passes_top_n(monkeypatch):
    calls = []

    def retrieve(question, top_n=None):
        calls.append((question, top_n))
        return [doc("text", 2)]

    use_pipeline(monkeypatch, retrieve)

    response = client.post(
        "/api/retrieve", json={"query": " cough ", "top_n": 3})

    assert response.status_code == 200
    [result] = response.json()
    assert result["page_content"] == "text"
    assert result["metadata"]["page_number"] == 2
    assert calls == [("cough", 3)]


def test_ask_returns_answer_and_sources(monkeypatch):
    use_pipeline(monkeypatch, lambda q: [doc("text", 2)])

    response = client.post("/api/ask", json={"question": "q"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Rest",
        "source_pages": [{"file": "a.pdf", "page": 2}],
    }


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/retrieve", {"query": "   "}),
        ("/api/retrieve", {"query": "q", "top_n": 0}),
        ("/api/retrieve", {"query": "q", "top_n": 21}),
        ("/api/ask", {"question": ""}),
        ("/api/ask", {"question": "x" * 1001}),
        ("/api/ask", {}),
    ],
)
def test_rejects_invalid_input(path, body):
    assert client.post(path, json=body).status_code == 422


@pytest.mark.parametrize(
    ("path", "field", "detail"),
    [
        (
            "/api/retrieve",
            "query",
            "The retrieval service is currently unavailable.",
        ),
        ("/api/ask", "question", "The answer service is currently unavailable."),
    ],
)
def test_failures_give_503_without_leaking_details(
    monkeypatch, caplog, path, field, detail
):
    use_pipeline(monkeypatch, failing)

    response = client.post(path, json={field: "private question"})

    assert (response.status_code, response.json()) == (503, {"detail": detail})
    assert "RuntimeError" in caplog.text
    assert "secret detail" not in caplog.text
    assert "private question" not in caplog.text


def test_ingest_builds_indexes_and_reloads_them(monkeypatch, tmp_path):
    use_fake_models(monkeypatch)
    client = local_client(lambda: local_settings(tmp_path))

    write_pdf(tmp_path / "data" / "a.pdf", ["Asthma inhaler"])
    response = client.post("/api/ingest")
    assert response.status_code == 200
    assert response.json() == {
        "number_of_chunks": 1,
        "message": "1 chunks ingested successfully.",
    }
    first = client.post("/api/retrieve", json={"query": "Anemia iron"}).json()
    assert [result["page_content"].strip() for result in first] == [
        "Asthma inhaler"]

    write_pdf(tmp_path / "data" / "b.pdf", ["Anemia iron"])
    assert client.post("/api/ingest").json()["number_of_chunks"] == 2
    second = client.post("/api/retrieve", json={"query": "Anemia iron"}).json()
    assert second[0]["page_content"].strip() == "Anemia iron"


def test_starts_without_an_index_and_works_once_it_exists(monkeypatch, tmp_path):
    use_fake_models(monkeypatch)
    write_pdf(tmp_path / "data" / "a.pdf", ["Asthma inhaler"])
    client = local_client(lambda: local_settings(tmp_path))

    assert client.get("/health").status_code == 200
    assert client.post("/api/ask", json={"question": "q"}).status_code == 503
    stream = client.post("/api/ask/stream", json={"question": "q"}).text
    assert stream.index("event: status") < stream.index("event: error")

    client.post("/api/ingest")
    assert client.post("/api/ask", json={"question": "q"}).json() == {
        "answer": "Rest",
        "source_pages": [{"file": "a.pdf", "page": 1}],
    }


def test_missing_api_key_gives_503_until_it_is_set(monkeypatch, tmp_path):
    use_fake_models(monkeypatch)
    build_indexes([doc("Asthma inhaler")], tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY")
    client = local_client(lambda: Settings(app_home=tmp_path))

    assert client.post("/api/ask", json={"question": "q"}).status_code == 503

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert client.post("/api/ask", json={"question": "q"}).status_code == 200
