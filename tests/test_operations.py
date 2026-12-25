import logging

import pytest
from support import (
    build_indexes,
    doc,
    local_client,
    local_settings,
    stored_vectors,
    use_fake_models,
    write_pdf,
)

from medical_chatbot import models
from medical_chatbot.request_logging import add_request_id


@pytest.fixture
def client(monkeypatch, tmp_path):
    use_fake_models(monkeypatch)
    return local_client(lambda: local_settings(tmp_path))


def failing_embeddings(settings):
    raise RuntimeError("secret detail")


def test_reingesting_removes_outdated_chunks(client, tmp_path):
    write_pdf(tmp_path / "data" / "old.pdf", ["Asthma inhaler", "Anemia iron"])
    client.post("/api/ingest")
    (tmp_path / "data" / "old.pdf").unlink()
    write_pdf(tmp_path / "data" / "new.pdf", ["Migraine triptan"])

    client.post("/api/ingest")

    [text] = stored_vectors(tmp_path)["documents"]
    assert text.strip() == "Migraine triptan"


def test_ingesting_nothing_keeps_the_existing_indexes(client, tmp_path):
    build_indexes([doc("Asthma inhaler")], tmp_path)

    response = client.post("/api/ingest")

    assert response.status_code == 500
    assert "existing indexes were kept" in response.json()["detail"]
    assert len(stored_vectors(tmp_path)["ids"]) == 1
    assert client.get("/ready").status_code == 200


def test_rejects_a_second_ingestion_while_one_is_running(client):
    with client.app.state.ingest_lock:
        response = client.post("/api/ingest")

    assert response.status_code == 409
    assert response.json() == {"detail": "Ingestion is already running."}


def test_failed_ingestion_hides_details_and_can_be_retried(
    client, monkeypatch, tmp_path, caplog
):
    write_pdf(tmp_path / "data" / "a.pdf", ["Asthma inhaler"])
    with monkeypatch.context() as patch:
        patch.setattr(models, "create_embeddings", failing_embeddings)
        response = client.post("/api/ingest")

    assert response.status_code == 500
    assert "RuntimeError" in caplog.text
    assert "secret detail" not in response.text + caplog.text
    assert client.post("/api/ingest").status_code == 200


def test_ready_only_once_the_indexes_exist(client, tmp_path):
    assert client.get("/ready").status_code == 503
    assert not (tmp_path / "DB").exists()

    build_indexes([doc("Asthma inhaler")], tmp_path)

    assert client.get("/ready").json() == {"status": "ready"}


@pytest.mark.parametrize("path", ["/health", "/chat", "/missing"])
def test_every_response_has_its_own_request_id(client, path):
    first, second = (client.get(
        path).headers["x-request-id"] for _ in range(2))

    assert len(first) == 32
    assert first != second


@pytest.mark.parametrize(
    ("sent", "kept"), [("trace-1.a_B", True),
                       ("bad id", False), ("x" * 65, False)]
)
def test_keeps_only_safe_incoming_request_ids(client, sent, kept):
    response = client.get("/health", headers={"X-Request-ID": sent})

    assert (response.headers["x-request-id"] == sent) is kept


@pytest.mark.parametrize("path", ["/api/ask", "/api/ask/stream"])
def test_log_records_carry_the_request_id(client, path):
    seen = []

    def record_id(record):
        add_request_id(record)
        seen.append(record.request_id)
        return True

    logger = logging.getLogger("medical_chatbot.api.chat")
    logger.addFilter(record_id)
    try:
        client.post(path, json={"question": "q"},
                    headers={"X-Request-ID": "trace"})
    finally:
        logger.removeFilter(record_id)

    assert seen == ["trace"]


def test_query_model_has_a_timeout(tmp_path):
    model = models.create_query_model(local_settings(tmp_path))

    assert model.request_timeout == 30
