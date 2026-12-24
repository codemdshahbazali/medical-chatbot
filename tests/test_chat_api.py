import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from agent.answer_generation import AnswerGenerator
from app import main

client = TestClient(main.app)


def use_retriever(monkeypatch, retrieve):
    generator = AnswerGenerator(
        retrieve, FakeListChatModel(responses=["Rest"]))
    monkeypatch.setattr(main, "get_answer_generator", lambda: generator)


def events(response):
    parsed = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        parsed.append((fields["event"], json.loads(fields["data"])))
    return parsed


def test_chat_page_links_assets_and_sets_csp():
    response = client.get("/chat")

    assert response.status_code == 200
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert "static/js/index.js" in response.text


@pytest.mark.parametrize("path", ["css/index.css", "js/index.js", "js/theme.js"])
def test_serves_static_assets(path):
    assert client.get(f"/static/{path}").status_code == 200


def test_home_route_is_unchanged():
    assert client.get("/").json() == {
        "message": "Welcome to RAG based Medical Chatbot"
    }


def test_streams_answer_events(monkeypatch):
    doc = Document(page_content="text", metadata={
                   "page_number": 2, "source": "a.pdf"})
    use_retriever(monkeypatch, lambda q: [doc])

    response = client.post("/api/ask/stream", json={"question": "q"})

    assert response.headers["content-type"].startswith("text/event-stream")
    received = events(response)
    assert received[0] == ("status", "searching")
    assert received[1] == (
        "passages", [{"file": "a.pdf", "page": 2, "text": "text"}])
    assert "".join(data for name, data in received if name ==
                   "token") == "Rest"
    assert received[-1] == (
        "done",
        {"answer": "Rest", "source_pages": [{"file": "a.pdf", "page": 2}]},
    )


def test_stream_reports_failure_without_details(monkeypatch):
    def fail(question):
        raise RuntimeError("secret detail")

    use_retriever(monkeypatch, fail)

    response = client.post("/api/ask/stream", json={"question": "q"})

    assert events(response)[-1][0] == "error"
    assert "secret detail" not in response.text


def test_stream_rejects_blank_question():
    response = client.post("/api/ask/stream", json={"question": "   "})

    assert response.status_code == 422
