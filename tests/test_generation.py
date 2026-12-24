"""Fast tests: a fake retriever and a fake LLM, so no network and no API key."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import app as app_module
from src.generation import Chatbot, LLMError, Turn, cited_sources
from src.prompt import NO_ANSWER

client = TestClient(app_module.app)


def chunk(page, score=5.0):
    return Document(
        page_content=f"text of page {page}",
        metadata={"source": "book.pdf", "page": page, "rerank_score": score},
    )


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question):
        self.question = question
        return self.chunks


class FakeLLM:
    """Returns the prepared replies in order and remembers what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.received = []

    def generate(self, instructions, content):
        self.received.append(content)
        return self.replies.pop(0)


def test_answer_cites_real_pages():
    llm = FakeLLM("Acne is common [2].")
    result = Chatbot(FakeRetriever([chunk(10), chunk(20)]), llm).ask("What is acne?")
    assert [(s.number, s.page) for s in result.sources] == [(2, 20)]
    assert "[1] text of page 10" in llm.received[0]


def test_citation_formats_and_invented_numbers():
    found = cited_sources("A [1, 2]. B [2][3]. C [9].", [chunk(10), chunk(20), chunk(30)])
    assert [s.page for s in found] == [10, 20, 30]


@pytest.mark.parametrize("chunks", [[], [chunk(1, score=-10)]])
def test_irrelevant_chunks_never_reach_the_llm(chunks):
    llm = FakeLLM()
    result = Chatbot(FakeRetriever(chunks), llm).ask("Who won the world cup?")
    assert result.answer == NO_ANSWER
    assert llm.received == []


def test_llm_refusal_has_no_sources():
    result = Chatbot(FakeRetriever([chunk(1)]), FakeLLM(NO_ANSWER)).ask("Rare thing?")
    assert (result.answer, result.sources) == (NO_ANSWER, [])


def test_follow_up_is_rewritten_before_searching():
    retriever = FakeRetriever([chunk(1)])
    llm = FakeLLM("How is acne treated?", "With creams [1].")
    history = [Turn(question="What is acne?", answer="A skin disorder.")]
    result = Chatbot(retriever, llm).ask("How is it treated?", history)
    assert retriever.question == result.search_question == "How is acne treated?"


def use_chatbot(monkeypatch, load):
    monkeypatch.setattr(app_module, "load_chatbot", load)
    app_module.get_chatbot.cache_clear()


@pytest.fixture(autouse=True)
def clear_cache():
    yield
    app_module.get_chatbot.cache_clear()


def test_chat_api_success(monkeypatch):
    use_chatbot(monkeypatch, lambda: Chatbot(FakeRetriever([chunk(7)]), FakeLLM("Yes [1].")))
    body = client.post("/chat", json={"question": "Is acne common?"}).json()
    assert body["answer"] == "Yes [1]."
    assert body["sources"] == [
        {"number": 1, "book": "book.pdf", "page": 7, "text": "text of page 7"}
    ]
    assert "not a substitute" in body["disclaimer"]


def test_chat_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Medical Chatbot" in response.text


def test_chat_api_errors(monkeypatch):
    def no_index():
        raise FileNotFoundError

    class BrokenLLM:
        def generate(self, instructions, content):
            raise LLMError("secret key details")

    use_chatbot(monkeypatch, no_index)
    assert client.post("/chat", json={"question": "What is acne?"}).status_code == 503

    use_chatbot(monkeypatch, lambda: Chatbot(FakeRetriever([chunk(1)]), BrokenLLM()))
    response = client.post("/chat", json={"question": "What is acne?"})
    assert response.status_code == 502
    assert "secret" not in response.text


@pytest.mark.parametrize("question", ["", "     ", "x" * 501])
def test_chat_api_rejects_bad_questions(question):
    assert client.post("/chat", json={"question": question}).status_code == 422


def test_reindexing_reloads_the_chatbot(monkeypatch):
    loads = []
    use_chatbot(monkeypatch, lambda: loads.append(1) or Chatbot(FakeRetriever([]), FakeLLM()))
    monkeypatch.setattr(app_module, "store_embeddings", lambda: 1)
    client.post("/chat", json={"question": "What is acne?"})
    client.post("/store-index")
    client.post("/chat", json={"question": "What is acne?"})
    assert len(loads) == 2
