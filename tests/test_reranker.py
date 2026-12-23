import json

import httpx
import pytest
from langchain_core.documents import Document

from agent.reranker import CrossEncoderReranker


def make_reranker(handler):
    return CrossEncoderReranker(
        "test-model",
        "https://example.test/v1",
        "test-key",
        transport=httpx.MockTransport(handler),
    )


def test_orders_documents_by_response_and_keeps_metadata():
    def handler(request):
        assert request.url.path == "/v1/rerank"
        assert json.loads(request.content)["documents"] == ["first", "second"]
        return httpx.Response(
            200, json={"results": [{"index": 1, "relevance_score": 0.9}]}
        )

    documents = [
        Document(page_content="first"),
        Document(page_content="second", metadata={"page_number": 7}),
    ]

    [result] = make_reranker(handler).rerank("question", documents, top_n=1)

    assert result.page_content == "second"
    assert result.metadata == {"page_number": 7, "relevance_score": 0.9}


def test_raises_on_http_error():
    reranker = make_reranker(lambda request: httpx.Response(500))

    with pytest.raises(httpx.HTTPStatusError):
        reranker.rerank("question", [Document(page_content="text")], top_n=1)


@pytest.mark.parametrize(
    ("model_name", "templated"),
    [("qwen3-reranker-0.6b", True), ("other-model", False)],
)
def test_applies_prompt_template_only_to_qwen3(model_name, templated):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"results": []})

    reranker = CrossEncoderReranker(
        model_name,
        "https://example.test/v1",
        "test-key",
        transport=httpx.MockTransport(handler),
    )
    reranker.rerank("question", [Document(page_content="text")], top_n=1)

    assert ("<Query>: question" in sent["query"]) is templated
    assert sent["documents"][0].startswith("<Document>: text") is templated
