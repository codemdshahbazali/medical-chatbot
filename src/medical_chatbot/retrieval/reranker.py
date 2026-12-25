from collections.abc import Sequence

import httpx
from langchain_core.documents import Document
from pydantic import SecretStr

# Qwen3 re-rankers expect this prompt format, and the endpoint does not add it.
# Without it, unrelated passages can score close to 1.0.
_QWEN3_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    "the Query and the Instruct provided. Note that the answer can only be "
    '"yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
_QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_QWEN3_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


def format_rerank_input(
    question: str, texts: list[str], model_name: str
) -> tuple[str, list[str]]:
    if "qwen3-reranker" not in model_name.lower():
        return question, texts

    query = f"{_QWEN3_PREFIX}<Instruct>: {_QWEN3_INSTRUCTION}\n<Query>: {question}\n"
    return query, [f"<Document>: {text}{_QWEN3_SUFFIX}" for text in texts]


def with_relevance_score(document: Document, score: float) -> Document:
    return Document(
        page_content=document.page_content,
        metadata={**document.metadata, "relevance_score": score},
    )


def rerank_documents(
    question: str,
    documents: Sequence[Document],
    top_n: int,
    *,
    client: httpx.Client,
    base_url: str,
    api_key: SecretStr,
    model_name: str,
    timeout: float = 30.0,
) -> list[Document]:
    """Orders documents by relevance using a hosted /rerank endpoint."""
    if not documents:
        return []

    query, texts = format_rerank_input(
        question, [doc.page_content for doc in documents], model_name
    )
    response = client.post(
        f"{base_url.rstrip('/')}/rerank",
        headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
        timeout=timeout,
        json={
            "model": model_name,
            "query": query,
            "documents": texts,
            "top_n": top_n,
        },
    )
    response.raise_for_status()

    # "index" points back into the list we sent, so metadata is preserved
    return [
        with_relevance_score(
            documents[result["index"]], float(result["relevance_score"])
        )
        for result in response.json()["results"]
    ]
