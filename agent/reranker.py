from collections.abc import Sequence

import httpx
from langchain_core.documents import Document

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


class CrossEncoderReranker:
    """Orders documents by relevance using a hosted /rerank endpoint."""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._model_name = model_name
        # One client per process, so connections are reused
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,  # None keeps proxy environment variables working
        )

    def _format(self, question: str, texts: list[str]) -> tuple[str, list[str]]:
        if "qwen3-reranker" not in self._model_name.lower():
            return question, texts

        query = f"{_QWEN3_PREFIX}<Instruct>: {_QWEN3_INSTRUCTION}\n<Query>: {question}\n"
        return query, [f"<Document>: {text}{_QWEN3_SUFFIX}" for text in texts]

    def rerank(
        self, question: str, documents: Sequence[Document], top_n: int
    ) -> list[Document]:
        if not documents:
            return []

        query, texts = self._format(question, [doc.page_content for doc in documents])
        response = self._client.post(
            "rerank",
            json={
                "model": self._model_name,
                "query": query,
                "documents": texts,
                "top_n": top_n,
            },
        )
        response.raise_for_status()

        reranked = []
        for result in response.json()["results"]:
            # "index" points back into the list we sent, so metadata is preserved
            source = documents[result["index"]]
            reranked.append(
                Document(
                    page_content=source.page_content,
                    metadata={
                        **source.metadata,
                        "relevance_score": float(result["relevance_score"]),
                    },
                )
            )
        return reranked
