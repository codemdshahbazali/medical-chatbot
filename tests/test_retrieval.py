"""Fast tests: fake embeddings and a fake reranker, no model downloads."""
import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.retrieval import (
    HybridRetriever,
    load_retriever,
    reciprocal_rank_fusion,
    tokenize,
    transform_query,
)

TEXTS = [
    "Captopril (Capoten) treats kidney problems.",
    "Acne begins at puberty.",
    "Hypertension usually has no symptoms.",
    "The appendix can become inflamed.",
]


class FakeReranker:
    """Gives the highest score to chunks that mention acne."""

    def predict(self, pairs):
        return [1.0 if "Acne" in text else 0.0 for _, text in pairs]


@pytest.fixture
def retriever():
    docs = [Document(page_content=t, metadata={"page": n}) for n, t in enumerate(TEXTS, 1)]
    store = FAISS.from_documents(docs, DeterministicFakeEmbedding(size=16))
    return HybridRetriever(store, FakeReranker())


def test_transform_appends_medical_terms_and_keeps_original():
    assert transform_query("  high   BP treatment ") == (
        "high BP treatment (blood pressure hypertension)"
    )


def test_transform_matches_whole_words_only():
    assert transform_query("What about bpm and false alarms?") == "What about bpm and false alarms?"


def test_transform_rejects_empty_question():
    with pytest.raises(ValueError, match="empty"):
        transform_query("   ")


def test_tokenize_drops_case_punctuation_and_stop_words():
    assert tokenize("What is the Capoten?") == ["capoten"]


def test_rrf_prefers_chunks_found_by_both_searches():
    assert reciprocal_rank_fusion([["a", "b"], ["c", "b"]])[0] == "b"


def test_keyword_search_finds_exact_drug_name_only(retriever):
    found = [retriever.chunks[i].page_content for i in retriever.keyword_search("Capoten")]
    assert found == [TEXTS[0]]
    assert retriever.keyword_search("zzz") == []


def test_retrieve_returns_reranked_chunks_with_metadata(retriever):
    results = retriever.retrieve("Capoten or puberty", k=2)
    assert len(results) == 2
    assert results[0].page_content == TEXTS[1]
    assert results[0].metadata == {"page": 2, "rerank_score": 1.0}
    # The stored chunk must stay unchanged
    assert "rerank_score" not in retriever.chunks[results[0].id].metadata


def test_missing_index_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="store_index.py"):
        load_retriever(tmp_path)
