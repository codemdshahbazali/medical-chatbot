"""Retrieval: question -> transform -> hybrid search -> rerank -> best chunks.

Try it with: python -m src.retrieval "high bp treatment"
"""
import re
import sys
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import (
    CANDIDATES_K,
    FINAL_K,
    RERANKER_MODEL,
    RRF_K,
    VECTOR_STORE_DIR,
)
from src.helper import download_hugging_face_embeddings

# Step 1: TRANSFORM THE QUERY
# Users type short forms and everyday words; the book uses medical terms.
# Only unambiguous entries belong here: "MS" (multiple sclerosis? mitral
# stenosis?) would do more harm than good.
MEDICAL_TERMS = {
    "bp": "blood pressure hypertension",
    "high blood pressure": "hypertension",
    "heart attack": "myocardial infarction",
    "copd": "chronic obstructive pulmonary disease",
    "als": "amyotrophic lateral sclerosis",
    "adhd": "attention-deficit/hyperactivity disorder",
    "uti": "urinary tract infection",
    "hay fever": "allergic rhinitis",
    "hair loss": "alopecia",
    "lazy eye": "amblyopia",
    "epi": "epinephrine adrenaline",
    "apap": "acetaminophen",
    "tylenol": "acetaminophen",
}


def transform_query(question: str) -> str:
    """Tidy the question and append the medical form of any known term.

    We append instead of replacing, so the user's own words still count.
    """
    query = re.sub(r"\s+", " ", question).strip()
    if not query:
        raise ValueError("Question is empty")
    extra = [
        medical
        for term, medical in MEDICAL_TERMS.items()
        if re.search(rf"\b{re.escape(term)}\b", query, re.IGNORECASE)
        and medical.lower() not in query.lower()
    ]
    return f"{query} ({', '.join(extra)})" if extra else query


# Step 2: HYBRID SEARCH
STOP_WORDS = set(
    "a an and are as at be by can do does for from how i in is it my of on or "
    "should that the to was what when where which who why with".split()
)


def tokenize(text: str) -> List[str]:
    """Words for BM25. Chunks and questions must be tokenized the same way."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


def reciprocal_rank_fusion(rankings: List[List[str]], k: int = RRF_K) -> List[str]:
    """Merge ranked lists of ids: each list gives an id 1 / (k + rank) points.

    Only positions are used, because BM25 scores (0 to 30+) and cosine scores
    (-1 to 1) are on different scales and cannot simply be added.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    """Keeps the indexes and the reranker in memory; create it once, reuse it."""

    def __init__(self, vector_store: FAISS, reranker) -> None:
        self.vector_store = vector_store
        self.reranker = reranker
        # BM25 is built from the chunks already saved with FAISS, so the two
        # indexes always hold the same chunks.
        self.ids = list(vector_store.index_to_docstore_id.values())
        self.chunks = {i: vector_store.docstore.search(i) for i in self.ids}
        self.bm25 = BM25Okapi([tokenize(self.chunks[i].page_content) for i in self.ids])

    def vector_search(self, query: str, k: int = CANDIDATES_K) -> List[str]:
        """Search by meaning. Vectors have length 1, so L2 order = cosine order."""
        vector = self.vector_store.embedding_function.embed_query(query)
        return [doc.id for doc in self.vector_store.similarity_search_by_vector(vector, k=k)]

    def keyword_search(self, query: str, k: int = CANDIDATES_K) -> List[str]:
        """Search by exact words. Chunks sharing no word with the query are dropped."""
        scores = self.bm25.get_scores(tokenize(query))
        best = scores.argsort()[::-1][:k]
        return [self.ids[i] for i in best if scores[i] > 0]

    def hybrid_search(self, query: str, k: int = CANDIDATES_K) -> List[str]:
        return reciprocal_rank_fusion(
            [self.vector_search(query, k), self.keyword_search(query, k)]
        )[:k]

    # Step 3: RERANK
    def rerank(self, query: str, chunk_ids: List[str], k: int = FINAL_K) -> List[Document]:
        """Score every (question, chunk) pair and keep the k best."""
        if not chunk_ids:
            return []
        scores = self.reranker.predict(
            [(query, self.chunks[i].page_content) for i in chunk_ids]
        )
        ranked = sorted(zip(chunk_ids, scores), key=lambda pair: pair[1], reverse=True)
        return [
            # A copy, so the score never leaks into the stored chunk
            Document(
                id=i,
                page_content=self.chunks[i].page_content,
                metadata={**self.chunks[i].metadata, "rerank_score": float(score)},
            )
            for i, score in ranked[:k]
        ]

    def retrieve(self, question: str, k: int = FINAL_K) -> List[Document]:
        """The full pipeline. This is what the chatbot will call."""
        query = transform_query(question)
        return self.rerank(query, self.hybrid_search(query), k)


def load_retriever(vector_store_directory: str | Path = VECTOR_STORE_DIR) -> HybridRetriever:
    if not (Path(vector_store_directory) / "index.faiss").is_file():
        raise FileNotFoundError("No index found. Run: python store_index.py")
    vector_store = FAISS.load_local(
        str(vector_store_directory),
        download_hugging_face_embeddings(),
        # index.pkl is a pickle, which can run code when loaded. Safe only
        # because we created the file ourselves; never load a downloaded one.
        allow_dangerous_deserialization=True,
    )
    return HybridRetriever(vector_store, CrossEncoder(RERANKER_MODEL, max_length=512))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    user_question = " ".join(sys.argv[1:]) or "What is the treatment for high bp?"
    print("Search query:", transform_query(user_question))
    for doc in load_retriever().retrieve(user_question):
        print(f"\n--- page {doc.metadata['page']} | score {doc.metadata['rerank_score']:.2f}")
        print(doc.page_content)
