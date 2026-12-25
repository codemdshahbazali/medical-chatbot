"""The only test module that knows how the application is wired together."""

from functools import partial
from types import SimpleNamespace

import httpx
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from agent import context_retrieval, ingestion, retrieval
from agent.answer_generation import (
    answer_question,
    build_answer_chain,
    stream_answer,
)
from agent.context_retrieval import retrieve_context
from agent.query_transformation import build_query_chain, transform_query
from agent.reranker import rerank_documents
from app import main
from pydantic_models.initial_pydantic_models import MedicalQueryPlan


def make_rerank(handler, model_name="test-model"):
    client = httpx.Client(
        base_url="https://example.test/v1", transport=httpx.MockTransport(handler)
    )
    return partial(rerank_documents, client=client, model_name=model_name)


def make_transform(respond):
    model = SimpleNamespace(
        with_structured_output=lambda schema: RunnableLambda(respond)
    )
    return partial(transform_query, chain=build_query_chain(model))


def make_retrieve(transform, search, rerank, top_n=6):
    return partial(
        retrieve_context,
        transform=transform,
        search=search,
        rerank=rerank,
        default_top_n=top_n,
    )


def fake_chain(response):
    return build_answer_chain(FakeListChatModel(responses=[response]))


def make_answer(retrieve, response):
    return partial(answer_question, retrieve=retrieve, chain=fake_chain(response))


def make_stream(retrieve, response):
    return partial(stream_answer, retrieve=retrieve, chain=fake_chain(response))


def use_pipeline(monkeypatch, retrieve, response="Rest"):
    """Serve the API from a fake retriever and a fake answer model."""
    chain = fake_chain(response)
    monkeypatch.setattr(main, "get_answer_chain", lambda: chain)
    monkeypatch.setattr(main, "get_retrieve", lambda: retrieve)


def use_local_indexes(monkeypatch, root):
    """Point real indexing and search at a temporary folder, with fake models."""
    (root / "data").mkdir()
    embeddings = DeterministicFakeEmbedding(size=16)
    for module in (ingestion, retrieval):
        monkeypatch.setattr(module, "get_embeddings", lambda *args: embeddings)
        monkeypatch.setattr(module, "__file__", str(root / "agent" / "module.py"))
        monkeypatch.setattr(module, "CHUNKS_PATH", root / "DB" / "chunks.jsonl")
    monkeypatch.setattr(ingestion, "PROJECT_ROOT", root)
    monkeypatch.setattr(ingestion, "DATA_DIR", str(root / "data"))
    monkeypatch.setattr(
        context_retrieval,
        "transform_query",
        lambda question, chain: MedicalQueryPlan(
            clinical_variations=[], step_back_query=""
        ),
    )
    monkeypatch.setattr(
        context_retrieval,
        "rerank_documents",
        lambda question, docs, top_n, **kwargs: docs[:top_n],
    )
    main.get_retrieve.cache_clear()


def load_pages(root):
    return ingestion.load_data(str(root / "data"))


def split_pages(pages):
    return ingestion.add_page_numbers(ingestion.split_document(pages))


def build_indexes(chunks):
    ingestion.create_vector_store(chunks)
    ingestion.save_chunks(chunks, ingestion.CHUNKS_PATH)


def round_trip_chunks(chunks, path):
    ingestion.save_chunks(chunks, path)
    return ingestion.load_chunks(path)


def stored_vectors():
    return retrieval.open_vector_store().get()


def hybrid_search(query):
    return retrieval.get_hybrid_retriever(retrieval.open_vector_store()).invoke(query)


def tokenize(text):
    return ingestion.medical_tokenizer(text)


def doc(text, page=1, source="data\\a.pdf"):
    return Document(
        page_content=text,
        metadata={"page": page - 1, "page_number": page, "source": source},
    )


def write_pdf(path, pages):
    """Write a minimal PDF with one line of text per page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        page = (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects += [
            page,
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        ]

    body = "%PDF-1.4\n"
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    entries = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    path.write_bytes(
        (
            f"{body}xref\n0 {size}\n0000000000 65535 f \n{entries}"
            f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
            f"startxref\n{len(body)}\n%%EOF\n"
        ).encode("latin-1")
    )
