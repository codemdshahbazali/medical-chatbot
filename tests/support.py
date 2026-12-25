"""The only test module that knows how the application is wired together."""

from functools import partial
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from medical_chatbot import main, models
from medical_chatbot import services as service_module
from medical_chatbot.answering.pipeline import (
    answer_question,
    build_answer_chain,
    stream_answer,
)
from medical_chatbot.api.dependencies import service_provider
from medical_chatbot.config import Settings
from medical_chatbot.indexing import documents, keyword_index, vector_index
from medical_chatbot.retrieval.hybrid_search import get_hybrid_retriever
from medical_chatbot.retrieval.pipeline import retrieve_context
from medical_chatbot.retrieval.query_transformation import (
    build_query_chain,
    transform_query,
)
from medical_chatbot.retrieval.reranker import rerank_documents
from medical_chatbot.services import Services

EMBEDDINGS = DeterministicFakeEmbedding(size=16)


def make_rerank(handler, model_name="test-model"):
    return partial(
        rerank_documents,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        base_url="https://example.test/v1",
        api_key=SecretStr("test-key"),
        model_name=model_name,
    )


def structured_model(respond):
    return SimpleNamespace(with_structured_output=lambda schema: RunnableLambda(respond))


def make_transform(respond):
    return partial(transform_query, chain=build_query_chain(structured_model(respond)))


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
    services = Services(
        retrieve=retrieve,
        answer=make_answer(retrieve, response),
        stream_answer=make_stream(retrieve, response),
        has_vectors=lambda: True,
    )
    monkeypatch.setitem(
        main.app.dependency_overrides, service_provider, lambda: lambda: services
    )


def local_settings(root):
    return Settings(app_home=root, openai_api_key=SecretStr("test-key"))


def local_client(load_settings):
    return TestClient(main.create_app(load_settings))


def use_fake_models(monkeypatch):
    """Keep real indexing and search, but replace every hosted model."""
    plan = {"clinical_variations": [], "step_back_query": ""}
    monkeypatch.setattr(models, "create_embeddings",
                        lambda settings: EMBEDDINGS)
    monkeypatch.setattr(
        models,
        "create_query_model",
        lambda settings: structured_model(lambda prompt: plan),
    )
    monkeypatch.setattr(
        models,
        "create_answer_model",
        lambda settings: FakeListChatModel(responses=["Rest"]),
    )
    monkeypatch.setattr(
        service_module,
        "rerank_documents",
        lambda question, docs, top_n, **kwargs: docs[:top_n],
    )


def load_pages(root):
    return documents.load_pages(root / "data", root)


def split_pages(pages):
    return documents.add_page_numbers(documents.split_pages(pages))


def build_indexes(chunks, root):
    settings = local_settings(root)
    vector_index.index_vectors(chunks, settings.vector_dir, EMBEDDINGS)
    keyword_index.save_chunks(chunks, settings.chunks_file)


def round_trip_chunks(chunks, path):
    keyword_index.save_chunks(chunks, path)
    return keyword_index.load_chunks(path)


def open_store(root):
    return vector_index.open_vector_store(local_settings(root).vector_dir, EMBEDDINGS)


def stored_vectors(root):
    return open_store(root).get()


def hybrid_search(query, root):
    chunks = keyword_index.load_chunks(local_settings(root).chunks_file)
    return get_hybrid_retriever(open_store(root), chunks).invoke(query)


def tokenize(text):
    return keyword_index.medical_tokenizer(text)


def doc(text, page=1, source="data\\a.pdf"):
    return Document(
        page_content=text,
        metadata={"page": page - 1, "page_number": page, "source": source},
    )


def write_pdf(path, pages):
    """Write a minimal PDF with one line of text per page."""
    path.parent.mkdir(exist_ok=True)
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
