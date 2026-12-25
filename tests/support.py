"""The only test module that knows how the application is wired together."""

from types import SimpleNamespace

import httpx
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from agent import context_retrieval, ingestion, query_transformation, retrieval
from agent.answer_generation import AnswerGenerator
from agent.context_retrieval import ContextRetriever
from agent.reranker import CrossEncoderReranker
from app import main
from pydantic_models.initial_pydantic_models import MedicalQueryPlan


def make_rerank(handler, model_name="test-model"):
    return CrossEncoderReranker(
        model_name,
        "https://example.test/v1",
        "test-key",
        transport=httpx.MockTransport(handler),
    ).rerank


def make_transform(monkeypatch, respond):
    model = SimpleNamespace(
        with_structured_output=lambda schema: RunnableLambda(respond)
    )
    monkeypatch.setattr(query_transformation, "ChatOpenAI", lambda **kwargs: model)
    return query_transformation.transform_query


def make_retrieve(transform, search, rerank, top_n=6):
    retriever = SimpleNamespace(
        batch=lambda queries, config: [search(query) for query in queries]
    )
    return ContextRetriever(
        transform, retriever, SimpleNamespace(rerank=rerank), top_n=top_n
    ).retrieve


def make_answer(retrieve, response):
    return AnswerGenerator(retrieve, FakeListChatModel(responses=[response])).answer


def make_stream(retrieve, response):
    llm = FakeListChatModel(responses=[response])
    return AnswerGenerator(retrieve, llm).stream_answer


def use_pipeline(monkeypatch, retrieve, response="Rest"):
    """Serve the API from a fake retriever and a fake answer model."""
    generator = AnswerGenerator(retrieve, FakeListChatModel(responses=[response]))
    monkeypatch.setattr(main, "get_answer_generator", lambda: generator)
    monkeypatch.setattr(
        main, "get_context_retriever", lambda: SimpleNamespace(retrieve=retrieve)
    )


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
        lambda question: MedicalQueryPlan(clinical_variations=[], step_back_query=""),
    )
    monkeypatch.setattr(
        context_retrieval,
        "CrossEncoderReranker",
        lambda **kwargs: SimpleNamespace(rerank=lambda q, docs, top_n: docs[:top_n]),
    )
    main.get_context_retriever.cache_clear()
    main.get_answer_generator.cache_clear()


def load_pages(root):
    return ingestion.load_data(str(root / "data"))


def split_pages(pages):
    return ingestion.add_page_numbers(ingestion.split_document(pages))


def build_indexes(chunks):
    ingestion.create_vectorstroe(chunks)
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
