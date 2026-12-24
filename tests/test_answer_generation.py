from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from agent.answer_generation import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    AnswerGenerator,
    format_docs_with_pages,
)


def doc(text, page, source="data\\a.pdf"):
    return Document(page_content=text, metadata={"page_number": page, "source": source})


def test_formats_context_with_file_and_page_numbers():
    assert format_docs_with_pages(
        [doc("a", 4)]) == "--- [a.pdf, Page 4] ---\na"


def test_returns_answer_with_sorted_unique_source_pages():
    llm = FakeListChatModel(responses=["  Fatigue [a.pdf, Page 4]  "])
    docs = [doc("a", 9), doc("b", 4), doc("c", 9), doc("d", 4, "data/b.pdf")]
    generator = AnswerGenerator(lambda q: docs, llm)

    result = generator.answer("question")

    assert result.answer == "Fatigue [a.pdf, Page 4]"
    assert [(s.file, s.page) for s in result.source_pages] == [
        ("a.pdf", 4),
        ("a.pdf", 9),
        ("b.pdf", 4),
    ]


def test_returns_no_sources_when_model_reports_insufficient_context():
    llm = FakeListChatModel(responses=[f'"{INSUFFICIENT_CONTEXT_MESSAGE}"\n'])

    result = AnswerGenerator(lambda q: [doc("a", 4)], llm).answer("question")

    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert result.source_pages == []


def test_does_not_call_model_without_context():
    llm = FakeListChatModel(responses=["should not be used"])

    result = AnswerGenerator(lambda q: [], llm).answer("question")

    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert result.source_pages == []


def test_streams_passages_then_pieces_then_final_response():
    llm = FakeListChatModel(responses=[" Fatigue "])
    generator = AnswerGenerator(lambda q: [doc("a", 4)], llm)

    passages, *pieces, final = generator.stream_answer("question")

    assert [(p.file, p.page, p.text) for p in passages] == [("a.pdf", 4, "a")]
    assert "".join(pieces) == " Fatigue "
    assert final.answer == "Fatigue"
    assert [(s.file, s.page) for s in final.source_pages] == [("a.pdf", 4)]


def test_stream_without_context_yields_only_the_fixed_message():
    llm = FakeListChatModel(responses=["should not be used"])

    [final] = AnswerGenerator(lambda q: [], llm).stream_answer("question")

    assert final.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert final.source_pages == []


def test_stream_returns_no_sources_for_insufficient_context():
    llm = FakeListChatModel(responses=[INSUFFICIENT_CONTEXT_MESSAGE])

    *_, final = AnswerGenerator(lambda q: [doc("a", 4)], llm).stream_answer("q")

    assert final.source_pages == []
