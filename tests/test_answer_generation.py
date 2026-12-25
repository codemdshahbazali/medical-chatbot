from support import doc, make_answer, make_stream

from medical_chatbot.answering.pipeline import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    format_docs_with_pages,
)


def test_formats_context_with_file_and_page_numbers():
    assert format_docs_with_pages(
        [doc("a", 4)]) == "--- [a.pdf, Page 4] ---\na"


def test_returns_answer_with_sorted_unique_source_pages():
    docs = [doc("a", 9), doc("b", 4), doc("c", 9), doc("d", 4, "data/b.pdf")]
    answer = make_answer(lambda q: docs, "  Fatigue [a.pdf, Page 4]  ")

    result = answer("question")

    assert result.answer == "Fatigue [a.pdf, Page 4]"
    assert [(s.file, s.page) for s in result.source_pages] == [
        ("a.pdf", 4),
        ("a.pdf", 9),
        ("b.pdf", 4),
    ]


def test_returns_no_sources_when_model_reports_insufficient_context():
    answer = make_answer(
        lambda q: [doc("a", 4)], f'"{INSUFFICIENT_CONTEXT_MESSAGE}"\n'
    )

    result = answer("question")

    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert result.source_pages == []


def test_does_not_call_model_without_context():
    result = make_answer(lambda q: [], "should not be used")("question")

    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert result.source_pages == []


def test_streams_passages_then_pieces_then_final_response():
    stream = make_stream(lambda q: [doc("a", 4)], " Fatigue ")

    passages, *pieces, final = stream("question")

    assert [(p.file, p.page, p.text) for p in passages] == [("a.pdf", 4, "a")]
    assert "".join(pieces) == " Fatigue "
    assert final.answer == "Fatigue"
    assert [(s.file, s.page) for s in final.source_pages] == [("a.pdf", 4)]


def test_stream_without_context_yields_only_the_fixed_message():
    [final] = make_stream(lambda q: [], "should not be used")("question")

    assert final.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert final.source_pages == []


def test_stream_returns_no_sources_for_insufficient_context():
    stream = make_stream(lambda q: [doc("a", 4)], INSUFFICIENT_CONTEXT_MESSAGE)

    *_, final = stream("q")

    assert final.source_pages == []
