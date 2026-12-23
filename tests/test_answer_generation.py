from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from agent.answer_generation import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    AnswerGenerator,
    format_docs_with_pages,
)


def doc(text, page):
    return Document(page_content=text, metadata={"page_number": page})


def test_formats_context_with_page_numbers():
    assert format_docs_with_pages([doc("a", 4)]) == "--- [Page 4] ---\na"


def test_returns_answer_with_sorted_unique_source_pages():
    llm = FakeListChatModel(responses=["  Fatigue [Page 4]  "])
    generator = AnswerGenerator(lambda q: [doc("a", 9), doc("b", 4), doc("c", 9)], llm)

    result = generator.answer("question")

    assert result.answer == "Fatigue [Page 4]"
    assert result.source_pages == [4, 9]


def test_does_not_call_model_without_context():
    llm = FakeListChatModel(responses=["should not be used"])

    result = AnswerGenerator(lambda q: [], llm).answer("question")

    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert result.source_pages == []
