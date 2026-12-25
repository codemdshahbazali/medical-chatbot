"""Generates a cited answer from the retrieved context."""

from collections.abc import Callable, Iterator
from pathlib import PureWindowsPath

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from agent.prompts import ANSWER_PROMPT
from pydantic_models.initial_pydantic_models import (
    AnswerResponse,
    Passage,
    SourcePage,
)

INSUFFICIENT_CONTEXT_MESSAGE = (
    "The provided medical document does not contain sufficient information "
    "to answer this question."
)


def source_file(doc: Document) -> str:
    # PureWindowsPath splits on both separators, so an index built on Windows works on Linux
    return PureWindowsPath(doc.metadata.get("source", "")).name or "Unknown"


def format_docs_with_pages(docs: list[Document]) -> str:
    return "\n\n".join(
        f"--- [{source_file(doc)}, Page {doc.metadata.get('page_number', 'Unknown')}] ---\n"
        f"{doc.page_content}"
        for doc in docs
    )


def is_insufficient(answer: str) -> bool:
    # Whole-answer match, so partial answers that mention the gap keep their sources
    decoration = " \n\"'*."
    return answer.strip(decoration) == INSUFFICIENT_CONTEXT_MESSAGE.strip(decoration)


def build_answer_chain(llm: BaseChatModel) -> Runnable[dict[str, str], str]:
    return ANSWER_PROMPT | llm | StrOutputParser()


def build_prompt_inputs(question: str, docs: list[Document]) -> dict[str, str]:
    return {
        "context": format_docs_with_pages(docs),
        "question": question,
        "insufficient_message": INSUFFICIENT_CONTEXT_MESSAGE,
    }


def to_passage(doc: Document) -> Passage:
    return Passage(
        file=source_file(doc),
        page=doc.metadata.get("page_number"),
        text=doc.page_content,
    )


def insufficient_response() -> AnswerResponse:
    return AnswerResponse(answer=INSUFFICIENT_CONTEXT_MESSAGE, source_pages=[])


def build_answer_response(answer: str, docs: list[Document]) -> AnswerResponse:
    if is_insufficient(answer):
        return insufficient_response()

    pages = {
        (source_file(doc), doc.metadata["page_number"])
        for doc in docs
        if doc.metadata.get("page_number") is not None
    }
    return AnswerResponse(
        answer=answer.strip(),
        source_pages=[SourcePage(file=file, page=page)
                      for file, page in sorted(pages)],
    )


def answer_question(
    question: str,
    *,
    retrieve: Callable[[str], list[Document]],
    chain: Runnable[dict[str, str], str],
) -> AnswerResponse:
    docs = retrieve(question)
    if not docs:
        # Nothing to ground an answer in, so do not ask the model
        return insufficient_response()
    return build_answer_response(
        chain.invoke(build_prompt_inputs(question, docs)), docs
    )


def stream_answer(
    question: str,
    *,
    retrieve: Callable[[str], list[Document]],
    chain: Runnable[dict[str, str], str],
) -> Iterator[list[Passage] | str | AnswerResponse]:
    """Yields the passages, then answer pieces, then the final response."""
    docs = retrieve(question)
    if not docs:
        yield insufficient_response()
        return

    yield [to_passage(doc) for doc in docs]
    pieces = []
    for piece in chain.stream(build_prompt_inputs(question, docs)):
        if piece:
            pieces.append(piece)
            yield piece
    yield build_answer_response("".join(pieces), docs)
