"""Generates a cited answer from the retrieved context."""

import sys
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import PureWindowsPath

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from agent.config import GenerationSettings
from agent.context_retrieval import get_context_retriever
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


class AnswerGenerator:
    def __init__(
        self, retrieve: Callable[[str], list[Document]], llm: BaseChatModel
    ):
        self._retrieve = retrieve
        self._chain = ANSWER_PROMPT | llm | StrOutputParser()

    def answer(self, question: str) -> AnswerResponse:
        docs = self._retrieve(question)
        if not docs:
            # Nothing to ground an answer in, so do not ask the model
            return AnswerResponse(answer=INSUFFICIENT_CONTEXT_MESSAGE, source_pages=[])

        return self._response(self._chain.invoke(self._inputs(question, docs)), docs)

    def stream_answer(
        self, question: str
    ) -> Iterator[list[Passage] | str | AnswerResponse]:
        """Yields the passages, then answer pieces, then the final response."""
        docs = self._retrieve(question)
        if not docs:
            yield AnswerResponse(answer=INSUFFICIENT_CONTEXT_MESSAGE, source_pages=[])
            return

        yield [
            Passage(
                file=source_file(doc),
                page=doc.metadata.get("page_number"),
                text=doc.page_content,
            )
            for doc in docs
        ]
        pieces = []
        for piece in self._chain.stream(self._inputs(question, docs)):
            if piece:
                pieces.append(piece)
                yield piece
        yield self._response("".join(pieces), docs)

    def _inputs(self, question: str, docs: list[Document]) -> dict[str, str]:
        return {
            "context": format_docs_with_pages(docs),
            "question": question,
            "insufficient_message": INSUFFICIENT_CONTEXT_MESSAGE,
        }

    def _response(self, answer: str, docs: list[Document]) -> AnswerResponse:
        if is_insufficient(answer):
            return AnswerResponse(answer=INSUFFICIENT_CONTEXT_MESSAGE, source_pages=[])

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


@lru_cache(maxsize=1)
def get_answer_generator() -> AnswerGenerator:
    """Build once per process."""
    retriever = get_context_retriever()  # also loads .env
    settings = GenerationSettings()
    llm = ChatOpenAI(
        model=settings.model,
        base_url=settings.base_url,
        temperature=0,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
    )
    return AnswerGenerator(retriever.retrieve, llm)


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or (
        "What are the recommended medications and contraindications "
        "for acute pulmonary embolism?"
    )
    response = get_answer_generator().answer(query)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print("\n=== FINAL ANSWER ===\n")
    print(response.answer)
