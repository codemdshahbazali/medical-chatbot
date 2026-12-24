"""Generation: question + chat history -> grounded answer with page citations.

Try it with: python -m src.generation "How is acne treated?"
"""
import logging
import re
import sys
from typing import List

from google import genai
from google.genai import types
from langchain_core.documents import Document
from pydantic import BaseModel

from src.config import LLM_MODEL, LLM_TIMEOUT_SECONDS, MIN_RERANK_SCORE
from src.prompt import ANSWER_PROMPT, NO_ANSWER, REWRITE_PROMPT
from src.retrieval import load_retriever

logger = logging.getLogger(__name__)

HISTORY_TURNS = 3  # older turns cost tokens and rarely matter for a follow-up


class LLMError(Exception):
    """The language model failed: timeout, quota, blocked or empty answer."""


class Turn(BaseModel):
    question: str
    answer: str


class Source(BaseModel):
    number: int  # matches [1], [2] in the answer
    book: str
    page: int
    text: str  # the passage itself, so the user can check the answer


class Answer(BaseModel):
    answer: str
    sources: List[Source]
    search_question: str  # what we really searched for; useful for debugging


class GeminiLLM:
    """The only class that knows about Gemini. Replace it to change provider."""

    def __init__(self, model: str = LLM_MODEL) -> None:
        self.model = model
        # Reads GOOGLE_API_KEY from the environment (loaded from .env by config)
        self.client = genai.Client(
            http_options=types.HttpOptions(
                timeout=LLM_TIMEOUT_SECONDS * 1000,  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=3),
            )
        )

    def generate(
        self, instructions: str, content: str, schema: type[BaseModel] | None = None
    ) -> str:
        """Return the reply text. With a schema, the reply is JSON in that shape."""
        config = types.GenerateContentConfig(system_instruction=instructions)
        if schema:
            config.response_mime_type = "application/json"
            config.response_schema = schema
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=content, config=config
            )
            text = (response.text or "").strip()
        except Exception as exc:
            raise LLMError("Gemini request failed") from exc
        if not text:
            raise LLMError("Gemini returned an empty answer")
        return text


def format_sources(chunks: List[Document]) -> str:
    return "\n\n".join(
        f"[{n}] {chunk.page_content}" for n, chunk in enumerate(chunks, start=1)
    )


def cited_sources(answer: str, chunks: List[Document]) -> List[Source]:
    """Turn [1], [2] or [1, 2] in the answer into real pages.

    The page comes from our metadata, not from the model, so a page number can
    never be made up. Numbers that match no chunk are ignored.
    """
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
    numbers = sorted({int(n) for group in groups for n in group.split(",")})
    return [
        Source(
            number=n,
            book=chunks[n - 1].metadata["source"],
            page=chunks[n - 1].metadata["page"],
            text=chunks[n - 1].page_content,
        )
        for n in numbers
        if 1 <= n <= len(chunks)
    ]


class Chatbot:
    def __init__(self, retriever, llm) -> None:
        self.retriever = retriever
        self.llm = llm

    def rewrite_question(self, question: str, history: List[Turn]) -> str:
        """"How is it treated?" -> "How is acne treated?". No history, no LLM call."""
        if not history:
            return question
        conversation = "\n".join(
            f"User: {turn.question}\nAssistant: {turn.answer}"
            for turn in history[-HISTORY_TURNS:]
        )
        return self.llm.generate(
            REWRITE_PROMPT, f"{conversation}\n\nLast question: {question}"
        )

    def ask(self, question: str, history: List[Turn] | None = None) -> Answer:
        search_question = self.rewrite_question(question, history or [])
        chunks = self.retriever.retrieve(search_question)

        refusal = Answer(answer=NO_ANSWER, sources=[], search_question=search_question)

        # Guard 1: nothing relevant was found, so do not even ask the LLM
        if not chunks or chunks[0].metadata["rerank_score"] < MIN_RERANK_SCORE:
            return refusal

        text = self.llm.generate(
            ANSWER_PROMPT,
            f"Sources:\n{format_sources(chunks)}\n\nQuestion: {search_question}",
        )
        # Guard 2: the LLM read the chunks and found no answer in them
        if NO_ANSWER in text:
            return refusal

        sources = cited_sources(text, chunks)
        if not sources:
            logger.warning("Answer has no valid citation")
        return Answer(answer=text, sources=sources, search_question=search_question)


def load_chatbot() -> Chatbot:
    return Chatbot(load_retriever(), GeminiLLM())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = load_chatbot().ask(" ".join(sys.argv[1:]) or "How is acne treated?")
    print(result.answer)
    for source in result.sources:
        print(f"  [{source.number}] {source.book}, page {source.page}")
