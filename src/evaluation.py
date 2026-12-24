"""Faithfulness: what share of an answer's claims do its sources support?

Same idea as RAGAS: an LLM judge splits the answer into claims and checks each
one. We also make it quote its evidence, and check that quote with plain code.
"""
import re
from typing import List

from langchain_core.documents import Document
from pydantic import BaseModel, ValidationError

from src.generation import LLMError, format_sources
from src.prompt import JUDGE_PROMPT


class Claim(BaseModel):
    """What the judge returns for one claim."""

    text: str
    cited: List[int]
    supported: bool
    quote: str


class Verdict(BaseModel):
    claims: List[Claim]


class CheckedClaim(Claim):
    """The judge's claim plus the results of our own checks."""

    quote_found: bool  # the quote really is in a source
    citation_correct: bool  # ... and in a source the answer cited

    @property
    def faithful(self) -> bool:
        return self.supported and self.quote_found


def words(text: str) -> str:
    """Letters and digits only, so line breaks and punctuation cannot matter."""
    return f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "


def quote_in(quote: str, source: str) -> bool:
    """Is the quote really in this source?

    Judges shorten quotes with "...". Then every piece must be there, in order.
    """
    pieces = [words(p) for p in re.split(r"(?:\.\s*){3,}|\u2026", quote) if words(p).strip()]
    text, position = words(source), 0
    for piece in pieces:
        start = text.find(piece, position)
        if start == -1:
            return False
        position = start + len(piece) - 1  # keep the space the next piece starts with
    return bool(pieces)


def check_claim(claim: Claim, chunks: List[Document]) -> CheckedClaim:
    found_in = {
        n
        for n, chunk in enumerate(chunks, start=1)
        if quote_in(claim.quote, chunk.page_content)
    }
    return CheckedClaim(
        **claim.model_dump(),
        quote_found=bool(found_in),
        citation_correct=bool(found_in & set(claim.cited)),
    )


def judge_answer(judge, answer: str, chunks: List[Document]) -> List[CheckedClaim]:
    reply = judge.generate(
        JUDGE_PROMPT, f"Sources:\n{format_sources(chunks)}\n\nAnswer:\n{answer}", Verdict
    )
    try:
        verdict = Verdict.model_validate_json(reply)
    except ValidationError as exc:
        raise LLMError("The judge returned invalid JSON") from exc
    if not verdict.claims:
        # Counting this as 100% faithful would hide a broken judge
        raise LLMError("The judge found no claims")
    return [check_claim(claim, chunks) for claim in verdict.claims]


def faithfulness(claims: List[CheckedClaim]) -> float:
    return sum(claim.faithful for claim in claims) / len(claims)
