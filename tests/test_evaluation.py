"""Fast tests: a fake judge, so no network and no API key."""
import json

import pytest
from langchain_core.documents import Document

from src.evaluation import faithfulness, judge_answer, quote_in
from src.generation import LLMError

CHUNKS = [
    Document(page_content="Acne usually\nbegins at puberty."),
    Document(page_content="No foods cause acne."),
]


class FakeJudge:
    def __init__(self, *claims):
        self.reply = json.dumps({"claims": list(claims)})

    def generate(self, instructions, content, schema=None):
        return self.reply


def claim(quote, supported=True, cited=(1,)):
    return {"text": "x", "cited": list(cited), "supported": supported, "quote": quote}


def test_real_quote_is_accepted_across_line_breaks():
    [checked] = judge_answer(FakeJudge(claim("acne usually begins at puberty")), "x", CHUNKS)
    assert checked.faithful and checked.citation_correct


@pytest.mark.parametrize("quote", ["", "acne begins at age 40", "ne usually begins"])
def test_missing_or_invented_quote_is_not_faithful(quote):
    [checked] = judge_answer(FakeJudge(claim(quote)), "x", CHUNKS)
    assert not checked.faithful


@pytest.mark.parametrize(
    "quote, expected",
    [
        ("Signs include ... a fever", True),
        ("Signs include . . . a fever", True),
        ("a fever ... Signs include", False),  # wrong order
        ("Signs include ... a rash", False),  # one invented piece
        ("...", False),
    ],
)
def test_shortened_quotes(quote, expected):
    assert quote_in(quote, "Signs include pain, a fever, and chills.") is expected


def test_quote_pieces_must_come_from_one_source():
    assert not judge_answer(
        FakeJudge(claim("begins at puberty ... No foods")), "x", CHUNKS
    )[0].faithful


def test_wrong_citation_is_detected_separately():
    [checked] = judge_answer(FakeJudge(claim("No foods cause acne", cited=[1])), "x", CHUNKS)
    assert checked.faithful and not checked.citation_correct


def test_faithfulness_is_the_share_of_supported_claims():
    judge = FakeJudge(claim("No foods cause acne"), claim("", supported=False))
    assert faithfulness(judge_answer(judge, "x", CHUNKS)) == 0.5


def test_unusable_judge_replies_raise():
    with pytest.raises(LLMError, match="no claims"):
        judge_answer(FakeJudge(), "x", CHUNKS)
    broken = FakeJudge()
    broken.reply = "not json"
    with pytest.raises(LLMError, match="invalid JSON"):
        judge_answer(broken, "x", CHUNKS)
