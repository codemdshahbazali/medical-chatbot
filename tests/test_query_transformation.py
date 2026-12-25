import pytest
from pydantic import ValidationError
from support import make_transform


def test_sends_question_and_returns_a_validated_plan(monkeypatch):
    prompts = []

    def respond(prompt):
        prompts.append(prompt.to_messages())
        return {"clinical_variations": ["dyspnea"], "step_back_query": "breathing"}

    plan = make_transform(monkeypatch, respond)("short of breath")

    [[system, human]] = prompts
    assert "Three clinical query variations" in system.content
    assert human.content == "short of breath"
    assert plan.clinical_variations == ["dyspnea"]
    assert plan.step_back_query == "breathing"


def test_rejects_an_incomplete_plan(monkeypatch):
    transform = make_transform(monkeypatch, lambda prompt: {"step_back_query": "x"})

    with pytest.raises(ValidationError):
        transform("question")
