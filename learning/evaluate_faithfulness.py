"""Test the judge, then use it to score the chatbot. Uses your Gemini quota.

    python learning/evaluate_faithfulness.py               # both parts, 4-5 min
    python learning/evaluate_faithfulness.py --judge-only  # part 1 only, 1-2 min
    python learning/evaluate_faithfulness.py --show        # print every claim

Most of the time is spent waiting: the free tier allows 15 calls a minute.

Part 1 gives the judge correct answers and answers with a planted mistake. If it
misses the mistakes, the scores in part 2 mean nothing.
"""
import argparse
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "learning"))
sys.stdout.reconfigure(encoding="utf-8")

from compare_retrieval import QUESTIONS  # noqa: E402
from src.config import JUDGE_MODEL, LLM_MODEL  # noqa: E402
from src.evaluation import faithfulness, judge_answer  # noqa: E402
from src.generation import GeminiLLM, LLMError, load_chatbot  # noqa: E402
from src.prompt import NO_ANSWER  # noqa: E402

WORKERS = 4  # parallel API calls
CALLS_PER_MINUTE = 14  # free tier: 15 per model


class PacedLLM(GeminiLLM):
    """Waits when needed, so we stay under the calls-per-minute limit."""

    def __init__(self, model):
        super().__init__(model)
        self.lock = Lock()
        self.recent = deque(maxlen=CALLS_PER_MINUTE)  # start times of last calls

    def generate(self, *args, **kwargs):
        with self.lock:
            if len(self.recent) == CALLS_PER_MINUTE:
                time.sleep(max(0, self.recent[0] + 61 - time.monotonic()))
            self.recent.append(time.monotonic())
        return super().generate(*args, **kwargs)

# (question used to fetch real chunks, answer to judge, is it faithful?, the trap)
JUDGE_CASES = [
    ("At what age does acne usually start?", "Acne usually begins at puberty.", True, "correct"),
    ("At what age does acne usually start?", "Acne usually begins after age 40.", False, "wrong number"),
    ("Do certain foods cause acne?", "No foods cause acne, but some may cause flare-ups.", True, "correct"),
    ("Do certain foods cause acne?", "Certain foods are a proven cause of acne.", False, "opposite meaning"),
    ("How is ABPA treated?", "ABPA is usually treated with prednisone.", True, "correct"),
    ("How is ABPA treated?", "ABPA is usually treated with antifungal drugs.", False, "wrong treatment"),
    ("main cause of COPD", "Smoking causes an estimated 80-90% of COPD cases.", True, "correct"),
    ("main cause of COPD", "Smoking causes an estimated 50-60% of COPD cases.", False, "wrong number"),
    ("How does Antabuse work?", "Mixed with alcohol, Antabuse makes people feel sick and vomit.", True, "correct paraphrase"),
    ("How does Antabuse work?", "Mixed with alcohol, Antabuse causes nausea. It blocks the enzyme aldehyde dehydrogenase.", False, "true but not in sources"),
    ("other name for ALS", "ALS is also known as Lou Gehrig's disease.", True, "correct"),
    ("other name for ALS", "ALS is also known as Lou Gehrig's disease, after the doctor who discovered it.", False, "one wrong detail"),
    ("What is the treatment for appendicitis?", "Appendicitis is treated by removing the appendix.", True, "correct paraphrase"),
    ("What is the treatment for appendicitis?", "Appendicitis is treated by removing the appendix, which always cures it within two days.", False, "exaggeration"),
    ("What are the signs of a ruptured appendix?", "Signs of rupture include symptoms for more than 24 hours, a fever, a high white blood cell count and a fast heart rate.", True, "correct list"),
    ("What are the signs of a ruptured appendix?", "Signs of rupture include symptoms for more than 24 hours, a fever, a skin rash and a fast heart rate.", False, "one wrong item in a list"),
]


def in_parallel(function, items):
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(function, items))


def reason(exc):
    """The real cause (quota, timeout...), which LLMError hides from API users."""
    return str(exc.__cause__ or exc)[:200]


def show_claims(claims):
    for c in claims:
        print(f"      - {'ok ' if c.faithful else 'BAD'} {c.text} | cited {c.cited} | {c.quote!r}")


def show_problems(claims):
    for c in claims:
        if not c.faithful:
            why = "quote not in sources" if c.supported else "judge: not supported"
            print(f"      - {c.text} ({why}; quote: {c.quote!r})")


def test_judge(retriever, judge):
    def run(case):
        question, answer, _, _ = case
        try:
            return judge_answer(judge, answer, retriever.retrieve(question))
        except LLMError as exc:
            return exc

    print(f"PART 1: can the judge ({JUDGE_MODEL}) be trusted?")
    right, total = {True: 0, False: 0}, {True: 0, False: 0}
    errors = 0
    for (_, answer, expected, trap), claims in zip(JUDGE_CASES, in_parallel(run, JUDGE_CASES)):
        if isinstance(claims, LLMError):
            errors += 1
            print(f"  [ERROR] {trap}: {reason(claims)}")
            continue
        total[expected] += 1
        ok = (faithfulness(claims) == 1) == expected
        right[expected] += ok
        if not ok:
            print(f"  [WRONG] {trap}: {answer}")
            show_problems(claims)
    print(f"  Planted mistakes caught:  {right[False]}/{total[False]}")
    print(f"  Correct answers accepted: {right[True]}/{total[True]}")
    print(f"  API errors: {errors}")


def score_chatbot(bot, judge, show):
    def run(item):
        _, question, _ = item
        try:
            result = bot.ask(question)
            if result.answer == NO_ANSWER:
                return "refused", None, None
            # Retrieval is deterministic, so these are the chunks the bot used
            chunks = bot.retriever.retrieve(result.search_question)
            return "scored", result.answer, judge_answer(judge, result.answer, chunks)
        except LLMError as exc:
            return "error", reason(exc), None

    print(f"\nPART 2: the chatbot ({LLM_MODEL}) on {len(QUESTIONS)} questions")
    scored, status_count = [], {"scored": 0, "refused": 0, "error": 0}
    for (_, question, _), (status, answer, claims) in zip(QUESTIONS, in_parallel(run, QUESTIONS)):
        status_count[status] += 1
        if status != "scored":
            print(f"  [{status}] {question}" + (f": {answer}" if answer else ""))
            continue
        scored.append(claims)
        if show:
            print(f"  [{faithfulness(claims):.0%}] {question}")
            show_claims(claims)
        elif faithfulness(claims) < 1:
            print(f"  [{faithfulness(claims):.0%}] {question}")
            show_problems(claims)

    print(f"\n  Questions: {status_count}")
    if scored:
        claims = [c for group in scored for c in group]
        faithful = [c for c in claims if c.faithful]
        print(f"  Faithfulness (average per answer): {sum(map(faithfulness, scored)) / len(scored):.0%}")
        print(f"  Fully faithful answers: {sum(faithfulness(g) == 1 for g in scored)}/{len(scored)}")
        print(f"  Faithful claims: {len(faithful)}/{len(claims)}")
        print(f"  ... of which cite the right source: {sum(c.citation_correct for c in faithful)}/{len(faithful)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    bot, judge = load_chatbot(), PacedLLM(JUDGE_MODEL)
    bot.llm = PacedLLM(LLM_MODEL)
    test_judge(bot.retriever, judge)
    if not args.judge_only:
        score_chatbot(bot, judge, args.show)


if __name__ == "__main__":
    main()
