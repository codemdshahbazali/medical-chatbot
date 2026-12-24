"""Measure what each retrieval step adds, on questions with known answers.

    python learning/compare_retrieval.py            # summary table
    python learning/compare_retrieval.py --misses   # also list failed questions

A question counts as found when a returned chunk contains the expected phrase.
hit@1 / hit@4 = share of questions with the answer in the top 1 / top 4.
MRR@4 = average of 1/position of the first correct chunk (0 if not in top 4).
"""
import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import CANDIDATES_K, FINAL_K  # noqa: E402
from src.retrieval import load_retriever, transform_query  # noqa: E402

# (question type, question, phrase the correct chunk contains)
QUESTIONS = [
    # Exact names: drugs, brands, abbreviations
    ("exact", "What is Capoten used for?", "captopril (Capoten) is used to treat kidney problems"),
    ("exact", "How does Antabuse work?", "Disulfiram (Antabuse) is a drug which, when mixed with alcohol"),
    ("exact", "Which brand names is APAP sold under?", "is sold under various brand names"),
    ("exact", "When is Zithromax prescribed?", "azithromycin (Zithromax)"),
    ("exact", "How is ABPA treated?", "ABPA is usually treated with prednisone"),
    ("exact", "What does Accutane do?", "isotretinoin (Accutane), reduces sebum"),
    ("exact", "Which drugs interact with alprazolam?", "metabolism of alprazolam may be increased"),
    ("exact", "Who created applied kinesiology?", "George G. Goodheart"),
    # Short forms and everyday words
    ("short form", "does high bp have symptoms", "Hypertension usually has no symptoms"),
    ("short form", "main cause of COPD", "80-90% of COPD cases"),
    ("short form", "MI risk in angina patients", "increased risk of heart attack (myocardial infarction)"),
    ("short form", "what is ADHD", "is a developmental disorder characterized by distractibility"),
    ("short form", "what is hay fever", "more commonly referred to as hay fever"),
    ("short form", "is there a pill for hair loss", "approved treatment in a pill form"),
    ("short form", "AZT in pregnancy with HIV", "can decrease the risk of transmission to the baby"),
    ("short form", "other name for ALS", "also known as motor neuron disease"),
    # Meaning: the question shares few words with the answer
    ("meaning", "medicine that makes you sick if you drink", "Disulfiram (Antabuse) is a drug which, when mixed with alcohol"),
    ("meaning", "how many climbers fall ill high in the mountains", "20% of people ascending above 9,000"),
    ("meaning", "test given to a baby right after birth", "assessment of the newborn rating color"),
    ("meaning", "emergency shot for a severe allergic reaction", "involves injection of adrenaline"),
    ("meaning", "why does kidney failure make your breath smell", "ammonia-like taste"),
    ("meaning", "stomach medicine unsafe for kids with chicken pox", "should not be given bismuth subsalicylate"),
    ("meaning", "leading type of dementia", "most common form of dementia"),
    ("meaning", "best scan for a tumor on the hearing nerve", "nearly 100% of acoustic neuromas"),
    # Plain questions
    ("plain", "At what age does acne usually start?", "begins at puberty"),
    ("plain", "Do certain foods cause acne?", "No foods cause acne"),
    ("plain", "How do blackheads and whiteheads form?", "excess sebum combines with dead"),
    ("plain", "Where does appendicitis pain begin?", "above the navel"),
    ("plain", "What are the signs of a ruptured appendix?", "Signs of rupture include"),
    ("plain", "What is the treatment for appendicitis?", "immediate appendectomy"),
    ("plain", "How should a severe asthma attack be treated?", "given extra oxygen"),
    ("plain", "Why avoid steroids in elderly asthma patients?", "confused and agitated"),
]


def squash(text):
    return re.sub(r"\s+", " ", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--misses", action="store_true")
    args = parser.parse_args()

    r = load_retriever()
    texts = {i: squash(c.page_content) for i, c in r.chunks.items()}
    for _, question, phrase in QUESTIONS:
        assert any(phrase in t for t in texts.values()), f"Not in the book: {phrase}"

    def reranked(query, ids):
        return [d.id for d in r.rerank(query, ids)]

    methods = {
        "1. BM25": lambda q: r.keyword_search(q),
        "2. Vector (cosine)": lambda q: r.vector_search(q),
        "3. Hybrid (RRF)": lambda q: r.hybrid_search(q),
        "4. Transform + hybrid": lambda q: r.hybrid_search(transform_query(q)),
        "5. Hybrid + rerank": lambda q: reranked(q, r.hybrid_search(q)),
        "6. Full pipeline": lambda q: [d.id for d in r.retrieve(q)],
    }
    r.retrieve("warm up")  # so the first timing is not unfairly slow

    kinds = list(dict.fromkeys(kind for kind, _, _ in QUESTIONS))
    print(f"{len(QUESTIONS)} questions, {len(texts)} chunks\n")
    print(f"{'method':<24}{'hit@1':>7}{'hit@4':>7}{'MRR@4':>7}{f'hit@{CANDIDATES_K}':>8}{'ms':>6}   hit@4 by type")
    for name, search in methods.items():
        started = time.perf_counter()
        results = [search(q) for _, q, _ in QUESTIONS]
        ms = (time.perf_counter() - started) * 1000 / len(QUESTIONS)
        positions = [
            next((n for n, i in enumerate(ids, 1) if phrase in texts[i]), 999)
            for ids, (_, _, phrase) in zip(results, QUESTIONS)
        ]
        n = len(positions)
        in_top = [p <= FINAL_K for p in positions]
        mrr = sum(1 / p for p in positions if p <= FINAL_K) / n
        # The reranked methods only return FINAL_K chunks, so hit@20 is not theirs
        wide = "-" if "rerank" in name or "Full" in name else f"{sum(p <= CANDIDATES_K for p in positions) / n:.0%}"
        by_kind = ", ".join(
            f"{k} {sum(ok for ok, (kind, _, _) in zip(in_top, QUESTIONS) if kind == k)}/{sum(q[0] == k for q in QUESTIONS)}"
            for k in kinds
        )
        print(f"{name:<24}{sum(p == 1 for p in positions) / n:>7.0%}{sum(in_top) / n:>7.0%}{mrr:>7.2f}{wide:>8}{ms:>6.0f}   {by_kind}")
        if args.misses:
            for ok, (_, question, _) in zip(in_top, QUESTIONS):
                if not ok:
                    print("      missed:", question)


if __name__ == "__main__":
    main()
