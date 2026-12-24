"""Compare 7 chunking strategies on pages of the medical book.

    python learning/chunking_strategies.py                  # comparison (~2 min)
    python learning/chunking_strategies.py --show section   # read some chunks

For learning only: it never touches faiss_index/ or the real pipeline.
Each strategy returns (search_text, returned_text) pairs. The two are the same
except in parent-child, which searches small chunks but returns big ones.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL  # noqa: E402
from src.helper import clean_text, download_hugging_face_embeddings  # noqa: E402

# PDF pages around acne, appendicitis and asthma (first, last)
PAGE_RANGES = [(30, 50), (345, 365), (388, 402)]
TOKEN_LIMIT = 256

# (question, words that must appear in a retrieved chunk to count as found)
QUESTIONS = [
    ("At what age does acne usually start?", "begins at puberty"),
    ("Do certain foods cause acne?", "No foods cause acne"),
    ("How do blackheads and whiteheads form?", "excess sebum combines with dead"),
    ("How long are oral antibiotics taken for acne?", "two to four months"),
    ("What is appendicitis?", "inflammation of the appendix"),
    ("Where does appendicitis pain begin?", "above the navel"),
    ("How many people get appendicitis in their lifetime?", "15 develops appendicitis"),
    ("What are the signs of a ruptured appendix?", "Signs of rupture include"),
    ("What is the treatment for appendicitis?", "immediate appendectomy"),
    ("How should a severe asthma attack be treated?", "given extra oxygen"),
    ("When should an asthma patient see a specialist?", "Referral to an asthma specialist"),
    ("How often should asthma patients have check-ups?", "every one to six months"),
    ("Why avoid steroids in elderly asthma patients?", "confused and agitated"),
    ("Who created applied kinesiology?", "George G. Goodheart"),
]

HEADINGS = {
    "Definition", "Description", "Purpose", "Precautions", "Causes and symptoms",
    "Causes", "Symptoms", "Diagnosis", "Treatment", "Alternative treatment",
    "Prognosis", "Prevention", "Preparation", "Aftercare", "Risks",
    "Normal results", "Abnormal results", "Recommended dosage", "Side effects",
    "Interactions", "KEY TERMS", "Resources",
}


def same(chunks):
    return [(c, c) for c in chunks]


def recursive_split(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap
    ).split_text(text)


def split_sentences(text):
    text = re.sub(r"\s+", " ", text)
    return re.split(r"(?<=[.!?])\s+(?=[A-Z\u2022\u201c])", text)


# 1. FIXED SIZE: cut every N characters, even in the middle of a word.
def fixed(text):
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return same([text[i:i + CHUNK_SIZE] for i in range(0, len(text), step)])


# 2. RECURSIVE: try paragraphs, then lines, then words. (Used in our pipeline.)
def recursive(text):
    return same(recursive_split(text))


# 3. SENTENCE: add whole sentences until the chunk is full; repeat the last one.
def sentence(text):
    chunks, current = [], []
    for s in split_sentences(text):
        if current and len(" ".join(current + [s])) > CHUNK_SIZE:
            chunks.append(" ".join(current))
            current = current[-1:]  # one sentence of overlap
        current.append(s)
    return same(chunks + [" ".join(current)])


# 4. TOKEN: recursive, but measured in the embedding model's own tokens.
def token(text):
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        TOKENIZER, chunk_size=200, chunk_overlap=30
    )
    return same(splitter.split_text(text))


# 5. SECTION (structure-aware): cut at the book's headings, and write the topic
#    and heading on top of every chunk so it makes sense on its own.
def section(text):
    lines = text.split("\n")
    topic, heading, body, chunks = "", "", [], []

    def flush():
        content = "\n".join(body).strip()
        label = " > ".join(x for x in (topic, heading) if x)
        if content:
            chunks.extend(f"{label}\n{part}" for part in recursive_split(content))
        body.clear()

    for i, line in enumerate(lines):
        name = line.strip()
        if i + 1 < len(lines) and lines[i + 1].strip() == "Definition":
            flush()  # the line just above "Definition" is a new article title
            topic, heading = name, ""
        elif name in HEADINGS:
            flush()
            heading = name
        else:
            body.append(line)
    flush()
    return same(chunks)


# 6. SEMANTIC: embed every sentence and cut where the meaning changes most.
def semantic(text):
    sentences = split_sentences(text)
    vectors = embed(sentences)
    similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)  # each with the next one
    threshold = np.percentile(similarity, 15)  # the 15% weakest links
    chunks, current = [], [sentences[0]]
    for s, sim in zip(sentences[1:], similarity):
        if sim < threshold or len(" ".join(current + [s])) > CHUNK_SIZE:
            chunks.append(" ".join(current))
            current = []
        current.append(s)
    return same(chunks + [" ".join(current)])


# 7. PARENT-CHILD: search small, precise chunks; hand the LLM the big parent.
def parent_child(text):
    return [
        (child, parent)
        for parent in recursive_split(text, 2000, 0)
        for child in recursive_split(parent, 400, 50)
    ]


STRATEGIES = {
    "fixed": fixed, "recursive": recursive, "sentence": sentence, "token": token,
    "section": section, "semantic": semantic, "parent_child": parent_child,
}


def embed(texts):
    return np.array(download_hugging_face_embeddings().embed_documents(list(texts)))


def token_count(text):
    return len(TOKENIZER(text, verbose=False)["input_ids"])


def load_texts():
    pages = PdfReader(next(DATA_DIR.glob("*.pdf"))).pages
    return [
        "\n".join(clean_text(pages[n - 1].extract_text()) for n in range(a, b + 1))
        for a, b in PAGE_RANGES
    ]


def compare(texts):
    whole = " ".join(" ".join(texts).split())
    for _, answer in QUESTIONS:
        assert answer in whole, f"answer not in the selected pages: {answer}"

    question_vectors = embed(q for q, _ in QUESTIONS)
    print(f"{'strategy':<13}{'chunks':>7}{'tokens':>8}{'cut off':>9}"
          f"{'mid-sent.':>11}{'top-1':>7}{'top-3':>7}{'LLM tokens':>12}", flush=True)
    for name, strategy in STRATEGIES.items():
        pairs = [p for text in texts for p in strategy(text) if p[0].strip()]
        searched = [s for s, _ in pairs]
        tokens = [token_count(s) for s in searched]
        cut_off = np.mean([t > TOKEN_LIMIT for t in tokens])
        mid = np.mean([s.rstrip()[-1] not in ".!?:)>\u201d" for s in searched])

        ranking = np.argsort(-(question_vectors @ embed(searched).T), axis=1)
        top1 = top3 = context = 0
        for row, (_, answer) in zip(ranking, QUESTIONS):
            # dict.fromkeys: two children may share a parent; return it once
            results = list(dict.fromkeys(pairs[i][1] for i in row))[:3]
            found = [answer in " ".join(r.split()) for r in results]
            top1 += found[0]
            top3 += any(found)
            context += sum(token_count(r) for r in results)
        n = len(QUESTIONS)
        print(f"{name:<13}{len(pairs):>7}{int(np.median(tokens)):>8}{cut_off:>9.1%}"
              f"{mid:>11.0%}{f'{top1}/{n}':>7}{f'{top3}/{n}':>7}{context // n:>12}", flush=True)


def show(name, texts):
    for searched, returned in [p for p in STRATEGIES[name](texts[1]) if "ppendicitis" in p[0]][:4]:
        print("-" * 70 + f"\n{searched}")
        if returned != searched:
            print(f"\n   [returns its parent: {len(returned)} characters]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", choices=STRATEGIES)
    args = parser.parse_args()

    TOKENIZER = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    if args.show:
        show(args.show, load_texts())
    else:
        compare(load_texts())
