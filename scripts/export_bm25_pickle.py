"""One-off: export the chunks in bm25_medical_index.pkl to DB/chunks.jsonl.

Unpickling can execute code, so only run this on a file this project created.
"""

import pickle
import sys

from medical_chatbot.config import APP_HOME
from medical_chatbot.indexing.keyword_index import (
    build_bm25_retriever,
    load_chunks,
    medical_tokenizer,  # noqa: F401 - pickles built from the CLI look it up in __main__
    save_chunks,
)

CHUNKS_PATH = APP_HOME / "DB" / "chunks.jsonl"

SAMPLE_QUERIES = [
    "asthma",
    "side effects of beta-blocker",
    "500mg dosage",
    "symptoms of anemia",
    "contraindications for pulmonary embolism",
    "how is a fracture treated in children",
    "zzz-no-match",
]


def main() -> None:
    with (APP_HOME / "bm25_medical_index.pkl").open("rb") as file:
        old = pickle.load(file)
    save_chunks(old.docs, CHUNKS_PATH)

    chunks = load_chunks(CHUNKS_PATH)
    if chunks != old.docs:
        sys.exit("Exported chunks differ from the pickle")
    new = build_bm25_retriever(chunks)
    for query in SAMPLE_QUERIES:
        if new.invoke(query) != old.invoke(query):
            sys.exit(f"Search results differ for: {query}")
    print(f"Exported {len(chunks)} chunks; {len(SAMPLE_QUERIES)} sample queries match")


if __name__ == "__main__":
    main()
