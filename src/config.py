"""All settings for the project in one place.

Paths are built from the project root, not from the folder you happen to run
the command in, so `uvicorn app:app` behaves the same from anywhere.
"""
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Makes the API keys in .env available through os.environ. Ingestion needs no
# key (the embedding model and FAISS run locally); the LLM step will.
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
VECTOR_STORE_DIR = PROJECT_ROOT / "faiss_index"
CHAT_PAGE = PROJECT_ROOT / "static" / "index.html"

# The same model MUST embed both the documents and the user's questions.
# all-MiniLM-L6-v2 returns 384 numbers per text and reads at most 256 tokens;
# anything after that is silently ignored.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Measured in characters. 800 characters of this book is about 164 tokens
# (95% of chunks are under 208), so chunks fit in the 256-token limit.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Retrieval ---
# Reads the question and a chunk together and scores how well they match.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Funnel: each search returns 20 chunks, the reranker keeps the best 4.
CANDIDATES_K = 20
FINAL_K = 4

# Reciprocal Rank Fusion constant. 60 is the value from the original paper.
RRF_K = 60

# --- Generation ---
LLM_MODEL = "gemini-3.5-flash-lite"
LLM_TIMEOUT_SECONDS = 30

# If even the best chunk scores below this, skip the LLM and say "I don't know".
# Measured on this book: answerable questions score -1.5 or higher, off-topic
# ones about -10. Re-measure it if the reranker or the book changes.
MIN_RERANK_SCORE = -4.0

# --- Evaluation ---
# Not LLM_MODEL, since a model may go easy on its own answers. A stronger judge
# would be better still, but none responds reliably on the current API key, so
# learning/evaluate_faithfulness.py tests the judge before trusting it.
JUDGE_MODEL = "gemini-3.1-flash-lite"
