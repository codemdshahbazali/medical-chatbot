# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Educational RAG chatbot over a medical PDF (FastAPI, LangChain, Chroma + BM25). Not a medical device: answers must stay grounded in retrieved context, cite pages, and be framed as educational. Never use real patient data.

## Commands

Python 3.12, managed with `uv`. Run everything from the project root.

```bash
uv sync                                        # install, including pytest
uv run fastapi dev app/main.py                 # dev server on :8000, chat at /chat, docs at /docs
uv run python -m agent.ingestion               # build the vector store and BM25 index
uv run python -m agent.answer_generation "..." # ask a question from the CLI
uv run pytest                                  # all tests
uv run pytest tests/test_reranker.py           # one file
uv run pytest tests/test_context_retrieval.py::test_returns_search_order_when_reranking_fails
```

No linter or formatter is configured.

Tests run offline, using fake retrievers, rerankers and LLMs plus `httpx.MockTransport`. Keep new tests that way. Ingestion, retrieval and answering call paid hosted models.

## Architecture

Two flows, both in `agent/`:

- **Ingestion** (`ingestion.py`): PDFs in `data/` → 1000/200-character chunks → 1-indexed `page_number` metadata (the source of citations) → Chroma in `DB/vectordb/` and a pickled BM25 retriever in `bm25_medical_index.pkl`. Both outputs are gitignored.
- **Answering**: `AnswerGenerator` (`answer_generation.py`) calls `ContextRetriever` (`context_retrieval.py`), which runs query transformation (LLM, structured `MedicalQueryPlan`) → hybrid search per query (BM25 0.4, vector 0.6) → dedup by chunk text → rerank against the **original** question. `ANSWER_PROMPT` then produces a cited answer.

`app/main.py` exposes these as `POST /api/ingest`, `POST /api/retrieve`, `POST /api/ask` and `POST /api/ask/stream` (server-sent events). It also serves the chat UI at `GET /chat`, from `templates/` (Jinja2) and `static/` (plain CSS and JS, no build step). Request and response models are in `pydantic_models/`; prompts are in `agent/prompts.py`.

`ARCHITECTURE.md` documents this with diagrams; update it when the pipeline, routes or models change.

### Conventions to preserve

- Pipeline classes receive their dependencies through the constructor; the `get_*` factories wire up real ones. The factories are `lru_cache`d, so anything that rebuilds the indexes must call `cache_clear()` on both, as the ingest endpoint does.
- Query transformation and reranking degrade gracefully: on failure they fall back to the original question or to search order.
- Questions and document text are never logged, only exception type names. `/api/ask`, `/api/ask/stream` and `/api/retrieve` are POST so that questions stay out of access logs.
- The UI inserts model and document text as text nodes, never with `innerHTML`. `/chat` has a CSP without inline scripts or styles.
- A streamed answer that ends without `done` is discarded in the UI, not shown as partial.
- With no retrieved documents, the LLM is not called and `INSUFFICIENT_CONTEXT_MESSAGE` is returned. If the model replies with only that message, `source_pages` is empty.

### Models and configuration

All models are served from an OpenAI-compatible endpoint, `https://api.siemens.com/llm/v1`, authenticated by `OPENAI_API_KEY` in `.env`.

- Reranker settings use `RAG_*` variables and answer model settings use `LLM_*` variables (`agent/config.py`).
- The query transformation model (`query_transformation.py`) and embedding model (`ingestion.py`, `retrieval.py`) are hardcoded.
- Qwen3 rerankers need the prompt wrapper in `reranker.py`; without it, unrelated passages can score close to 1.0.

## Gotchas

- `data/`, `bm25_medical_index.pkl` and `DB/vectordb` are resolved against the project root; chunk `source` metadata stays relative to it.
- `COLLECTION_NAME` is defined separately in both `ingestion.py` and `retrieval.py`; change them together.
- Re-ingesting upserts into the existing Chroma collection and does not delete old chunks. After changing documents or chunking, remove `DB/vectordb/` first.
- The misspelling `create_vectorstroe` is the current name.
- The BM25 pickle references `medical_tokenizer` in `agent.ingestion`, so moving or renaming it requires re-ingesting.

## What is not application code

- `services/`, `middleware/`, `DB/Models/`, `DB/dbconfig/` and `src/medical_chatbot/` are empty or placeholders.
- The scripts and notebooks in `data/` are standalone learning examples. Only the PDFs there are ingested.
- `endToEnd.txt` is a transcript of a course session, not a specification.

## Project requirements

`README.md` holds the assignment brief (which suggests Flask, Pinecone and Python 3.10) and a FastAPI tutorial. The code has diverged to FastAPI, Chroma and Python 3.12, and some README code samples are older than `app/main.py`; trust the code. The still-open deliverable is Docker / GitHub Actions deployment to AWS ECR and EC2.
