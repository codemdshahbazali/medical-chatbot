# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Educational RAG chatbot over a medical PDF (FastAPI, LangChain, Chroma + BM25). Not a medical device: answers must stay grounded in retrieved context, cite pages, and be framed as educational. Never use real patient data.

## Commands

Python 3.12, managed with `uv`. Run everything from the project root.

```bash
uv sync                                        # install, including dev tools
uv run fastapi dev                             # dev server on :8000, chat at /chat, docs at /docs
uv run medical-chatbot ingest                  # build the vector and keyword indexes
uv run medical-chatbot ask "..."               # ask a question from the CLI
uv run pytest                                  # all tests
uv run pytest tests/test_reranker.py           # one file
uv run pytest tests/test_context_retrieval.py::test_returns_search_order_when_reranking_fails
uv run ruff check                              # lint
uv run mypy src                                # type check
docker build -t medical-chatbot .              # production image
```

CI (`.github/workflows/ci.yml`) runs lint, type checks, tests and a smoke test of the image. No formatter is configured.

Tests run offline, using fake functions and LLMs plus `httpx.MockTransport`; `tests/conftest.py` blocks external connections. `tests/support.py` is the only test module that knows how the app is wired. Keep new tests that way. Ingestion, retrieval and answering call paid hosted models.

`tests/snapshots/openapi.json` pins the API schema. Regenerate it only for intended API changes.

## Architecture

The application is the `medical_chatbot` package in `src/`. Two flows:

- **Ingestion** (`indexing/`): PDFs in `data/` → 1000/200-character chunks → 1-indexed `page_number` metadata (the source of citations) → Chroma in `DB/vectordb/` and the same chunks in `DB/chunks.jsonl`, from which BM25 is rebuilt in memory. Both outputs are gitignored.
- **Answering**: `answer_question` (`answering/pipeline.py`) calls `retrieve_context` (`retrieval/pipeline.py`), which runs query transformation (LLM, structured `MedicalQueryPlan`) → hybrid search per query (BM25 0.4, vector 0.6) → dedup by chunk text → rerank against the **original** question. `ANSWER_PROMPT` then produces a cited answer.

`services.py` wires settings, models and indexes into a frozen `Services` model of ready-to-call functions. `main.py` is the app factory; `api/` holds the routes: `POST /api/ingest`, `/api/retrieve`, `/api/ask` and `/api/ask/stream` (server-sent events), plus `GET /health` (liveness) and `/ready` (indexes and settings load). The chat UI at `GET /chat` comes from `web/templates/` (Jinja2) and `web/static/` (plain CSS and JS, no build step). Each subpackage has its own `schemas.py`; prompts are in `prompts.py`.

`ARCHITECTURE.md` documents this with diagrams; update it when the pipeline, routes or models change.

### Conventions to preserve

- Write functions, not classes. The only classes allowed, in the app and in tests, are pydantic `BaseModel` and `BaseSettings` subclasses; `tests/test_architecture.py` enforces this.
- Pipeline functions receive their dependencies as keyword arguments, bound with `functools.partial` in `services.py`.
- Services are built on first use, so the app starts without an index or API key, and a failed build is retried on the next request. Anything that rebuilds the indexes must call `reload_services`, as the ingest endpoint does.
- Routes call the injected service provider inside their `try` block, so a failed build becomes a 503 or an `error` event.
- Query transformation and reranking degrade gracefully: on failure they fall back to the original question or to search order.
- Questions and document text are never logged, only exception type names. `/api/ask`, `/api/ask/stream` and `/api/retrieve` are POST so that questions stay out of access logs.
- The UI inserts model and document text as text nodes, never with `innerHTML`. `/chat` has a CSP without inline scripts or styles.
- A streamed answer that ends without `done` is discarded in the UI, not shown as partial.
- With no retrieved documents, the LLM is not called and `INSUFFICIENT_CONTEXT_MESSAGE` is returned. If the model replies with only that message, `source_pages` is empty.

### Models and configuration

All models are served from an OpenAI-compatible endpoint, `https://api.siemens.com/llm/v1`, authenticated by `OPENAI_API_KEY` in `.env`.

- Settings are in `config.py`. Embedding, query transformation and reranker settings use `RAG_*` variables; answer model settings use `LLM_*`.
- `APP_HOME` is the folder holding `.env`, `data/` and `DB/`. It defaults to the repository root and must be set for an installed wheel, as the Docker image does.
- Changing the embedding model requires rebuilding the vector index.
- Qwen3 rerankers need the prompt wrapper in `retrieval/reranker.py`; without it, unrelated passages can score close to 1.0.

## Gotchas

- Settings field names are also environment variable names. A field called `home` would read `HOME`.
- Chunk IDs include the `source` path, whose separator differs between Windows and Linux. Existing indexes work on both, but re-ingesting on the other system re-embeds every chunk.
- Re-ingesting removes chunks that no longer exist. If no text is found, the existing indexes are kept.
- Ingestion reloads only its own process, so run one worker. After `medical-chatbot ingest`, restart any running server.
- An old `bm25_medical_index.pkl` in the project root is unused; `DB/chunks.jsonl` replaced it.

## What is not application code

- The scripts and notebooks in `data/` are standalone learning examples. Only the PDFs there are ingested.
- `endToEnd.txt` is a transcript of a course session, not a specification.

## Project requirements

`README.md` holds the assignment brief (which suggests Flask, Pinecone and Python 3.10) and a FastAPI tutorial. The code has diverged to FastAPI, Chroma and Python 3.12; trust the code. The still-open deliverable is deployment to AWS ECR and EC2.
