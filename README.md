# Medical Chatbot

A chatbot that answers medical questions from a medical encyclopedia (PDF) using retrieval-augmented generation (RAG). Every answer cites the pages it came from, and when the book does not contain the answer, the bot says so instead of guessing.

> **For education only.** This is a learning project, not a medical device, and it does not replace advice from a doctor. Do not enter real patient information: questions are sent to the Google Gemini API.

## Features

- **Cited answers**: each answer names the book page and lets you open the exact passage. Page numbers come from the index, not from the model, so they cannot be made up.
- **Refuses when unsure**: off-topic questions are stopped before they reach the LLM, and the LLM is told to refuse when the sources hold no answer.
- **Hybrid search**: combines search by meaning (FAISS) with search by exact words (BM25), then reranks the results.
- **Follow-up questions**: "How is it treated?" is rewritten using the conversation so far.
- **No stored chats**: the history lives in the browser tab and is sent with each request.

## How it works

**Ingestion** (run once, and again whenever the PDFs change)

```text
PDFs in data/ -> extract pages -> clean text -> split into chunks -> embed -> faiss_index/
```

**Answering a question**

```text
question + history
  -> rewrite follow-ups (Gemini, only if there is history)
  -> add medical terms ("high bp" -> "blood pressure hypertension")
  -> vector search + keyword search, 20 chunks each
  -> merge the two rankings (reciprocal rank fusion)
  -> rerank and keep the best 4 chunks
  -> best score too low? answer "I don't know"
  -> Gemini writes an answer with citations
```

| Part | Technology |
| --- | --- |
| API and chat page | FastAPI, plain HTML/JavaScript |
| PDF loading and chunking | LangChain, pypdf |
| Embeddings (local) | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector index (local) | FAISS |
| Keyword search (local) | BM25 (`rank-bm25`) |
| Reranker (local) | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| LLM | Google Gemini (`gemini-3.5-flash-lite`) |

## Setup

You need Python (developed and tested on 3.12) and a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

Run all commands from the project root.

**1. Create a virtual environment and activate it**

```bash
python -m venv .venv

.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS / Linux
```

**2. Install the dependencies**

```bash
pip install -r requirements.txt
```

**3. Add your API key** in a file named `.env` in the project root. Never commit this file.

```env
GOOGLE_API_KEY=your-key-here
```

**4. Build the index** from the PDFs in `data/`. This needs no API key. The embedding model is downloaded on first use.

```bash
python store_index.py
```

**5. Start the app**

```bash
uvicorn app:app
```

Open <http://127.0.0.1:8000> to chat. The first question is slower because the models are loaded then.

## API

Interactive documentation is at <http://127.0.0.1:8000/docs>.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Chat page |
| `GET` | `/health` | Health check |
| `POST` | `/store-index` | Rebuild the index from `data/` |
| `POST` | `/chat` | Ask a question |

Example body for `POST /chat`:

```json
{
  "question": "How is it treated?",
  "history": [
    { "question": "What is acne?", "answer": "A skin disorder with clogged pores." }
  ]
}
```

`question` must be 3 to 500 characters. `history` is optional and holds up to 20 turns, of which the last 3 are used.

The response has this shape (values shortened):

```json
{
  "answer": "Acne can be treated with ... [1].",
  "sources": [
    { "number": 1, "book": "Medical_book.pdf", "page": 39, "text": "..." }
  ],
  "search_question": "How is acne treated?",
  "disclaimer": "For education only. This is not a substitute for advice from a doctor."
}
```

| Status | Endpoint | Meaning |
| --- | --- | --- |
| `409` | `/store-index` | Indexing is already running |
| `422` | both | Invalid request, or no usable PDFs in `data/` |
| `500` | `/store-index` | Indexing failed; see the server log |
| `502` | `/chat` | The Gemini call failed |
| `503` | `/chat` | No index yet; build it first |

## Command line

Try each stage without the web server:

```bash
python -m src.retrieval "high bp treatment"        # retrieved chunks and scores, no API key
python -m src.generation "How is acne treated?"    # full answer with sources
```

## Tests and evaluation

The unit tests make no Gemini calls:

```bash
python -m pytest
```

The scripts in `learning/` measure quality on questions with known answers. Except for the chunking comparison, they need the index to be built first.

| Script | What it measures | Uses Gemini quota |
| --- | --- | --- |
| `chunking_strategies.py` | Compares 7 ways to split the text | No |
| `compare_retrieval.py` | What each retrieval step adds (hit@1, hit@4, MRR) | No |
| `evaluate_generation.py` | Whether answers contain the expected fact, and refusals happen when they should | Yes |
| `evaluate_faithfulness.py` | Share of claims supported by the sources, scored by an LLM judge that is itself tested first | Yes |

```bash
python learning/compare_retrieval.py --misses
```

## Project structure

```text
├── app.py              FastAPI app: chat page and API
├── store_index.py      Ingestion pipeline
├── src/
│   ├── config.py       All settings: models, chunk size, thresholds
│   ├── helper.py       Load, clean, split and embed
│   ├── retrieval.py    Query expansion, hybrid search, reranking
│   ├── generation.py   Gemini client, chatbot, citations
│   ├── evaluation.py   Faithfulness scoring
│   └── prompt.py       All prompts
├── static/index.html   Chat page
├── data/               Source PDFs
├── faiss_index/        Generated index (not in git)
├── learning/           Experiments and evaluation scripts
└── tests/              Unit tests
```

## Using your own PDFs

1. Put the files in `data/`. They must contain real text; scanned images are not supported.
2. Adjust `PAGE_FOOTERS` in `src/helper.py`, which removes the footers of the current book.
3. Rebuild the index and restart the app, or call `POST /store-index` while it is running.
4. Check `MIN_RERANK_SCORE` in `src/config.py`. This refusal threshold was measured on the current book.

If you change the embedding model or chunk size, rebuild the index too.

## Limitations

- The bot knows only what is in the book, which may be outdated and does not cover every condition.
- Citations show where an answer came from, but the model can still misread a source. Check the passage shown.
- The API has no login or rate limiting, and anyone who can reach it can trigger `/store-index`. Add both before exposing it publicly.
- Run a single server process: the lock that prevents two indexing runs at once does not work across processes.
- `faiss_index/index.pkl` is a Python pickle, which can run code when loaded. Only use an index you built yourself.
