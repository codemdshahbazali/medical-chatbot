# Architecture

This project answers medical questions from a PDF reference book using retrieval-augmented generation (RAG): it finds relevant passages, then asks a language model to answer from those passages only and cite their pages.

It is an educational project, not a medical device. Do not use it for diagnosis or treatment, and do not enter real patient data.

**Stack:** Python 3.12, FastAPI, LangChain, Chroma (vector search), BM25 (keyword search), and hosted models behind an OpenAI-compatible API. For setup and usage, see the [README](README.md).

## System overview

```mermaid
flowchart LR
    browser["Browser<br/>chat page"]
    client["API client"]
    cli["Command line"]

    subgraph local["Local machine"]
        pdf[("PDFs in data/")]
        api["FastAPI<br/>main.py and api/"]
        ingest["Ingestion<br/>indexing/"]
        answer["answer_question<br/>answering/pipeline.py"]
        retrieve["retrieve_context<br/>retrieval/pipeline.py"]
        chroma[("Chroma<br/>DB/vectordb")]
        bm25[("Chunks for BM25<br/>DB/chunks.jsonl")]
    end

    hosted["Hosted model endpoint"]

    browser -->|"/chat, /static,<br/>/api/ask/stream, /api/ingest"| api
    client --> api
    cli --> ingest
    cli --> answer
    api -->|"/api/ingest"| ingest
    api -->|"/api/retrieve"| retrieve
    api -->|"/api/ask"| answer
    answer --> retrieve

    pdf --> ingest
    ingest --> chroma
    ingest --> bm25
    retrieve --> chroma
    retrieve --> bm25

    ingest -.->|"embeddings"| hosted
    retrieve -.->|"query transformation,<br/>embeddings, reranking"| hosted
    answer -.->|"answer generation"| hosted
```

Solid arrows stay on the local machine once a request arrives. Dotted arrows are network calls that send document text, the user's question, or both to the hosted endpoint.

## Ingestion flow

Ingestion must run once before the first question. Start it with `POST /api/ingest` or `uv run medical-chatbot ingest`.

```mermaid
flowchart TD
    A[("PDFs in data/")] --> B["Load one document per page"]
    B --> C["Split into chunks<br/>1000 characters, 200 overlap"]
    C --> D["Add page_number, counting from 1"]
    D --> X{"Any chunks?"}
    X -->|No| Y["Stop and keep the existing indexes"]
    X -->|Yes| E["Embed chunks with the hosted model"]
    E --> F[("Store in Chroma<br/>collection medical_knowledge")]
    F --> H[("Replace DB/chunks.jsonl")]
    H --> G["Delete outdated chunks from Chroma"]
    G --> I{"Started through the API?"}
    I -->|Yes| J["Build new services<br/>and swap them in"]
    I -->|No| K["Done<br/>restart any running server"]
```

Only one ingestion runs at a time in a server process; a second request gets a 409. The old services answer questions until the new ones are ready.

`page_number` is the PDF page position, which may differ from the number printed on the page. It is the source of every citation.

## Question flow

`POST /api/ask` runs the full pipeline. `POST /api/retrieve` runs only the retrieval part and returns the passages.

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant AG as answer_question
    participant CR as retrieve_context
    participant IDX as Chroma and BM25
    participant M as Hosted models

    User->>API: POST /api/ask with question
    API->>AG: question
    AG->>CR: question

    CR->>M: Transform the question
    alt Transformation succeeds
        M-->>CR: 3 clinical variations and 1 broader query
    else Transformation fails
        Note over CR: Use only the original question
    end

    par For each query, up to 5 at a time
        CR->>M: Embed the query
        M-->>CR: Query vector
        CR->>IDX: Hybrid search
        IDX-->>CR: Ranked chunks
    end
    Note over CR: Remove chunks with identical text

    CR->>M: Rerank chunks against the original question
    alt Reranking succeeds
        M-->>CR: Top 6 chunks with relevance scores
    else Reranking fails
        Note over CR: Keep the first 6 in search order
    end
    CR-->>AG: Chunks

    alt Chunks found
        AG->>M: Question and page-labelled chunks
        M-->>AG: Answer with page citations
    else No chunks found
        Note over AG: Return a fixed message, no model call
    end
    AG-->>API: answer and source_pages
    API-->>User: JSON response
```

Transformation and reranking improve results but are optional, so their failures are tolerated. Embedding, search and answer generation are required: if one fails, `/api/ask` returns 503, as does `/api/retrieve` for embedding and search.

## Chat UI

`GET /chat` renders a Jinja2 template from `web/templates/`. Plain CSS and JavaScript in `web/static/` do the rest, with no build step or third-party assets. The page asks questions through `POST /api/ask/stream`, which runs the same pipeline as `/api/ask` and sends server-sent events.

```mermaid
sequenceDiagram
    participant B as Browser
    participant API as FastAPI
    participant AG as stream_answer

    B->>API: POST /api/ask/stream
    API-->>B: status
    API->>AG: question
    opt Chunks found
        AG-->>B: passages
        loop While the model writes
            AG-->>B: token
        end
    end
    alt Success
        AG-->>B: done (answer and source_pages)
    else A required step fails
        API-->>B: error
    end
```

- The browser reads the stream with `fetch`, because `EventSource` cannot send a POST.
- `done` carries the authoritative answer and replaces the streamed text. On `error`, or if the stream ends without `done`, the partial answer is discarded because it could be missing a warning.
- Passages come from the same retrieval as the answer, so viewing them costs nothing extra.
- Model and document text is inserted as text nodes, never as HTML. A small renderer handles headings, lists, bold and code; tables appear as plain text.
- `/chat` sends a Content Security Policy that allows only this server's assets and blocks framing.
- Chat history is kept in `sessionStorage` and the theme choice in `localStorage`.

## Components

The application is the `medical_chatbot` package in `src/`, split by domain. It is written as functions; the only classes are pydantic models and settings.

| Module | Responsibility | Main entry points |
| --- | --- | --- |
| [main.py](src/medical_chatbot/main.py) | App factory and shared state | `create_app`, `app` |
| [cli.py](src/medical_chatbot/cli.py) | `ingest` and `ask` commands | `main` |
| [config.py](src/medical_chatbot/config.py) | Settings from the environment or `.env` | `Settings`, `load_settings` |
| [models.py](src/medical_chatbot/models.py) | Clients for the hosted models | `create_embeddings`, `create_query_model`, `create_answer_model` |
| [services.py](src/medical_chatbot/services.py) | Binds settings, models and indexes to the pipeline functions | `Services`, `build_services` |
| [prompts.py](src/medical_chatbot/prompts.py) | Prompts for transformation and answering | `QUERY_TRANSFORM_PROMPT`, `ANSWER_PROMPT` |
| [request_logging.py](src/medical_chatbot/request_logging.py) | Log format with request IDs | `configure_logging` |
| [api/](src/medical_chatbot/api/chat.py) | Routes, request models, request ID middleware, access to services | `chat.py`, `ingestion.py`, `pages.py`, `dependencies.py` |
| [indexing/](src/medical_chatbot/indexing/pipeline.py) | Loads and chunks PDFs, builds both indexes | `ingest_documents` |
| [retrieval/](src/medical_chatbot/retrieval/pipeline.py) | Query transformation, hybrid search, deduplication, reranking | `retrieve_context`, `transform_query`, `rerank_documents` |
| [answering/](src/medical_chatbot/answering/pipeline.py) | Turns retrieved chunks into a cited answer | `answer_question`, `stream_answer` |
| [web/](src/medical_chatbot/web/templates/chat.html) | Chat page | `chat.html`, `index.js` |

## API

| Route | Input | Output | Errors |
| --- | --- | --- | --- |
| `GET /` | None | Welcome message | None specific |
| `GET /health` | None | `status` (liveness only) | None specific |
| `GET /ready` | None | `status`; loads settings and indexes, calls no model | 503 until both load |
| `GET /chat` | None | Chat page (HTML) | None specific |
| `POST /api/ingest` | None | `number_of_chunks`, `message` | 409 if one is running, 500 on failure or if no text is found |
| `POST /api/retrieve` | JSON `query` (1-1000 characters), optional `top_n` (1-20) | List of chunks with metadata, including `page_number` and, if reranked, `relevance_score` | 422 for invalid input, 503 on failure |
| `POST /api/ask` | JSON `question` (1-1000 characters) | `answer`, `source_pages` (list of `{file, page}`) | 422 for invalid input, 503 on failure |
| `POST /api/ask/stream` | JSON `question` (1-1000 characters) | Events `status`, `passages`, `token`, `done` | 422 for invalid input, `error` event after the stream starts |

Every response has an `X-Request-ID` header, and the application's log lines include the same ID. A request may supply its own ID of up to 64 letters, digits, dots, dashes and underscores.

## Models and configuration

All four models use `https://api.siemens.com/llm/v1` by default and authenticate with `OPENAI_API_KEY`.

| Purpose | Default model | How to change it |
| --- | --- | --- |
| Embeddings | `qwen3-embedding-8b` | `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_BASE_URL`, then rebuild the index |
| Query transformation | `qwen-3.6-27b` | `RAG_QUERY_MODEL`, `RAG_QUERY_BASE_URL` |
| Reranking | `qwen3-reranker-0.6b` | `RAG_RERANKER_MODEL`, `RAG_RERANKER_BASE_URL` |
| Answering | `qwen-3.8-27b` | `LLM_MODEL`, `LLM_BASE_URL` |

[config.py](src/medical_chatbot/config.py) lists the remaining `RAG_*` and `LLM_*` settings, such as timeouts and result counts. `APP_HOME` sets the folder that holds `.env`, `data/` and `DB/`.

## Design choices

- **Hybrid search.** BM25 matches exact terms such as drug names and dosages; vector search matches meaning when the wording differs. Each query takes up to 10 BM25 and 10 vector results, merged by rank with weights of 0.4 and 0.6.
- **Several queries per question.** Everyday wording often differs from the book's clinical wording. The variations bridge that gap, and the broader query can surface general guidance and warnings.
- **Reranking against the original question.** Extra queries find more candidates but can drift from what was asked. Scoring against the original question brings the results back to it.
- **Graceful fallback.** A failed optional step lowers quality instead of failing the request.
- **Grounded answers.** The prompt limits the model to the retrieved context and requires page citations. With no context, the model is not called at all.
- **Dependencies passed as arguments.** Pipeline functions take their models and indexes as keyword arguments, so tests can replace any stage with a plain function and run offline. `build_services` binds the real ones once per process, on first use. The app therefore starts without an index or API key, and a failed build is retried on the next request.
- **Keyword chunks as JSON lines.** BM25 is rebuilt from plain data at load time. Unlike a pickle, the file cannot run code and does not depend on where functions live.
- **Private by default.** The application's own logs record exception types, never questions or document text. `/api/ask`, `/api/ask/stream` and `/api/retrieve` are POST so that questions stay out of URLs and access logs.

## Limitations

**Security and privacy**

- No route has authentication, including ingestion, which calls paid models. The chat page exposes it as a button behind a confirmation only, which suits local use.
- Questions and passages are sent to the hosted endpoint.

**Answer quality**

- There is no conversation memory. Each question is answered on its own.
- Answer quality has not been evaluated. The tests check pipeline behaviour using fake models.
- Grounding and citations rely on the model following the prompt; the code does not verify them.
- `source_pages` lists every page given to the model, not only those it cited. It is empty when the whole answer is the insufficient-context message; a reworded refusal is not detected.
- The answer prompt does not tell the model to describe answers as educational or refer users to a professional.

**Operations**

- Ingestion reloads the indexes, and blocks a second ingestion, only in the process that handled the request. Run one worker, and restart the server after ingesting from the command line.
- A failure between updating Chroma and replacing `DB/chunks.jsonl` leaves the two indexes on different versions. Ingest again to fix it.
- Chunk IDs include the source path, whose separator differs between Windows and Linux. An existing index works on both, but ingesting again on the other system embeds every chunk again.

## Deployment

The [Dockerfile](Dockerfile) builds a non-root image containing only the installed package. `data/` and `DB/` are mounted and `OPENAI_API_KEY` is passed at run time; the [README](README.md#docker) has the commands. CI runs lint, type checks and tests, then builds the image and checks that it starts.

Nothing deploys the image yet. The brief suggests AWS ECR and EC2. Add authentication before exposing the server, because anyone who can reach it can start a paid ingestion.
