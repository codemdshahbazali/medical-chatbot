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
        api["FastAPI<br/>app/main.py"]
        ingest["Ingestion<br/>agent/ingestion.py"]
        answer["AnswerGenerator<br/>agent/answer_generation.py"]
        retrieve["ContextRetriever<br/>agent/context_retrieval.py"]
        chroma[("Chroma<br/>DB/vectordb")]
        bm25[("BM25 index<br/>bm25_medical_index.pkl")]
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

Ingestion must run once before the first question. Start it with `POST /api/ingest` or `uv run python -m agent.ingestion`.

```mermaid
flowchart TD
    A[("PDFs in data/")] --> B["Load one document per page"]
    B --> C["Split into chunks<br/>1000 characters, 200 overlap"]
    C --> D["Add page_number, counting from 1"]
    D --> E["Embed chunks with the hosted model"]
    E --> F[("Store in Chroma<br/>collection medical_knowledge")]
    F --> G["Build the BM25 keyword index"]
    G --> H[("Save bm25_medical_index.pkl")]
    H --> I{"Started through the API?"}
    I -->|Yes| J["Clear cached pipeline objects<br/>so the next request loads the new index"]
    I -->|No| K["Done<br/>restart any running server"]
```

`page_number` is the PDF page position, which may differ from the number printed on the page. It is the source of every citation.

## Question flow

`POST /api/ask` runs the full pipeline. `POST /api/retrieve` runs only the retrieval part and returns the passages.

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant AG as AnswerGenerator
    participant CR as ContextRetriever
    participant IDX as Chroma and BM25
    participant M as Hosted models

    User->>API: POST /api/ask with question
    API->>AG: answer(question)
    AG->>CR: retrieve(question)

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

`GET /chat` renders a Jinja2 template from `templates/`. Plain CSS and JavaScript in `static/` do the rest, with no build step or third-party assets. The page asks questions through `POST /api/ask/stream`, which runs the same pipeline as `/api/ask` and sends server-sent events.

```mermaid
sequenceDiagram
    participant B as Browser
    participant API as FastAPI
    participant AG as AnswerGenerator

    B->>API: POST /api/ask/stream
    API-->>B: status
    API->>AG: stream_answer(question)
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

| Module | Responsibility | Main entry points |
| --- | --- | --- |
| [app/main.py](app/main.py) | HTTP routes and error responses | `app` |
| [templates/](templates/chat.html) and [static/](static/js/index.js) | Chat page | `chat.html`, `index.js` |
| [agent/ingestion.py](agent/ingestion.py) | Loads and chunks PDFs, builds both indexes | `load_data`, `split_document`, `create_vectorstroe`, `create_bm25_index` |
| [agent/query_transformation.py](agent/query_transformation.py) | Expands a question into several search queries | `transform_query` |
| [agent/retrieval.py](agent/retrieval.py) | Opens the indexes and combines them into one retriever | `open_vector_store`, `get_hybrid_retriever` |
| [agent/reranker.py](agent/reranker.py) | Scores chunks through the hosted `/rerank` endpoint | `CrossEncoderReranker` |
| [agent/context_retrieval.py](agent/context_retrieval.py) | Runs the retrieval steps in order | `ContextRetriever`, `get_context_retriever` |
| [agent/answer_generation.py](agent/answer_generation.py) | Turns retrieved chunks into a cited answer | `AnswerGenerator`, `get_answer_generator` |
| [agent/prompts.py](agent/prompts.py) | Prompts for transformation and answering | `QUERY_TRANSFORM_PROMPT`, `ANSWER_PROMPT` |
| [agent/config.py](agent/config.py) | Settings from the environment or `.env` | `RetrievalSettings`, `GenerationSettings` |
| [pydantic_models/](pydantic_models/initial_pydantic_models.py) | Request, response and query plan models | `QuestionRequest`, `RetrieveRequest`, `AnswerResponse`, `Passage`, `MedicalQueryPlan` |

## API

| Route | Input | Output | Errors |
| --- | --- | --- | --- |
| `GET /` | None | Welcome message | None specific |
| `GET /health` | None | `status` (liveness only) | None specific |
| `GET /chat` | None | Chat page (HTML) | None specific |
| `POST /api/ingest` | None | `number_of_chunks`, `message` | 500 on any failure |
| `POST /api/retrieve` | JSON `query` (1-1000 characters), optional `top_n` (1-20) | List of chunks with metadata, including `page_number` and, if reranked, `relevance_score` | 422 for invalid input, 503 on failure |
| `POST /api/ask` | JSON `question` (1-1000 characters) | `answer`, `source_pages` (list of `{file, page}`) | 422 for invalid input, 503 on failure |
| `POST /api/ask/stream` | JSON `question` (1-1000 characters) | Events `status`, `passages`, `token`, `done` | 422 for invalid input, `error` event after the stream starts |

## Models and configuration

All four models use `https://api.siemens.com/llm/v1` by default and authenticate with `OPENAI_API_KEY`.

| Purpose | Default model | How to change it |
| --- | --- | --- |
| Embeddings | `qwen3-embedding-8b` | Hardcoded in `ingestion.py` and `retrieval.py`. Change both, then rebuild the index |
| Query transformation | `qwen-3.6-27b` | Hardcoded in `query_transformation.py` |
| Reranking | `qwen3-reranker-0.6b` | `RAG_RERANKER_MODEL`, `RAG_RERANKER_BASE_URL` |
| Answering | `qwen-3.8-27b` | `LLM_MODEL`, `LLM_BASE_URL` |

[agent/config.py](agent/config.py) lists the remaining `RAG_*` and `LLM_*` settings, such as timeouts and result counts.

## Design choices

- **Hybrid search.** BM25 matches exact terms such as drug names and dosages; vector search matches meaning when the wording differs. Each query takes up to 10 BM25 and 6 vector results, merged by rank with weights of 0.4 and 0.6.
- **Several queries per question.** Everyday wording often differs from the book's clinical wording. The variations bridge that gap, and the broader query can surface general guidance and warnings.
- **Reranking against the original question.** Extra queries find more candidates but can drift from what was asked. Scoring against the original question brings the results back to it.
- **Graceful fallback.** A failed optional step lowers quality instead of failing the request.
- **Grounded answers.** The prompt limits the model to the retrieved context and requires page citations. With no context, the model is not called at all.
- **Dependencies passed through constructors.** Tests can replace any stage with a fake and run offline. The `get_*` factories build the real objects once per process and cache them.
- **Private by default.** The application's own logs record exception types, never questions or document text. `/api/ask`, `/api/ask/stream` and `/api/retrieve` are POST so that questions stay out of URLs and access logs.

## Limitations

**Security and privacy**

- No route has authentication, including ingestion, which calls paid models. The chat page exposes it as a button behind a confirmation only, which suits local use.
- Questions and passages are sent to the hosted endpoint.
- The BM25 index is a Python pickle, and loading one can run code. Only load a file this project created.

**Answer quality**

- There is no conversation memory. Each question is answered on its own.
- Answer quality has not been evaluated. The tests check pipeline behaviour using fake models.
- Grounding and citations rely on the model following the prompt; the code does not verify them.
- `source_pages` lists every page given to the model, not only those it cited. It is empty when the whole answer is the insufficient-context message; a reworded refusal is not detected.
- The answer prompt does not tell the model to describe answers as educational or refer users to a professional.

**Operations**

- Re-ingesting does not delete old chunks from Chroma. After changing documents or chunking, delete `DB/vectordb/` first.
- Ingestion clears the cache only in the process that handled the request. Other server processes keep the old index until restarted.

## Not yet built

- **Deployment:** there is no Dockerfile or GitHub Actions workflow, so there are no deployment steps to document yet. The brief suggests AWS ECR and EC2.
