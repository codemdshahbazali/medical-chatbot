# Medical Chatbot (RAG Pipeline)

A Retrieval-Augmented Generation (RAG) medical chatbot API built with **FastAPI**, **Docling**, **Chonkie**, **FAISS**, **Ollama**, and **Google Gemini**.

It currently implements:
- PDF ingestion (PDF → Markdown → recursive overlapping chunks → local FAISS vector store using Ollama embeddings).
- Multi-query transformation using Gemini with structured Pydantic output.
- Local FAISS similarity search endpoint.

Reranking, final LLM answer generation, database models, middleware, and the frontend UI are scaffolded as placeholders for upcoming work.

---

## Folder Structure

```text
medical-chatbot/
├── app/
│   └── main.py                         # FastAPI app & API routes (/file_ingestion, /query)
├── agent/
│   ├── ingestion.py                    # DataIngestionPipeline (extract, chunk, embed, save FAISS)
│   ├── retrieval.py                    # RetrivalPipeline (query transform, FAISS search, rerank stub)
│   └── prompts.py                      # All system, query-transform, guardrail & rerank prompts
├── pydantic_models/
│   └── initial_pydantic_models.py      # Pydantic request/structured-output schemas
├── DB/
│   ├── vectordb/
│   │   └── faiss_index/                # Saved local FAISS index (index.faiss, index.pkl)
│   ├── Models/
│   │   └── user_model.py               # Placeholder (empty)
│   └── dbconfig/
│       └── config.py                   # Placeholder (empty)
├── middleware/
│   └── middleware.py                   # Placeholder for FastAPI middleware
├── services/
│   └── all_functions.py                # Placeholder for API service helpers
├── static/
│   ├── html/index.html                 # Placeholder (empty)
│   ├── css/index.css                   # Placeholder (empty)
│   └── js/index.js                     # Placeholder (empty)
├── src/
│   └── medical_chatbot/__init__.py     # Package entry stub (pyproject script target)
├── data/                               # Source PDFs, extracted text, notebooks & reference examples
│   ├── Medical_book.pdf                # Main medical reference PDF (~637 pages, Gale Encyclopedia A–B)
│   ├── final_text.txt                  # Sample Docling Markdown export (~2.6 MB)
│   └── ...                             # Reference notebooks, example scripts, and other files
├── .vscode/
│   └── launch.json                     # VS Code debugger config using .venv + macOS OpenMP env var
├── .env                                # Environment variables / API keys (do not commit)
├── .python-version                     # Python version pin
├── pyproject.toml                      # Project metadata & dependencies (Python >= 3.12)
└── uv.lock                             # Locked dependency graph for uv
```

---

## Pipeline Overview

```mermaid
flowchart LR
    subgraph Ingestion ["POST /file_ingestion"]
        A["Medical_book.pdf"] --> B["Docling\nexport_to_markdown()"]
        B --> C["Chonkie\nRecursiveChunker + OverlapRefinery"]
        C --> D["OllamaEmbeddings\n(nomic-embed-text)"]
        D --> E["FAISS Index\nDB/vectordb/faiss_index"]
    end

    subgraph Retrieval ["POST /query"]
        Q["UserQuestion"] --> T["Gemini LLM\nMULTI_QUERY_PROMPT\n(MedicalMultiQuery)"]
        Q --> S["FAISS similarity_search (k=2)"]
        E -. loads .-> S
        T --> R["API Response"]
        S --> R
    end
```

---

## Code Walkthrough

### 1. `app/main.py` — FastAPI Entrypoint
- Creates the FastAPI app instance (`app`) and initializes both `dip = DataIngestionPipeline()` and `rl = RetrivalPipeline()` once at startup.
- **`POST /file_ingestion`** (default query param `file_path="data/Medical_book.pdf"`):
  1. Calls `dip._text_extract(file_path)` to convert the PDF to Markdown text.
  2. Calls `dip._create_chunks(text_data)` to split the text into overlapping chunks.
  3. Calls `dip._create_vector_store(chunks)` to embed and save them into `DB/vectordb/faiss_index`.
  4. Returns a JSON confirmation with status `200`.
- **`POST /query`** (body validated by `UserQuestion`):
  1. Calls `rl._query_transformation(userquestion.query)` to generate multiple search queries via Gemini.
  2. Calls `rl._ask_vector_db(userquestion.query)` to search the local FAISS index.
  3. Returns `{"data": multi_queries, "retrieval_chunks": solution, "message": ..., "status": ...}`.

### 2. `agent/ingestion.py` — `DataIngestionPipeline`
Handles document loading, chunking, embedding, and local vector storage.

- **`__init__`**:
  - Initializes Docling's `DocumentConverter()` and `HybridChunker()` (currently kept ready; `HybridChunker` usage is commented out).
  - Configures Chonkie's `RecursiveChunker(tokenizer="character", chunk_size=512, rules=RecursiveRules())`.
  - Uses **`OllamaEmbeddings(model="nomic-embed-text")`** for local embeddings (the `GoogleGenerativeAIEmbeddings` setup is commented out).
  - Initializes a `Pinecone` client from `PINECODE_API_KEY` (not yet used in ingestion).
- **`_text_extract(file_path)`**:
  - Converts the PDF via `self.converter.convert(file_path)` and returns `result.document.export_to_markdown()`.
- **`_create_chunks(text)`**:
  - Runs `self.recursive_chunker.chunk(text)`.
  - Applies Chonkie's `OverlapRefinery(context_size=50, method="prefix", mode="token", merge=True, inplace=False)` to preserve context across chunk boundaries.
  - Builds a list of records containing `text` and `metadata` (`chunk_index`, `start_index`, `end_index`, `token_count`).
- **`_create_vector_store(records)`**:
  - Converts records into LangChain `Document` objects.
  - Embeds them with `self._embeddings` into an in-memory FAISS index and saves it to `DB/vectordb/faiss_index`.

### 3. `agent/retrieval.py` — `RetrivalPipeline`
Inherits from `DataIngestionPipeline` (and calls `super().__init__()`) so it reuses `self._embeddings`.

- **`__init__`**:
  - Calls `super().__init__()` to inherit embeddings/pipeline attributes.
  - Initializes `ChatGoogleGenerativeAI` with `model=os.getenv("GOOGEL_GEMINI_MODEL")` and `temperature=0.5`.
  - Creates a `StrOutputParser()`.
- **`_query_transformation(query)`**:
  - Wraps `MULTI_QUERY_PROMPT` in a LangChain `PromptTemplate`.
  - Binds structured output using `self._llm.with_structured_output(MedicalMultiQuery)`.
  - Runs the chain `prompt | str_llm` with `{"query": query}` and returns `multi_query_result.query` (`List[str]`).
- **`_ask_vector_db(query)`**:
  - Loads the saved index from `DB/vectordb/faiss_index` with `allow_dangerous_deserialization=True`.
  - Runs `vector_db.similarity_search(query=query, k=2)` and prints the matching chunks.
- **`_rerank_documents(documents)`**:
  - Currently a stub (`pass`) reserved for reranking (e.g., with `sentence-transformers` CrossEncoder or `RERANK_PROMPT`).

### 4. `agent/prompts.py` — Prompt Library
Centralizes all prompt templates (plain strings with escaped JSON braces so they work with `.format()` and LangChain templates):

| Constant | Purpose |
|---|---|
| `MEDICAL_SYSTEM_PROMPT` | Core system prompt enforcing strict grounding, no diagnosis/prescribing, emergency escalation, plain language, citations, and medical disclaimer |
| `RESPONSE_GENERATION_PROMPT` | User template combining `{chat_history}`, `{context}`, and `{query}` |
| `QUERY_REWRITE_PROMPT` | Rewrites follow-up questions into a standalone medical search query |
| `MULTI_QUERY_PROMPT` | Generates 3 diverse search queries (clinical, symptom/cause, plain language) — **currently used in `retrieval.py`** |
| `QUERY_DECOMPOSITION_PROMPT` | Splits complex questions into up to 4 self-contained sub-questions |
| `HYDE_PROMPT` | Generates a hypothetical encyclopedia-style paragraph for semantic search |
| `QUERY_GUARDRAIL_PROMPT` | Classifies intent (`emergency`, `medical_query`, `greeting`, `out_of_scope`) as JSON |
| `RERANK_PROMPT` | Scores candidate document relevance (`0–10`) as JSON |
| `FALLBACK_NO_CONTEXT_MESSAGE` | Safe default reply when context is insufficient |

### 5. `pydantic_models/initial_pydantic_models.py`
- **`UserQuestion`**: request body schema for `POST /query` (`query: str`).
- **`MedicalMultiQuery`**: structured LLM output schema for multi-query expansion (`query: List[str]`).

### 6. `.vscode/launch.json`
Configures VS Code's `debugpy` FastAPI launcher to:
- Automatically use `${workspaceFolder}/.venv/bin/python`.
- Launch `uvicorn app.main:app --reload`.
- Set `KMP_DUPLICATE_LIB_OK=TRUE` to work around macOS OpenMP (`libomp.dylib`) duplication between PyTorch (via Docling) and FAISS.

---

## Tech Stack & Dependencies (`pyproject.toml`)

- **Python:** `>=3.12` (managed with `uv`)
- **API:** `fastapi`, `uvicorn`
- **Document Parsing & Chunking:** `docling`, `chonkie`, `pypdf2`
- **LLMs & Orchestration:** `langchain`, `langchain-community`, `langchain-google-genai`, `langchain-ollama`
- **Vector Store / Search:** `faiss-cpu`, `pinecone`, `sentence-transformers`
- **Config:** `python-dotenv`

---

## Environment Variables (`.env`)

Variables currently referenced in the codebase (names shown verbatim as read by `os.getenv`):

```env
GOOGLE_API_KEY=<your-google-ai-studio-api-key>   # Used by langchain-google-genai
GOOGEL_GEMINI_MODEL=gemini-3.5-flash-lite        # Read in agent/retrieval.py
GOOGLE_EMBEDDING_MODLE=gemini-embedding-001      # Read in agent/ingestion.py (currently commented out)
PINECODE_API_KEY=<your-pinecone-api-key>         # Read in agent/ingestion.py
```

---

## Running Locally

### 1. Install dependencies
```bash
uv sync
```

### 2. Start Ollama & pull the embedding model
```bash
ollama pull nomic-embed-text
```

### 3. Start the FastAPI server
```bash
# On macOS (needed because both torch/docling and faiss bundle libomp.dylib)
KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/uvicorn app.main:app --reload
```
Or press **F5** in VS Code using the configured `.vscode/launch.json`.

### 4. Test the endpoints
Swagger UI is available at `http://127.0.0.1:8000/docs`.

```bash
# Ingest a PDF into DB/vectordb/faiss_index
curl -X POST "http://127.0.0.1:8000/file_ingestion?file_path=data/Medical_book.pdf"

# Query the chatbot pipeline
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the symptoms of asthma?"}'
```

---

## Current Gaps / Next Steps

- **Return retrieved chunks:** `_ask_vector_db()` in `agent/retrieval.py` currently only runs `print(solution)` without `return solution`, so `retrieval_chunks` in `/query` returns `None`.
- **Use transformed queries for search:** `/query` computes `multi_queries`, but currently passes the original `userquestion.query` to `_ask_vector_db()`.
- **Complete RAG steps:** implement `_rerank_documents()` (e.g., `sentence-transformers` CrossEncoder or `RERANK_PROMPT`) and add the final LLM answer generation step using `MEDICAL_SYSTEM_PROMPT` and `RESPONSE_GENERATION_PROMPT`.
- **Decouple ingestion from retrieval:** `RetrivalPipeline` currently inherits `DataIngestionPipeline` (initializing `DocumentConverter`, chunkers, and `Pinecone` twice and causing the PyTorch/FAISS `libomp.dylib` conflict on macOS).
- **Surface errors instead of swallowing them:** `try/except` blocks in `ingestion.py` and `retrieval.py` print errors and return `None` instead of re-raising or returning HTTP errors.
- **Keep ingestion non-blocking:** `/file_ingestion` is `async def` but runs heavy synchronous CPU/IO calls directly on the event loop.
- **Consistent env var names:** fix spellings (`GOOGEL_GEMINI_MODEL`, `GOOGLE_EMBEDDING_MODLE`, `PINECODE_API_KEY`) across both `.env` and Python code if desired.
- **Implement remaining scaffolded modules:** `DB/Models/`, `DB/dbconfig/`, `middleware/`, `services/`, and `static/`.
