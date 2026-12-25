# Medical chatbot | A new developer's walkthrough

Start with one question. **How does a PDF on disk become a page reference in a JSON answer?** Follow the text from a page into two search indexes, then follow a question back through those indexes to the answer. By the end you should be able to run the service, inspect what it found, explain a surprising answer and decide where to make a change.

This is an educational backend. Use synthetic questions and approved documents only. Never submit patient information. The application sends text to hosted services, has no route authentication and does not verify medical accuracy.

## Reading guide

| If you want to… | Start here |
|---|---|
| Understand the system and find the code | [1. Mental model](#1-mental-model) and [2. Repository tour](#2-repository-tour) |
| Get something working without a key | [3. Local setup](#3-local-setup) |
| Build the indexes and make a live request | [4. Live setup](#4-live-setup) |
| Follow a page through the system | [5. Ingestion](#5-ingestion) |
| Follow a question through the system | [6. HTTP and validation](#6-http-and-validation), [7. Retrieval](#7-retrieval) and [8. Answer generation](#8-answer-generation) |
| Understand Python wiring and settings | [9. Object lifetime](#9-object-lifetime) and [10. Configuration](#10-configuration) |
| Test, debug or change the code | [11. Offline lab](#11-offline-lab), [12. Troubleshooting](#12-troubleshooting) and [13. First changes](#13-first-changes) |

## 1. Mental model

The project implements **retrieval-augmented generation (RAG)**. Retrieval finds relevant passages. Augmentation puts those passages into the instructions and input sent to a language model. Generation produces the answer. The passages give the model evidence it can quote and a page number it can cite. Adding a book changes the searchable material without training the model.

There are two separate flows. You prepare the book once for a given set of documents and indexing settings. Each question then uses the stored results.

```mermaid
flowchart TD
    subgraph Build["Ingestion · when the source changes"]
        PDF["PDF files in data/"] --> Pages["Extract text by page"]
        Pages --> Chunks["Split into passages and attach page numbers"]
        Chunks --> BM["BM25 keyword index"]
        Chunks --> Embed["Hosted embedding model"]
        Embed --> V["Local Chroma vector store"]
    end
    subgraph Ask["Answering · for each question"]
        Q["Original question"] --> Plan["Generate search variations"]
        Plan --> Search["Search both indexes for each query"]
        Search --> Unique["Keep first copy of each passage"]
        Unique --> Rank["Rerank against original question"]
        Rank --> Check{"Any passages?"}
        Check -->|Yes| Answer["Generate answer with page labels"]
        Check -->|No| Empty["Return fixed insufficient information message"]
        Answer --> Out["Answer and source pages"]
        Empty --> Out
    end
    BM --> Search
    V --> Search
    Q --> Rank
    Q --> Answer
```

Think of a question such as *Which pages discuss asthma?* A keyword search can find the exact word. A search by meaning can find a related passage phrased differently. A second model can compare the candidates against the question. Finally, a language model reads the selected passages and writes a response. These are separate jobs, so you can inspect the passages before debugging the writing.

**What lives where?** Python runs the API, text splitting, keyword search, local vector lookup, result merging and response formatting. The hosted endpoint handles embeddings, query rewriting, reranking and answer generation. Even retrieval alone can incur cost. The server stores reusable search objects in memory. Each request supplies a fresh question with no conversation history.

## 2. Repository tour

Open these files in order. A short first pass through the function names is enough. Sections 5–10 explain the details.

| File | Question it answers |
|---|---|
| [api/](src/medical_chatbot/api/chat.py) | Which URLs can a client call, and which Python function runs? |
| [api/schemas.py](src/medical_chatbot/api/schemas.py) and [answering/schemas.py](src/medical_chatbot/answering/schemas.py) | What fields cross the API boundary? |
| [indexing/](src/medical_chatbot/indexing/pipeline.py) | How do we turn PDF pages into searchable passages? |
| [answering/pipeline.py](src/medical_chatbot/answering/pipeline.py) | What happens after a valid question arrives? |
| [retrieval/pipeline.py](src/medical_chatbot/retrieval/pipeline.py) | In what order do the search stages run? |
| [query_transformation.py](src/medical_chatbot/retrieval/query_transformation.py) and [prompts.py](src/medical_chatbot/prompts.py) | How do we ask the models for search terms and an answer? |
| [hybrid_search.py](src/medical_chatbot/retrieval/hybrid_search.py) and [reranker.py](src/medical_chatbot/retrieval/reranker.py) | How do two searches become one ordered list of passages? |
| [services.py](src/medical_chatbot/services.py) and [main.py](src/medical_chatbot/main.py) | How are the pieces connected? |
| [config.py](src/medical_chatbot/config.py) | Which settings can be overridden? |
| [tests/](tests/) | Which behaviors can we reproduce without network access? |

**Supporting files.** [pyproject.toml](pyproject.toml) declares dependencies and the Python requirement. [uv.lock](uv.lock) records resolved package versions. [ARCHITECTURE.md](ARCHITECTURE.md) gives a shorter design overview. [README.md](README.md) includes the assignment and older examples. Follow the current FastAPI routes, Python 3.12 pin and local Chroma implementation when those differ from the brief.

**What runs today?** The `medical_chatbot` package in `src/` holds the whole application: the API, the chat UI in [web/](src/medical_chatbot/web/templates/chat.html) and the `medical-chatbot` command, which has `ingest` and `ask` subcommands. The notebooks and example scripts under [data/](data/) are learning material. Their memory, logging and validation examples do not run with the API. Only PDFs there feed ingestion. A [Dockerfile](Dockerfile) and a CI workflow build and check the image, but nothing deploys it. There is no user database. The course transcript in `endToEnd.txt` is background reading.

## 3. Local setup

Use PowerShell in the repository root, the folder containing `pyproject.toml`. You need Git for version control and `uv` for Python and dependency management. If you already have the checkout, start here.

```powershell
Get-Location
Get-ChildItem pyproject.toml, uv.lock, data/*.pdf
uv --version
uv sync --locked
uv run --locked python --version
uv run --locked python -m pytest -q
```

- `uv sync --locked` creates or updates the local `.venv` environment, including development dependencies such as pytest. It checks that the lockfile matches the project. The first install can require internet access.
- `.python-version` selects Python 3.12. The project declares Python 3.12 or newer. `uv run` uses the project environment so you can skip manual activation.
- `uv sync` installs the project itself in editable mode, so `import medical_chatbot` works and code edits take effect without reinstalling.
- Expect every test to pass. A deprecation warning from `langchain_community` may appear. These tests need neither a model key nor built indexes.

### Start the development server

```powershell
$env:PYTHONUTF8 = "1"
uv run --locked python -m uvicorn medical_chatbot.main:app --reload --host 127.0.0.1 --port 8000
```

Uvicorn listens for HTTP requests. `medical_chatbot.main:app` tells it to import [main.py](src/medical_chatbot/main.py) and use the object named `app`. FastAPI maps requests to Python functions. `--reload` restarts the development process after code edits. UTF-8 helps Windows terminals handle the symbols printed during ingestion.

Leave the server running. Open a second PowerShell window in the same folder.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/"
```

Expect `Welcome to RAG based Medical Chatbot`. Open [interactive API docs](http://127.0.0.1:8000/docs) to inspect the request schemas. The welcome route proves the process can serve HTTP. It does not open the indexes or test the key. `GET /ready` does load the settings and indexes, still without calling a model, and returns 503 until both exist. **Avoid executing ingestion or valid search requests until you are ready to use hosted models.** For a fully offline answer example, jump to [the lab](#11-offline-lab).

## 4. Live setup

### Connect to the model service

Stop the server with Ctrl+C. Obtain authorized access to the configured endpoint and create or edit `.env` in the project root. Preserve any existing entries. Replace the placeholder locally.

```dotenv
OPENAI_API_KEY=replace_with_your_authorized_key
```

The name comes from the OpenAI-compatible client. The configured service is `https://api.siemens.com/llm/v1`. Use credentials for that service. Keep the key out of commits, examples, screenshots and logs. Restart the server using section 3. Shell environment values can take precedence over `.env`.

### Prepare the book

Check that [data/Medical_book.pdf](data/Medical_book.pdf) and any other top-level PDFs in `data/` are approved for processing. Ingestion processes all of them. If you already have matching, trusted indexes, skip this call. If the source changed, first read [how to rebuild](#rebuilding-after-changes).

In the second window, with `$base` set as above, run once.

```powershell
Invoke-RestMethod -Method Post "$base/api/ingest"
Test-Path .\DB\chunks.jsonl
Test-Path .\DB\vectordb
```

This POST request changes disk state. It may take time and incur embedding charges. Wait for a positive `number_of_chunks` and both paths to exist. Those checks confirm output was produced. The next step checks whether search actually works.

`uv run --locked medical-chatbot ingest` does the same without a server. Restart any running server afterwards, because only the route reloads the indexes.

### Inspect evidence, then ask

```powershell
$question = "Which pages discuss asthma?"
$search = @{ query = $question; top_n = 3 } | ConvertTo-Json
$docs = Invoke-RestMethod -Method Post -Uri "$base/api/retrieve" -ContentType "application/json" -Body $search
$docs | ForEach-Object {
    [PSCustomObject]@{
        Page = $_.metadata.page_number
        Score = $_.metadata.relevance_score
        Text = $_.page_content
    }
}

$body = @{ question = $question } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri "$base/api/ask" -ContentType "application/json" -Body $body
$result | ConvertTo-Json
```

Read the text beside each page number. Does it address the question? Compare with the PDF viewer's page position. The second call runs retrieval again with its own default limit. It does not reuse the three results above. Rankings and pages may differ. Each call can contact the provider.

To do the same in a browser, open [the chat page](http://127.0.0.1:8000/chat). It streams the answer and lists the passages the model was given. Its **Re-ingest** button calls the ingestion route, so it incurs the same cost.

For a terminal-only question after indexing, run `uv run --locked medical-chatbot ask "Which pages discuss asthma?"`. This uses the same pipeline without HTTP and prints the answer text only. The question can remain in shell history.

## 5. Ingestion

Start with `ingest_documents()` in [indexing/pipeline.py](src/medical_chatbot/indexing/pipeline.py). It calls the steps below in order, and `ingest_data()` in [api/ingestion.py](src/medical_chatbot/api/ingestion.py) calls it. An **index** is a precomputed structure that makes later searches cheaper. Building two indexes from the same chunks lets both searches refer to the same evidence.

### Step 1. Extract pages

`load_pages()` in [documents.py](src/medical_chatbot/indexing/documents.py) uses `Path.glob("*.pdf")` in `data/` only. `PyPDFLoader` loads each PDF as page-level LangChain `Document` objects. A document here is a Python object with text in `page_content` and descriptive fields in `metadata`. Its meaning changes from a whole page to a passage after splitting.

Here is a fabricated example with only the fields we need.

```python
Document(
    page_content="Asthma appears in this chapter index.",
    metadata={"source": "data/example.pdf", "page": 3},
)
```

There is no explicit optical character recognition stage. If a scanned page yields little text, the search stages have little to work with.

### Step 2. Split long pages

`split_pages()` uses `RecursiveCharacterTextSplitter`. It tries paragraph breaks, line breaks, a period followed by a space, spaces and finally individual characters. Starting with larger boundaries helps keep related sentences together.

The target maximum is **1,000 characters**, measured with Python's `len`. The splitter aims for **200 characters of overlap** so a thought near a boundary can appear in both neighbors. The exact overlap depends on the boundaries. Pages are split independently. A paragraph spanning two PDF pages can still be separated. Smaller chunks give more precise matches but can lose context. Larger chunks send more surrounding text to the model.

### Step 3. Make page labels readable

`add_page_numbers()` returns copies of the chunks with `page_number = page + 1`. Our example retains `page: 3` and gains `page_number: 4`. This value later becomes `[Medical_book.pdf, Page 4]` for a chunk from that file. The PDF's fourth physical page might print a different number because of a cover or preface. Missing `page` defaults to zero, so missing metadata can produce a misleading page 1.

### Step 4. Store embeddings in Chroma

`index_vectors()` in [vector_index.py](src/medical_chatbot/indexing/vector_index.py) stores the chunks. `chunk_ids()` gives each one an ID derived with SHA-256 from the source path, original page, position in the full chunk list and text. Identical inputs yield the same ID. Moving a file or changing earlier chunks can change IDs.

An **embedding** is a list of numbers representing text for similarity search. `OpenAIEmbeddings` sends the chunk text to `qwen3-embedding-8b`. Chroma stores vectors, text and metadata in the `medical_knowledge` collection under `DB/vectordb/`. A question must be embedded with a compatible model so its numbers can be compared with the stored ones.

### Step 5. Store keywords for BM25

`save_chunks()` in [keyword_index.py](src/medical_chatbot/indexing/keyword_index.py) writes each chunk as one line of JSON. When the server loads them, `build_bm25_retriever()` prepares a keyword retriever in memory with `k=10`. BM25 rewards matching terms, gives more weight to uncommon terms and accounts for passage length. Repeating the same word has diminishing benefit.

`medical_tokenizer()` lowercases text and uses a regular expression to extract words. Try predicting the result before reading the second line.

```python
medical_tokenizer("COVID-19, 500mg and 2.5 mg")
# ['covid-19', '500mg', 'and', '2', '5', 'mg']
```

Hyphenated words and joined units survive. Decimal punctuation splits numbers. This is a search helper with no understanding of quantities.

The file is written under a temporary name and then renamed, so a reader never sees half of it. Both generated indexes are ignored by Git and contain source material.

### Rebuilding after changes

Run ingestion again. Chroma inserts new IDs and updates matching ones, the chunk file is replaced, and `delete_other_vectors()` then removes chunks that no longer exist. If the PDFs yield no text, nothing is changed. A failure between the Chroma and file writes can leave two different versions of the book; running ingestion again fixes that.

1. Confirm you are in the intended checkout. To keep a backup, stop the server and copy `DB/vectordb/` and `DB/chunks.jsonl` to a private location outside it.
2. Run the ingestion route once and inspect a known passage with retrieval.
3. Restart any other server processes so they open the new pair of indexes. Keep backups protected like the source documents.

After changing the embedding model, delete `DB/vectordb/` first, because vectors from different models cannot be compared. Rebuild after changing PDFs, splitting or page metadata. Changing the tokenizer or `k` only needs a restart, because BM25 is rebuilt at load time. Ordinary answer prompt edits only require reloading code.

## 6. HTTP and validation

Open [api/chat.py](src/medical_chatbot/api/chat.py). A **route** pairs an HTTP method and a path with a Python function. A line such as `@router.post("/api/ask")` is a decorator. When Python imports the module, it registers the function below that line with the router, and [main.py](src/medical_chatbot/main.py) adds each router to the application.

| Method and path | Handler | Input | Success result |
|---|---|---|---|
| `GET /` | `home` | None | Welcome message |
| `GET /health` | `health` | None | `status` (liveness only) |
| `GET /ready` | `ready` | None | `status` once settings and indexes load |
| `GET /chat` | `chat` | None | Chat page |
| `POST /api/ingest` | `ingest_data` | Reads local PDFs | `number_of_chunks` and `message` |
| `POST /api/retrieve` | `retrieve_chunks` | JSON body with `query` of 1–1,000 characters, optional `top_n` of 1–20 | List of documents with text and metadata |
| `POST /api/ask` | `ask` | JSON body with `question` of 1–1,000 characters | `answer` and `source_pages` |
| `POST /api/ask/stream` | `ask_stream` | Same as `/api/ask` | Server-sent events ending in `done` or `error` |

**JSON** is a text format for exchanging objects, lists and simple values. This is the complete request body for our example.

```json
{"question": "Which pages discuss asthma?"}
```

FastAPI reads the parameter annotation `request: QuestionRequest`. Pydantic checks the incoming fields against [the model definitions](src/medical_chatbot/api/schemas.py) and builds an object. The handler reads `request.question`. Missing, empty or overlong questions produce HTTP 422 before retrieval starts. Length checks apply after surrounding whitespace is stripped, so whitespace-only strings are rejected. They do not check the topic. The retrieval route has its own `RetrieveRequest` model.

`ask()` calls `services().answer(request.question)`. The return annotation `-> AnswerResponse` tells FastAPI the expected response structure. Unhandled exceptions inside the handler's try block become a generic HTTP 503. The retrieval route handles failures the same way, and ingestion returns a generic 500.

**Request IDs.** Every response has an `X-Request-ID` header, and the application's log lines show the same ID in brackets. Use it to match a failed request to its log entry.

**Streaming.** `ask_stream()` calls `stream_answer()`, which yields the passages, the answer pieces and a final `AnswerResponse`. The response status is already 200 when a later step fails, so failure arrives as an `error` event.

**Privacy boundary.** POST keeps questions out of URLs and access logs. The pipeline's explicit error logs record exception types. This does not guarantee privacy across clients, proxies or hosted services. Keep the development server local.

## 7. Retrieval

The first line of `answer_question()` calls `retrieve(question)`. In the running app, this is [retrieve_context](src/medical_chatbot/retrieval/pipeline.py) with its models and indexes already filled in. The retrieval endpoint enters here directly. Both paths need a good set of passages before an answer can be useful.

### A. Turn one question into several searches

[transform_query()](src/medical_chatbot/retrieval/query_transformation.py) sends the question and `QUERY_TRANSFORM_PROMPT` from [prompts.py](src/medical_chatbot/prompts.py) to a large language model (LLM). The system message describes the task and the human message carries the user's question. The model is asked for three clinical variations and one broader **step-back query**. A broader query can recover background information that very specific wording misses.

An illustrative `MedicalQueryPlan` could look like this.

```json
{
  "clinical_variations": [
    "asthma chapter",
    "bronchial asthma",
    "asthma index entries"
  ],
  "step_back_query": "respiratory disorders overview"
}
```

`with_structured_output(MedicalQueryPlan)` requests a predictable shape. `model_validate()` checks that the variations form a list of strings and the broader query is a string. The prompt requests three variations, but the schema does not enforce the count.

`expand_query()` puts the original first, then the variations, then the broader query. It drops blank entries and exact repeats while preserving order. This example gives five searches. If transformation raises an exception, the code logs a warning and searches the original question alone.

### B. Search both indexes per query

`RunnableLambda(search).batch(...)` runs the queries with a default concurrency limit of five. Concurrency lets several searches wait on network calls at the same time. It can also increase pressure on the provider. The result is a list of lists, one ranked document list per query.

For each query [get_hybrid_retriever()](src/medical_chatbot/retrieval/hybrid_search.py) combines two rankings.

| Search | How it works | Default candidates per query | Weight |
|---|---|---:|---:|
| BM25 | Tokenize the query and look for matching words in the saved index | 10 | 0.4 |
| Chroma | Embed the query and look for nearby stored vectors | 10 | 0.6 |

The raw scores use different scales. LangChain's `EnsembleRetriever` uses **weighted reciprocal rank fusion** to combine positions. Each list contributes `weight / (60 + rank)` for a matching passage, starting at rank 1. The constant 60 is the installed library's default. A passage that appears in both lists earns both contributions.

| Fictional passage | Keyword rank | Vector rank | Combined contribution |
|---|---:|---:|---:|
| A | 2 | 3 | 0.4/62 + 0.6/63 ≈ 0.01598 |
| B | absent | 1 | 0.6/61 ≈ 0.00984 |

A wins this comparison because both searches found it. The weights describe ranking influence. They do not reserve a percentage of the final slots. The merge happens separately for each query.

### C. Remove duplicates across queries

Suppose the first two lists are `[A, B]` and `[B, C]`. The nested loops in `deduplicate()` use `unique.setdefault(doc.page_content, doc)` to keep `[A, B, C]`. A dictionary remembers insertion order and `setdefault` leaves an existing value alone. This saves reranking work. Identical text on two different pages keeps only the first copy's metadata. Slightly different overlapping text can still appear twice.

### D. Rerank against the original question

A broader search may find passages about other respiratory topics. [rerank_documents()](src/medical_chatbot/retrieval/reranker.py) asks a hosted model to judge each passage together with the **original question**. This joint comparison is more work than looking up nearby vectors, so it runs on the shortlist.

1. `format_rerank_input()` adds a specific instruction, query and document wrapper for names containing `qwen3-reranker`. The endpoint expects the client to do this. Other models receive plain text.
2. The reusable HTTPX client sends the model name, question, passage texts and `top_n` to `/rerank` under the configured base URL.
3. The response contains indexes into the submitted list. For `[A, B, C]`, index 2 means C. The code copies C's text and metadata and adds a floating-point `relevance_score`. The provider's result order becomes the final order.
4. Empty candidates skip the network call. A reranking exception falls back to the first `top_n` candidates in deduplicated search order. Fallback documents can lack a score.

The default final limit is six. The retrieval endpoint accepts `top_n` to override it for one call. This changes the requested final count without changing the initial search sizes of 10 and 10. There is no minimum relevance cutoff. A returned passage can still be a poor match.

## 8. Answer generation

Follow [answer_question()](src/medical_chatbot/answering/pipeline.py) after retrieval returns.

**Empty list.** The function immediately returns the following object. Query rewriting and embedding may already have run. Only the final answer model is skipped here.

```json
{
  "answer": "The provided medical document does not contain sufficient information to answer this question.",
  "source_pages": []
}
```

**One or more documents.** `format_docs_with_pages()` turns the selected documents into a single string, separating them with blank lines. Our fictional page from section 5 would appear as follows.

```text
--- [example.pdf, Page 4] ---
Asthma appears in this chapter index.
```

A missing `page_number` prints as `Unknown`. The chain `ANSWER_PROMPT | llm | StrOutputParser()` uses LangChain's pipe operator to pass each stage's output to the next. Calling `.invoke(...)` runs the chain.

1. The template inserts the labeled passages, question and fixed insufficient-information message. It asks the model to use only the context, cite each claim, highlight warnings and decline when evidence is inadequate.
2. The chat model generates a message. Temperature zero aims to reduce variation. It gives no accuracy guarantee.
3. The output parser extracts a string. Python strips leading and trailing whitespace and builds the response.

Suppose the selected chunks came from pages 9, 4 and 9. An illustrative response is below.

```json
{
  "answer": "The chapter index mentions asthma [example.pdf, Page 4].",
  "source_pages": [{"file": "example.pdf", "page": 4}, {"file": "example.pdf", "page": 9}]
}
```

**Why is page 9 present?** Python collects the supplied file and page pairs into a set, skips documents without a page number and sorts the result. The inline citation comes from the model. The page list comes from the retrieval metadata. The application does not compare the two or verify that a page supports the claim. If the model replies with only the fixed insufficient-information message, the page list is empty. A reworded refusal is not detected, so the list stays populated.

## 9. Object lifetime

To understand where `retrieve` comes from, read [services.py](src/medical_chatbot/services.py) from the outside in.

```text
get_services(app)                    first request only
    load_settings()                  reads .env and the environment
    build_services(settings, http_client)
        load DB/chunks.jsonl and open Chroma
        retrieve = retrieve_context + transform, search, rerank
        chain    = ANSWER_PROMPT | answer model | text parser
        return Services(
            retrieve,
            answer        = answer_question + retrieve, chain
            stream_answer = stream_answer   + retrieve, chain
        )
```

The pipeline is made of plain functions that take what they need as arguments. Passing those pieces in is called **dependency injection**. `functools.partial` fills in some arguments ahead of time: `partial(answer_question, retrieve=retrieve, chain=chain)` is a function that only needs a question. Tests can pass a small function that returns fixed passages instead.

`Callable[[str], list[Document]]` describes a function taking one string and returning a list of documents. `Services` is a frozen pydantic model that groups the finished functions. Pydantic models and settings are the only classes in the project.

`get_services()` in [api/dependencies.py](src/medical_chatbot/api/dependencies.py) keeps one `Services` object per application in `app.state`, behind a lock so that simultaneous first requests build it once. A failed build stores nothing, so the next request tries again. The object holds the indexes, clients and settings. Questions and answers are not cached.

After a successful API ingestion, `reload_services()` builds a new object and swaps it in. Separate worker processes each have their own, so restart all workers after an external rebuild or settings change.

## 10. Configuration

[config.py](src/medical_chatbot/config.py) reads environment variables, after adding any missing ones from the root `.env` file. Pydantic Settings applies the prefix for each settings class and validates values when the class is instantiated. Unrelated entries in the file are ignored.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Required for live use | Authenticates hosted calls |
| `APP_HOME` | Repository root | Folder holding `.env`, `data/` and `DB/` |
| `RAG_EMBEDDING_MODEL` | `qwen3-embedding-8b` | Embedding model; rebuild the vectors after changing it |
| `RAG_EMBEDDING_BASE_URL` | `https://api.siemens.com/llm/v1` | Embedding endpoint base |
| `RAG_QUERY_MODEL` | `qwen-3.6-27b` | Query transformation model |
| `RAG_QUERY_BASE_URL` | `https://api.siemens.com/llm/v1` | Query transformation endpoint base |
| `RAG_QUERY_TIMEOUT` | 30 seconds | Positive query transformation timeout |
| `RAG_RERANKER_MODEL` | `qwen3-reranker-0.6b` | Passage scoring model |
| `RAG_RERANKER_BASE_URL` | `https://api.siemens.com/llm/v1` | Base for the rerank request |
| `RAG_RERANKER_TIMEOUT` | 30 seconds | Positive HTTP timeout |
| `RAG_RERANKER_TOP_N` | 6 | Default final passage count, at least 1 |
| `RAG_MAX_QUERY_CONCURRENCY` | 5 | Parallel query limit, at least 1 |
| `LLM_MODEL` | `qwen-3.8-27b` | Final answer model |
| `LLM_BASE_URL` | `https://api.siemens.com/llm/v1` | Final answer endpoint base |
| `LLM_TIMEOUT` | 120 seconds | Positive answer client timeout |
| `LLM_MAX_RETRIES` | 2 | Answer client retry limit, zero or greater |

Each stage has its own base URL, so changing `LLM_BASE_URL` affects only final generation. Check all four stages before testing another provider.

The PDF folder, chunk file and Chroma directory are resolved from `APP_HOME`, not the current working directory.

## 11. Offline lab

Try this in PowerShell after dependency setup. It uses the real answer function with synthetic passages and a fake chat model. No PDF, index, API key or running server is needed.

```powershell
@'
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from medical_chatbot.answering.pipeline import (
    answer_question,
    build_answer_chain,
    format_docs_with_pages,
)

docs = [
    Document(page_content="Chapter overview.", metadata={"page_number": 9}),
    Document(page_content="Asthma appears in this chapter index.", metadata={"page_number": 4}),
    Document(page_content="Further reading.", metadata={"page_number": 9}),
]
print(format_docs_with_pages(docs))

def retrieve(question):
    return docs

model = FakeListChatModel(responses=["  The chapter index mentions asthma [Unknown, Page 4].  "])
chain = build_answer_chain(model)
response = answer_question("Which pages discuss asthma?", retrieve=retrieve, chain=chain)
print(response.model_dump_json())
'@ | uv run --locked python -
```

The final line should contain the trimmed answer and `"source_pages":[{"file":"Unknown","page":4},{"file":"Unknown","page":9}]`, because these synthetic documents have no `source`. The fake model simply returns the string you supplied. Change `return docs` to `return []` and run again. The fixed insufficient-information response should replace it. This demonstrates where Python takes control of the answer.

### Read the tests as examples

| Test file | What is replaced | What you can learn |
|---|---|---|
| [test_answer_generation.py](tests/test_answer_generation.py) | Search function and chat model | Page formatting, trimming, unique sorted pages and the empty-context branch |
| [test_context_retrieval.py](tests/test_context_retrieval.py) | Query planner, search and reranker | Query order, duplicate removal, original question preservation and both fallback paths |
| [test_reranker.py](tests/test_reranker.py) | Network transport via `httpx.MockTransport` | Request path and body, model-specific formatting, error handling and metadata preservation |
| [test_chat_api.py](tests/test_chat_api.py) | Search function and chat model | Chat page, static files, stream events and stream errors |
| [test_api_contract.py](tests/test_api_contract.py) | Hosted models | Status codes, response bodies, the OpenAPI snapshot, and starting without an index or key |
| [test_indexing.py](tests/test_indexing.py) | Embedding model | PDF loading, splitting, chunk IDs, saved chunks and hybrid search |
| [test_operations.py](tests/test_operations.py) | Hosted models | Safe re-ingestion, readiness and request IDs |
| [test_architecture.py](tests/test_architecture.py) | Nothing | The rule that only pydantic classes are defined |

[support.py](tests/support.py) builds the fakes, and [conftest.py](tests/conftest.py) blocks external connections.

Run one test while editing, then the full suite.

```powershell
uv run --locked python -m pytest -q tests/test_context_retrieval.py::test_returns_search_order_when_reranking_fails
uv run --locked python -m pytest -q
```

For a debugger exercise, set a breakpoint at `candidates = deduplicate(batches)` in [retrieval/pipeline.py](src/medical_chatbot/retrieval/pipeline.py). Debug the first test in [test_context_retrieval.py](tests/test_context_retrieval.py) with the project's virtual environment. Inspect `queries` and `batches`, then step over the line and inspect `candidates`. Each fake search returns a common passage plus its own query. You should see three queries and four unique texts in order, `shared`, `question`, `variation`, `broader`.

The suite checks pipeline behavior with controlled inputs. It does not establish PDF extraction quality, provider availability, live ranking quality or clinical accuracy. For a manual quality check, choose a synthetic question with a known page, inspect retrieval, then compare each generated claim with that page. Also try a question the book cannot answer and record whether the model declines.

## 12. Troubleshooting

Find the earliest stage where the actual result differs from what you expected. Fix that stage before adjusting the next one.

| Symptom | What to check first |
|---|---|
| `No module named 'medical_chatbot'` | Run `uv sync`, then use `uv run`. Check that the editor uses the project virtual environment. |
| Welcome route works but asking fails | The welcome route skips model and index initialization. Call `/ready`, then check the key, endpoint access and both generated paths. |
| No chunks or ingestion fails before indexing | Verify top-level PDF files, readable text and the server's current directory. Look for the loaded page and split counts in the server console. |
| `UnicodeEncodeError` during ingestion | Set `$env:PYTHONUTF8 = "1"` in the server terminal before starting Python again. |
| `FileNotFoundError` in the log | `DB/chunks.jsonl` is missing. Run ingestion, and check `APP_HOME` if you set it. |
| HTTP 409 from ingestion | Another ingestion is running. Wait for it to finish. |
| HTTP 422 | Check method, field name, length and range. Asking takes `question` and retrieval takes `query`, both in POST JSON. |
| HTTP 503 from asking | Check the exception type in the server log. Try retrieval with a synthetic query. If it works, inspect answer model access and settings next. |
| Search succeeds despite a warning | Transformation failure uses one original query. Reranking failure uses search order. A hybrid search failure itself has no equivalent fallback. |
| Unexpected pages or old content | Compare extracted text and physical PDF positions. Look for repeated text or multiple PDFs. Follow the rebuild procedure if inputs changed. |
| Good passages, poor answer | Inspect the formatted context and answer instructions using synthetic data. Check claims and citations manually. |
| Setting change has no effect | Check the prefix and shell overrides. Restart the server, because settings load once. |

### How to isolate a problem

- If the **page text** is wrong, inspect `load_pages` and `split_pages`.
- If the **right text exists but is absent from candidates**, inspect the query plan and each search list before reranking.
- If the **right candidate disappears**, inspect deduplication, reranker order and the final limit.
- If the **right evidence reaches the model**, inspect `format_docs_with_pages`, `ANSWER_PROMPT` and the response assembly.

Use breakpoints and fabricated data for these investigations. Avoid adding request bodies, document text, keys or authorization headers to logs.

## 13. First changes

Choose a small change and predict which code, tests and stored data it touches.

| Goal | Where to work | How to verify |
|---|---|---|
| Try a different number of passages | Use `top_n` on retrieval first. Change `RAG_RERANKER_TOP_N` for the default. | Compare returned text and pages for the same example question. No rebuild needed. |
| Improve answer instructions | Edit `ANSWER_PROMPT` in [prompts.py](src/medical_chatbot/prompts.py). | Run the answer tests and inspect a controlled live example. A fake model cannot judge the new wording. |
| Change splitting or keyword handling | Edit [documents.py](src/medical_chatbot/indexing/documents.py) or [keyword_index.py](src/medical_chatbot/indexing/keyword_index.py). | Start with synthetic pages and assertions on text and metadata. Rebuild affected indexes before evaluating retrieval. |
| Distinguish PDFs in citations | Trace `source` from metadata through formatting, prompt, response schema and client. | Test two files with the same page number and verify the answer identifies the intended file. |

A useful first exercise is to add an offline test for a document without `page_number`. Predict the context label and the returned page list, then check both. The current formatter uses `Page Unknown` and the response omits the missing number. This small exercise crosses the boundary between model input and API output.

Before submitting a change, run the suite, review `git status --short` and `git diff`, and update [ARCHITECTURE.md](ARCHITECTURE.md) when pipeline behavior, routes or models change. Keep generated indexes and credentials out of the commit.

**You are ready to work on the project when you can explain** how a page gets its label, why a single question creates multiple searches, which calls leave the machine, what happens when reranking fails and why the returned page list alone cannot prove that an answer is correct.

