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
| [app/main.py](app/main.py) | Which URLs can a client call, and which Python function runs? |
| [pydantic_models/initial_pydantic_models.py](pydantic_models/initial_pydantic_models.py) | What fields cross the API and model boundaries? |
| [agent/ingestion.py](agent/ingestion.py) | How do we turn PDF pages into searchable passages? |
| [agent/answer_generation.py](agent/answer_generation.py) | What happens after a valid question arrives? |
| [agent/context_retrieval.py](agent/context_retrieval.py) | In what order do the search stages run? |
| [agent/query_transformation.py](agent/query_transformation.py) and [agent/prompts.py](agent/prompts.py) | How do we ask the models for search terms and an answer? |
| [agent/retrieval.py](agent/retrieval.py) and [agent/reranker.py](agent/reranker.py) | How do two searches become one ordered list of passages? |
| [agent/config.py](agent/config.py) | Which model settings can be overridden? |
| [tests/](tests/) | Which behaviors can we reproduce without network access? |

**Supporting files.** [pyproject.toml](pyproject.toml) declares dependencies and the Python requirement. [uv.lock](uv.lock) records resolved package versions. [ARCHITECTURE.md](ARCHITECTURE.md) gives a shorter design overview. [README.md](README.md) includes the assignment and older examples. Follow the current FastAPI routes, Python 3.12 pin and local Chroma implementation when those differ from the brief.

**What runs today?** The API and Python modules are the working entry points. The packaged `medical-chatbot` command points to an empty [main function](src/medical_chatbot/__init__.py). The notebooks and example scripts under [data/](data/) are learning material. Their memory, logging and validation examples do not run with the API. Only PDFs there feed ingestion. The database model/config folders, middleware and services are placeholders. The chat UI in [templates/](templates/chat.html) and [static/](static/js/index.js) is served at `/chat`. There is no user database, Docker build or deployment workflow. The course transcript in `endToEnd.txt` is background reading.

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
- `pythonpath` in `pyproject.toml` puts the repository root on the import path for tests, because `agent/` lives there. `uv run pytest` works too.
- Expect **22 passing cases** in the current suite. A deprecation warning from `langchain_community` may appear. These tests need neither a model key nor built indexes.

### Start the development server

```powershell
$env:PYTHONUTF8 = "1"
uv run --locked python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Uvicorn listens for HTTP requests. `app.main:app` tells it to import [app/main.py](app/main.py) and use the object named `app`. FastAPI maps requests to Python functions. `--reload` restarts the development process after code edits. UTF-8 helps Windows terminals handle the symbols printed during ingestion.

Leave the server running. Open a second PowerShell window in the same folder.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/"
```

Expect `Welcome to RAG based Medical Chatbot`. Open [interactive API docs](http://127.0.0.1:8000/docs) to inspect the request schemas. The welcome route proves the process can serve HTTP. It does not open the indexes or test the key. **Avoid executing ingestion or valid search requests until you are ready to use hosted models.** For a fully offline answer example, jump to [the lab](#11-offline-lab).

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
Test-Path .\bm25_medical_index.pkl
Test-Path .\DB\vectordb
```

This POST request changes disk state. It may take time and incur embedding charges. Wait for a positive `number_of_chunks` and both paths to exist. Those checks confirm output was produced. The next step checks whether search actually works.

Prefer this route for the first build. Running `python -m agent.ingestion` directly can save a reference to `__main__.medical_tokenizer` in the BM25 file. A different process may then fail to load it. The API imports the function under its reusable module name, `agent.ingestion.medical_tokenizer`.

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

For a terminal-only question after indexing, run `uv run --locked python -m agent.answer_generation "Which pages discuss asthma?"`. This uses the same pipeline without HTTP and prints the answer text only. The question can remain in shell history.

## 5. Ingestion

Read [agent/ingestion.py](agent/ingestion.py) alongside `ingest_data()` in [app/main.py](app/main.py). An **index** is a precomputed structure that makes later searches cheaper. Building two indexes from the same chunks lets both searches refer to the same evidence.

### Step 1. Extract pages

`load_data(DATA_DIR)` uses `Path.glob("*.pdf")` in that directory only. `PyPDFLoader` loads each PDF as page-level LangChain `Document` objects. A document here is a Python object with text in `page_content` and descriptive fields in `metadata`. Its meaning changes from a whole page to a passage after splitting.

Here is a fabricated example with only the fields we need.

```python
Document(
    page_content="Asthma appears in this chapter index.",
    metadata={"source": "data/example.pdf", "page": 3},
)
```

There is no explicit optical character recognition stage. If a scanned page yields little text, the search stages have little to work with.

### Step 2. Split long pages

`split_document()` uses `RecursiveCharacterTextSplitter`. It tries paragraph breaks, line breaks, a period followed by a space, spaces and finally individual characters. Starting with larger boundaries helps keep related sentences together.

The target maximum is **1,000 characters**, measured with Python's `len`. The splitter aims for **200 characters of overlap** so a thought near a boundary can appear in both neighbors. The exact overlap depends on the boundaries. Pages are split independently. A paragraph spanning two PDF pages can still be separated. Smaller chunks give more precise matches but can lose context. Larger chunks send more surrounding text to the model.

### Step 3. Make page labels readable

`add_page_numbers()` adds `page_number = page + 1` to each chunk. Our example retains `page: 3` and gains `page_number: 4`. This value later becomes `[Medical_book.pdf, Page 4]` for a chunk from that file. The PDF's fourth physical page might print a different number because of a cover or preface. Missing `page` defaults to zero, so missing metadata can produce a misleading page 1.

### Step 4. Store embeddings in Chroma

`create_vectorstroe()` is the actual function spelling. It gives each chunk an ID derived with SHA-256 from the source path, original page, position in the full chunk list and text. Identical inputs yield the same ID. Moving a file or changing earlier chunks can change IDs.

An **embedding** is a list of numbers representing text for similarity search. `OpenAIEmbeddings` sends the chunk text to `qwen3-embedding-8b`. Chroma stores vectors, text and metadata in the `medical_knowledge` collection under `DB/vectordb/`. A question must be embedded with a compatible model so its numbers can be compared with the stored ones.

### Step 5. Store keywords for BM25

`create_bm25_index()` prepares a local keyword retriever with `k=10`. BM25 rewards matching terms, gives more weight to uncommon terms and accounts for passage length. Repeating the same word has diminishing benefit.

`medical_tokenizer()` lowercases text and uses a regular expression to extract words. Try predicting the result before reading the second line.

```python
medical_tokenizer("COVID-19, 500mg and 2.5 mg")
# ['covid-19', '500mg', 'and', '2', '5', 'mg']
```

Hyphenated words and joined units survive. Decimal punctuation splits numbers. This is a search helper with no understanding of quantities.

Python's `pickle` saves the retriever to `bm25_medical_index.pkl`, including a reference to its tokenizer function. **Only load a pickle built by trusted project code.** Loading an untrusted pickle can execute code. Both generated indexes are ignored by Git and contain source material.

### Rebuilding after changes

Chroma inserts new IDs and updates matching ones. Old IDs can survive after a PDF is removed or re-split. The BM25 file is overwritten. A failed build between these writes can leave two different versions of the book.

1. Stop all local server processes. Confirm you are in the intended checkout.
2. Move the generated `DB/vectordb/` directory and `bm25_medical_index.pkl` file to a private backup location outside the checkout. Leave the rest of `DB/` and the source PDFs in place.
3. Start one development server, run the ingestion route once and inspect a known passage with retrieval.
4. Restart any other workers so they open the new pair of indexes. Keep backups protected like the source documents.

Rebuild after changing PDFs, splitting, page metadata or embedding models. Recreate BM25 after changing its tokenizer or stored `k`. Ordinary answer prompt edits only require reloading code.

## 6. HTTP and validation

Return to [app/main.py](app/main.py). A **route** pairs an HTTP method and a path with a Python function. A line such as `@app.post("/api/ask")` is a decorator. When Python imports the module, it registers the function below that line with FastAPI.

| Method and path | Handler | Input | Success result |
|---|---|---|---|
| `GET /` | `home` | None | Welcome message |
| `GET /health` | `health` | None | `status` (liveness only) |
| `GET /chat` | `chat` | None | Chat page |
| `POST /api/ingest` | `ingest_data` | Reads local PDFs | `number_of_chunks` and `message` |
| `POST /api/retrieve` | `retrieve_chunks` | JSON body with `query` of 1–1,000 characters, optional `top_n` of 1–20 | List of documents with text and metadata |
| `POST /api/ask` | `ask` | JSON body with `question` of 1–1,000 characters | `answer` and `source_pages` |
| `POST /api/ask/stream` | `ask_stream` | Same as `/api/ask` | Server-sent events ending in `done` or `error` |

**JSON** is a text format for exchanging objects, lists and simple values. This is the complete request body for our example.

```json
{"question": "Which pages discuss asthma?"}
```

FastAPI reads the parameter annotation `request: QuestionRequest`. Pydantic checks the incoming fields against [the model definitions](pydantic_models/initial_pydantic_models.py) and builds an object. The handler reads `request.question`. Missing, empty or overlong questions produce HTTP 422 before retrieval starts. Length checks apply after surrounding whitespace is stripped, so whitespace-only strings are rejected. They do not check the topic. The retrieval route has its own `RetrieveRequest` model.

`ask()` calls `get_answer_generator().answer(request.question)`. The return annotation `-> AnswerResponse` tells FastAPI the expected response structure. Unhandled exceptions inside the handler's try block become a generic HTTP 503. The retrieval route handles failures the same way; the other routes lack that wrapper.

**Streaming.** `ask_stream()` calls `stream_answer()`, which yields the passages, the answer pieces and a final `AnswerResponse`. The response status is already 200 when a later step fails, so failure arrives as an `error` event.

**Privacy boundary.** POST keeps questions out of URLs and access logs. The pipeline's explicit error logs record exception types. This does not guarantee privacy across clients, proxies or hosted services. Keep the development server local.

## 7. Retrieval

The first line of `AnswerGenerator.answer()` calls `self._retrieve(question)`. In the running app, this is [ContextRetriever.retrieve](agent/context_retrieval.py). The retrieval endpoint enters here directly. Both paths need a good set of passages before an answer can be useful.

### A. Turn one question into several searches

[transform_query()](agent/query_transformation.py) sends the question and `QUERY_TRANSFORM_PROMPT` from [prompts.py](agent/prompts.py) to a large language model (LLM). The system message describes the task and the human message carries the user's question. The model is asked for three clinical variations and one broader **step-back query**. A broader query can recover background information that very specific wording misses.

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

`_expand_query()` puts the original first, then the variations, then the broader query. It drops blank entries and exact repeats while preserving order. This example gives five searches. If transformation raises an exception, the code logs a warning and searches the original question alone.

### B. Search both indexes per query

`_retriever.batch(...)` runs the queries with a default concurrency limit of five. Concurrency lets several searches wait on network calls at the same time. It can also increase pressure on the provider. The result is a list of lists, one ranked document list per query.

For each query [get_hybrid_retriever()](agent/retrieval.py) combines two rankings.

| Search | How it works | Default candidates per query | Weight |
|---|---|---:|---:|
| BM25 | Tokenize the query and look for matching words in the saved index | 10 | 0.4 |
| Chroma | Embed the query and look for nearby stored vectors | 6 | 0.6 |

The raw scores use different scales. LangChain's `EnsembleRetriever` uses **weighted reciprocal rank fusion** to combine positions. Each list contributes `weight / (60 + rank)` for a matching passage, starting at rank 1. The constant 60 is the installed library's default. A passage that appears in both lists earns both contributions.

| Fictional passage | Keyword rank | Vector rank | Combined contribution |
|---|---:|---:|---:|
| A | 2 | 3 | 0.4/62 + 0.6/63 ≈ 0.01598 |
| B | absent | 1 | 0.6/61 ≈ 0.00984 |

A wins this comparison because both searches found it. The weights describe ranking influence. They do not reserve a percentage of the final slots. The merge happens separately for each query.

### C. Remove duplicates across queries

Suppose the first two lists are `[A, B]` and `[B, C]`. The nested loops use `unique_docs.setdefault(doc.page_content, doc)` to keep `[A, B, C]`. A dictionary remembers insertion order and `setdefault` leaves an existing value alone. This saves reranking work. Identical text on two different pages keeps only the first copy's metadata. Slightly different overlapping text can still appear twice.

### D. Rerank against the original question

A broader search may find passages about other respiratory topics. [CrossEncoderReranker](agent/reranker.py) asks a hosted model to judge each passage together with the **original question**. This joint comparison is more work than looking up nearby vectors, so it runs on the shortlist.

1. `_format()` adds a specific instruction, query and document wrapper for names containing `qwen3-reranker`. The endpoint expects the client to do this. Other models receive plain text.
2. The reusable HTTPX client sends the model name, question, passage texts and `top_n` to `/rerank` under the configured base URL.
3. The response contains indexes into the submitted list. For `[A, B, C]`, index 2 means C. The code copies C's text and metadata and adds a floating-point `relevance_score`. The provider's result order becomes the final order.
4. Empty candidates skip the network call. A reranking exception falls back to the first `top_n` candidates in deduplicated search order. Fallback documents can lack a score.

The default final limit is six. The retrieval endpoint accepts `top_n` to override it for one call. This changes the requested final count without changing the initial 10 and 6 search sizes. There is no minimum relevance cutoff. A returned passage can still be a poor match.

## 8. Answer generation

Follow [AnswerGenerator.answer()](agent/answer_generation.py) after retrieval returns.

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

To understand where `self._retrieve` comes from, read the two `get_*` functions from the outside in.

```text
get_answer_generator()
    get_context_retriever()
        load .env and RetrievalSettings
        open Chroma and load the BM25 pickle
        build EnsembleRetriever and CrossEncoderReranker
        return ContextRetriever(transform_query, hybrid search, reranker, ...)
    read GenerationSettings and create ChatOpenAI
    return AnswerGenerator(retriever.retrieve, llm)
```

A **factory** is a function that assembles objects. A class's `__init__` stores the pieces it receives. Passing in those pieces is called **dependency injection**. For example, `retriever.retrieve` without parentheses passes a callable method. Later, `self._retrieve(question)` runs it. Tests can pass a small function that returns fixed passages instead.

`Callable[[str], list[Document]]` describes a function taking one string and returning a list of documents. The `Reranker` protocol describes the required `rerank` method. A test double can implement that method without inheriting the hosted client.

Both factories use `@lru_cache(maxsize=1)`. With no arguments there is one reusable result per factory per Python process. Construction happens on first use. The cached objects hold the indexes, clients and settings. Questions and answers are not cached by these decorators.

After a successful API ingestion, `ingest_data()` clears both caches. Clearing only the retriever cache would leave the existing answer generator holding the old bound method. The next request rebuilds what it needs. Separate worker processes have separate caches, so restart all workers after an external rebuild or settings change.

## 10. Configuration

[agent/config.py](agent/config.py) locates the project root from its own file path. Pydantic Settings reads environment variables and the root `.env` file, applies the prefix for each settings class and validates values when the class is instantiated. Unrelated entries in the file are ignored.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Required for live use | Authenticates hosted calls |
| `RAG_RERANKER_MODEL` | `qwen3-reranker-0.6b` | Passage scoring model |
| `RAG_RERANKER_BASE_URL` | `https://api.siemens.com/llm/v1` | Base for the rerank request |
| `RAG_RERANKER_TIMEOUT` | 30 seconds | Positive HTTP timeout |
| `RAG_RERANKER_TOP_N` | 6 | Default final passage count, at least 1 |
| `RAG_MAX_QUERY_CONCURRENCY` | 5 | Parallel query limit, at least 1 |
| `LLM_MODEL` | `qwen-3.8-27b` | Final answer model |
| `LLM_BASE_URL` | `https://api.siemens.com/llm/v1` | Final answer endpoint base |
| `LLM_TIMEOUT` | 120 seconds | Positive answer client timeout |
| `LLM_MAX_RETRIES` | 2 | Answer client retry limit, zero or greater |

**Two model choices live in code.** Query transformation uses `qwen-3.6-27b` in [query_transformation.py](agent/query_transformation.py). Embedding uses `qwen3-embedding-8b` in both [ingestion.py](agent/ingestion.py) and [retrieval.py](agent/retrieval.py). Both use the Siemens URL directly. Changing `LLM_BASE_URL` affects only final generation. Check all four stages before testing another provider.

The PDF folder, BM25 file and Chroma directory are all resolved from the source file location, not the current working directory. Keep the duplicate `COLLECTION_NAME` constants in ingestion and retrieval aligned.

## 11. Offline lab

Try this in PowerShell after dependency setup. It uses the real answer class with synthetic passages and a fake chat model. No PDF, index, API key or running server is needed.

```powershell
@'
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from agent.answer_generation import AnswerGenerator, format_docs_with_pages

docs = [
    Document(page_content="Chapter overview.", metadata={"page_number": 9}),
    Document(page_content="Asthma appears in this chapter index.", metadata={"page_number": 4}),
    Document(page_content="Further reading.", metadata={"page_number": 9}),
]
print(format_docs_with_pages(docs))

def retrieve(question):
    return docs

model = FakeListChatModel(responses=["  The chapter index mentions asthma [Unknown, Page 4].  "])
generator = AnswerGenerator(retrieve, model)
print(generator.answer("Which pages discuss asthma?").model_dump_json())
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

Run one test while editing, then the full suite.

```powershell
uv run --locked python -m pytest -q tests/test_context_retrieval.py::test_returns_search_order_when_reranking_fails
uv run --locked python -m pytest -q
```

For a debugger exercise, set a breakpoint at `candidates = list(unique_docs.values())` in [context_retrieval.py](agent/context_retrieval.py). Debug the first test in [test_context_retrieval.py](tests/test_context_retrieval.py) with the project's virtual environment. Inspect `queries`, `batch_results` and `unique_docs`. Each fake search returns a common passage plus its own query. You should see three queries and four unique texts in order, `shared`, `question`, `variation`, `broader`.

The suite checks pipeline behavior with controlled inputs. It does not establish PDF extraction quality, provider availability, live ranking quality or clinical accuracy. For a manual quality check, choose a synthetic question with a known page, inspect retrieval, then compare each generated claim with that page. Also try a question the book cannot answer and record whether the model declines.

## 12. Troubleshooting

Find the earliest stage where the actual result differs from what you expected. Fix that stage before adjusting the next one.

| Symptom | What to check first |
|---|---|
| `No module named 'agent'` | Run from the root with `uv run --locked python -m pytest -q`. Check that the editor uses the project virtual environment. |
| Welcome route works but asking fails | The welcome route skips model and index initialization. Check the key, endpoint access and both generated paths. |
| No chunks or ingestion fails before indexing | Verify top-level PDF files, readable text and the server's current directory. Look for the loaded page and split counts in the server console. |
| `UnicodeEncodeError` during ingestion | Set `$env:PYTHONUTF8 = "1"` in the server terminal before starting Python again. |
| Missing BM25 file or `Can't get attribute 'medical_tokenizer'` | Confirm the file exists in the project root. Rebuild the local index through the API so pickle can import the tokenizer. |
| HTTP 422 | Check method, field name, length and range. Asking takes `question` and retrieval takes `query`, both in POST JSON. |
| HTTP 503 from asking | Check the exception type in the server log. Try retrieval with a synthetic query. If it works, inspect answer model access and settings next. |
| Search succeeds despite a warning | Transformation failure uses one original query. Reranking failure uses search order. A hybrid search failure itself has no equivalent fallback. |
| Unexpected pages or old content | Compare extracted text and physical PDF positions. Look for repeated text, multiple PDFs or stale Chroma IDs. Follow the clean rebuild procedure if inputs changed. |
| Good passages, poor answer | Inspect the formatted context and answer instructions using synthetic data. Check claims and citations manually. |
| Setting change has no effect | Check the prefix, shell overrides and hardcoded models. Restart the server to refresh cached objects. |

### How to isolate a problem

- If the **page text** is wrong, inspect `load_data` and `split_document`.
- If the **right text exists but is absent from candidates**, inspect the query plan and each search list before reranking.
- If the **right candidate disappears**, inspect deduplication, reranker order and the final limit.
- If the **right evidence reaches the model**, inspect `format_docs_with_pages`, `ANSWER_PROMPT` and the response assembly.

Use breakpoints and fabricated data for these investigations. Avoid adding request bodies, document text, keys or authorization headers to logs.

## 13. First changes

Choose a small change and predict which code, tests and stored data it touches.

| Goal | Where to work | How to verify |
|---|---|---|
| Try a different number of passages | Use `top_n` on retrieval first. Change `RAG_RERANKER_TOP_N` for the default. | Compare returned text and pages for the same example question. No rebuild needed. |
| Improve answer instructions | Edit `ANSWER_PROMPT` in [prompts.py](agent/prompts.py). | Run the answer tests and inspect a controlled live example. A fake model cannot judge the new wording. |
| Change splitting or keyword handling | Edit [ingestion.py](agent/ingestion.py). | Start with synthetic pages and assertions on text and metadata. Rebuild affected indexes before evaluating retrieval. |
| Distinguish PDFs in citations | Trace `source` from metadata through formatting, prompt, response schema and client. | Test two files with the same page number and verify the answer identifies the intended file. |

A useful first exercise is to add an offline test for a document without `page_number`. Predict the context label and the returned page list, then check both. The current formatter uses `Page Unknown` and the response omits the missing number. This small exercise crosses the boundary between model input and API output.

Before submitting a change, run the suite, review `git status --short` and `git diff`, and update [ARCHITECTURE.md](ARCHITECTURE.md) when pipeline behavior, routes or models change. Keep generated indexes and credentials out of the commit.

**You are ready to work on the project when you can explain** how a page gets its label, why a single question creates multiple searches, which calls leave the machine, what happens when reranking fails and why the returned page list alone cannot prove that an answer is correct.

