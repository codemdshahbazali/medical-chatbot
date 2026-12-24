# medical-chatbot

End-to-End Medical Chatbot

For how the system works, with diagrams, see [ARCHITECTURE.md](ARCHITECTURE.md).

## Chat UI

Set `OPENAI_API_KEY` in `.env`, then start the server:

```bash
uv sync
uv run fastapi dev app/main.py
```

Open `http://127.0.0.1:8000/chat`. If the documents have not been ingested yet, select **Re-ingest** first.

- Answers stream in as they are written, with their source pages and the retrieved passages.
- Each question is answered on its own. Earlier messages are shown but not sent to the model.
- Enter sends a question and Shift+Enter adds a new line.
- The chat history is kept in the browser tab only; **New chat** clears it. The light or dark theme is remembered.
- **Re-ingest** rebuilds the indexes from `data/`. It calls paid models and has no authentication, so do not expose this server to others.

Answers are educational only and are not medical advice. Do not enter real patient data.

Project Details
Project details page: **[Project Link](https://www.krishnaik.in/project/end-to-end-medical-chatbot)**

Overview
Build an educational medical chatbot that uses retrieval-augmented generation (RAG) to answer questions based on a collection of medical documents. The application should retrieve relevant information from the documents and use it to generate responses through a web interface.

This is a learning project, not a medical device or a substitute for professional medical advice. Do not use real patient information or rely on the chatbot for diagnosis or treatment.

Objectives
Process a collection of approved medical PDF documents into a searchable knowledge base.
Retrieve relevant information for a user's question and use it to generate an answer.
Show the sources used, and clearly indicate when the available information is insufficient.
Provide a simple web-based chat interface.
Handle invalid input and service errors gracefully.
Document and test the application, including questions that the knowledge base cannot answer.
Suggested Technology Stack
Python 3.10
Flask for the web application
LangChain for orchestration
A Hugging Face sentence-transformer model for embeddings
Pinecone for vector storage and retrieval
An OpenAI model for response generation
Docker, GitHub Actions, and AWS EC2/ECR for deployment
Choose and justify implementation details such as document processing, chunking, retrieval, prompts, and testing. Discuss any proposed substitutions with the team.

Getting Started
Create your own project repository and a Python 3.10 environment. For example:

conda create -n medibot python=3.10 -y
conda activate medibot

Select and install the dependencies needed for your implementation. Record them in a dependency file and document how to install them.

Obtain access to the model and vector database services you choose. Check their pricing and usage limits before running the application.

Configure credentials using environment variables or a local .env file. Never commit credentials or share populated .env files.

Obtain an approved medical document collection. Confirm that you have permission to use and share it; use an openly licensed alternative if necessary.

Implement and document the steps for preparing the knowledge base and running the application locally.

## FastAPI Installation With uv

The current project requires Python 3.12 or newer and uses `uv` for dependency management. From the project root, install the declared dependencies with:

```bash
uv sync
```

FastAPI can be added in two ways:

| Command | What it installs |
| --- | --- |
| `uv add fastapi` | FastAPI and its required dependencies. |
| `uv add "fastapi[standard]"` | The same FastAPI framework plus optional tools, including Uvicorn, the FastAPI CLI, HTTPX, Jinja2, and form/email validation support. |

This project uses `fastapi[standard]` for the bundled tools. The `[standard]` syntax selects optional dependencies; it is not a different version of FastAPI. Uvicorn is also declared explicitly, but `uv` resolves shared dependencies without installing duplicate copies.

Once `app/main.py` defines a FastAPI instance named `app`, start the development server with:

```bash
uv run fastapi dev app/main.py
```

Alternatively, run Uvicorn directly:

```bash
uv run uvicorn app.main:app --reload
```

The application will be available at `http://127.0.0.1:8000`, with interactive API documentation at `http://127.0.0.1:8000/docs`. These commands use development reload behavior and are not production deployment commands.

## FastAPI Basics

An **API** is a way for programs to communicate. A client, such as a browser or another application, sends an HTTP request to a server. The server processes it and sends an HTTP response containing a status code and, often, data in JSON format. JSON represents data using structures such as objects, arrays, strings, and numbers.

FastAPI is a Python framework for building these APIs. You create a FastAPI application, register Python functions for specific HTTP methods and paths, and run it using a server such as Uvicorn. A registered method and path, such as `POST /api/retrieve`, is called an **endpoint** or **route**. `GET` usually requests data; other HTTP methods include `POST`, `PUT`, and `DELETE`.

FastAPI uses Python type hints to read and validate request data. It also generates interactive documentation automatically: open `http://127.0.0.1:8000/docs` while the server is running to see the routes, enter parameters, and try requests. The alternative documentation is at `http://127.0.0.1:8000/redoc`.

## Understanding app/main.py

The following sections walk through the complete application in [app/main.py](app/main.py). The document-loading and vector-search operations themselves are defined in [agent/ingestion.py](agent/ingestion.py).

### Imports and application

```python
from fastapi import FastAPI
from agent import ingestion

app = FastAPI()
```

`FastAPI` is the class used to create the application. `ingestion` is this project's module for loading PDFs, creating embeddings, and working with the vector store. `app = FastAPI()` creates the application object on which routes are registered. In `uvicorn app.main:app`, `app.main` identifies the Python module and the final `app` identifies this object.

### The home endpoint

```python
@app.get("/")
def home():
	return {
		"message": "Welcome to RAG based Medical Chatbot"
	}
```

`@app.get("/")` is a Python decorator. It registers the function immediately below it as the handler for a `GET` request to `/`. When a client requests that path, FastAPI calls `home()` and converts the returned Python dictionary to a JSON response. A successful response normally has HTTP status `200`:

```json
{"message": "Welcome to RAG based Medical Chatbot"}
```

With the server running, visit `http://127.0.0.1:8000/` in a browser to try it.

### The ingestion endpoint

```python
@app.post("/api/ingest")
def ingest_data():
	all_documents = ingestion.load_data(ingestion.DATA_DIR)
	chunks = ingestion.split_document(all_documents)
	ingestion.create_vectorstroe(chunks)

	return {
		"number_of_chunks": len(chunks),
		"message": f"{len(chunks)} chunks ingested successfully."
	}
```

This decorator registers `ingest_data()` for `POST /api/ingest`. When called, the function:

1. Loads PDF files directly inside the `data` directory as documents. The directory is resolved from the project root, regardless of where you start the server.
2. Splits the documents into overlapping text chunks, which are smaller pieces suitable for search.
3. Calls `create_vectorstroe` (the function's current spelling) to generate embeddings and store the chunks in the persistent Chroma collection under `DB/vectordb`. An embedding is a numerical representation of text used for similarity search.
4. Returns a JSON object containing the number of chunks and a message. For example, a successful run that produces 12 chunks returns `{"number_of_chunks": 12, "message": "12 chunks ingested successfully."}`.

Before calling it, put approved, non-sensitive PDFs in `data/` and configure access to the embedding service in `agent/ingestion.py`. The current implementation points to `https://api.siemens.com/llm/v1` and uses the `qwen3-embedding-8b` model. It loads environment variables from `.env`; configure the credentials expected by the OpenAI-compatible client, typically `OPENAI_API_KEY`, and ensure the service and model are accessible to you. Do not commit credentials. Calls may incur service charges. Missing PDFs, credentials, or service access can prevent successful ingestion.

Call it only when you intend to run ingestion, for example from `/docs`. It uses `POST` because it writes to the vector store and may call a paid service. It has no authentication yet.

### The retrieval endpoint

```python
@app.post("/api/retrieve")
def retrieve_chunks(request: RetrieveRequest):
	return get_context_retriever().retrieve(request.query, top_n=request.top_n)
```

This route handles `POST /api/retrieve`. FastAPI reads `query` (1-1000 characters) and the optional `top_n` (1-20) from the JSON body, and returns a `422` validation response if either is invalid. Using a body keeps medical questions out of URLs and access logs.

The function returns retrieved document chunks, not a generated medical answer. Retrieval requires access to the hosted models and a populated index; if it fails, the endpoint returns `503`.

After ingestion, open `/docs`, expand `POST /api/retrieve`, select **Try it out**, enter this body, and select **Execute**:

```json
{"query": "cancer", "top_n": 3}
```

### Request flow

For any of these routes, the client sends a request to Uvicorn, FastAPI matches its HTTP method and path to a registered function, validates any parameters, calls the function, and serializes its return value into a response. The endpoint functions are ordinary synchronous Python functions (`def`); FastAPI handles running them when requests arrive. These sections cover the basic routes; see [Chat UI](#chat-ui) and [Asking questions](#asking-questions) for the chat page and answer routes.

## Retrieval pipeline

`POST /api/retrieve`, with a JSON body such as `{"query": "cancer", "top_n": 3}`, now runs the full pipeline in [agent/context_retrieval.py](agent/context_retrieval.py): query transformation, hybrid (BM25 + vector) search, deduplication and cross-encoder re-ranking. This replaces the direct vector search described above. `top_n` is optional (1-20).

Run ingestion before the first query. Re-ranking uses the hosted `qwen3-reranker-0.6b` model and authenticates with `OPENAI_API_KEY`. Settings can be overridden in `.env`:

| Variable | Default |
| --- | --- |
| `RAG_RERANKER_MODEL` | `qwen3-reranker-0.6b` |
| `RAG_RERANKER_BASE_URL` | `https://api.siemens.com/llm/v1` |
| `RAG_RERANKER_TIMEOUT` (seconds) | `30` |
| `RAG_RERANKER_TOP_N` | `6` |
| `RAG_MAX_QUERY_CONCURRENCY` | `5` |

Run the tests with `uv run pytest`.

### Asking questions

`POST /api/ask` with `{"question": "..."}` retrieves context and returns a cited answer plus `source_pages`, a list of `{file, page}` pairs. Answers are educational only and are not medical advice. From the command line:

```bash
uv run python -m agent.answer_generation "What are the symptoms of anemia?"
```

`POST /api/ask/stream` takes the same body and returns server-sent events: `status`, `passages`, `token`, then `done` with the final answer and `source_pages`, or `error`. With no retrieved context, `passages` and `token` are skipped. Replace any streamed text with the `done` answer, and treat a stream that ends without `done` as incomplete.

Model settings: `LLM_MODEL` (default `qwen-3.8-27b`), `LLM_BASE_URL`, `LLM_TIMEOUT` and `LLM_MAX_RETRIES`.

## Query Transformations for RAG

Query transformation can improve retrieval by reformulating a question before searching the knowledge base. Three complementary techniques are:

- **Query rewriting:** Make the original question more specific and detailed to improve relevance.
- **Step-back prompting:** Ask a broader question to retrieve background context.
- **Sub-query decomposition:** Split a complex question into two to four simpler questions to cover its different aspects.

For example, a question about climate change's environmental impacts could be rewritten to mention temperature and biodiversity, generalized to ask about climate change's overall effects, or decomposed into questions about biodiversity, oceans, weather, and terrestrial environments. These techniques can be used individually or combined. A GPT-4 model with a separate prompt template for each technique is one possible implementation.

These are potential retrieval enhancements, not features of the current `/api/retrieve` endpoint, which searches the original query directly. The separate [query validation and transformation example](data/query_validation_transformation.py) uses rule-based normalization rather than these LLM-based techniques. Improved retrieval is not guaranteed and should be evaluated against representative questions and source documents.

Deployment
After the application works locally, containerize it with Docker and, if deployment is part of the assignment, build a GitHub Actions pipeline for AWS ECR and EC2. Use GitHub secrets for credentials and least-privilege AWS permissions. Document any infrastructure and operating costs.

Deliverables
Source code and dependency specifications in your own repository.
Setup, configuration, indexing, and local run instructions.
A working chat interface with source references and an appropriate response when evidence is unavailable.
Tests or a documented evaluation covering supported questions, unsupported questions, and error handling.
A brief explanation of architecture, design choices, limitations, and any deployment steps.
Safety and Privacy
Use only approved, non-sensitive data; do not enter real patient information.
Clearly label responses as educational and direct users to qualified professionals for medical decisions.
Avoid logging sensitive inputs, credentials, or full conversation contents by default.
Treat retrieved information as potentially incomplete or outdated and avoid presenting unsupported answers as fact.

Free resources
Embedding - https://jina.ai/
LLM - https://aistudio.google.com/prompts/new_chat?model=gemini-3.8-flash or https://console.groq.com/keys

Tech stack & Tools
------------------------------------------
Langchain
Fast API (Rest API/Websocket)
Async IO & Pydantic
Pinecone
Docker, AWS (AWS ECR, AWS EC2)
Streamlit/HTML-CSS
