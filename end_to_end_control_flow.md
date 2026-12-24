# End-to-End Control Flow

## Two Separate Flows

This project has a setup flow that builds searchable indexes, and a request flow that uses those indexes to answer a question. The selected `ask` handler is the entry point for the second flow.

```mermaid
flowchart TD
    PDF["PDFs in data/"] --> INGEST["Load pages, split into chunks, add page numbers"]
    INGEST --> CHROMA["Chroma vector index"]
    INGEST --> BM25["BM25 keyword index"]

    CLIENT["POST /api/ask"] --> VALIDATE["FastAPI validates QuestionRequest"]
    VALIDATE --> ROUTE["app.main.ask"]
    ROUTE --> AG["AnswerGenerator"]
    AG --> CR["ContextRetriever"]
    CR --> TRANSFORM["Expand into search queries"]
    TRANSFORM --> SEARCH["Hybrid search: BM25 + vector"]
    SEARCH --> DEDUP["Deduplicate chunks"]
    DEDUP --> RERANK["Rerank against original question"]
    RERANK --> CHECK{"Any chunks?"}
    CHECK -->|No| FIXED["Return insufficient-context message"]
    CHECK -->|Yes| PROMPT["Send question and page-labelled chunks to answer model"]
    PROMPT --> RESPONSE["Answer plus source_pages"]
    FIXED --> RESPONSE
    CHROMA --> SEARCH
    BM25 --> SEARCH
```

## The Request Path

1. FastAPI receives `POST /api/ask` with JSON like `{"question": "..."}`. It validates the body against `QuestionRequest`: the question must be 1–1000 characters. Invalid input is rejected with a 422 response before `ask` runs.

2. `ask` calls `get_answer_generator().answer(request.question)`. The first call creates the generator; later calls reuse it because the factory is cached. The generator factory also gets the cached context retriever and creates the answer-model client and prompt chain. See [app/main.py](app/main.py) and [agent/answer_generation.py](agent/answer_generation.py).

3. `AnswerGenerator.answer()` asks the context retriever for documents. If none are returned, it immediately returns a fixed “not enough information” answer and an empty `source_pages` list. The answer model is **not** called in that case.

4. `ContextRetriever` first tries to transform the original question into three clinical variations and one broader query. It searches with those plus the original question, for up to five queries total. If transformation fails, it logs only the exception type and searches using just the original question. See [agent/context_retrieval.py](agent/context_retrieval.py) and [agent/query_transformation.py](agent/query_transformation.py).

5. Each query goes through the hybrid retriever: BM25 keyword search helps find exact terms, while Chroma vector search helps find passages with similar meaning. Their results are combined using weights of `0.4` and `0.6`, respectively. The queries are batched with up to five running concurrently. See [agent/retrieval.py](agent/retrieval.py).

6. The retriever removes duplicate chunks by their text, then the reranker scores the remaining candidates against the **original** question and returns up to six by default. If reranking fails, it keeps the first candidates in search order instead. The reranker calls the hosted `/rerank` endpoint; its Qwen-specific input formatting is in [agent/reranker.py](agent/reranker.py).

7. `AnswerGenerator` formats the selected chunks with their page numbers and sends those, the original question, and the answer instructions to the answer model. The prompt says to use only the supplied context, cite pages, and not guess when context is insufficient. The result is stripped of surrounding whitespace. `source_pages` is a sorted, unique list of the `{file, page}` pairs supplied to the model; it does not necessarily mean every listed page was cited in the answer. It is empty if the model replies with only the insufficient-context message. See [agent/prompts.py](agent/prompts.py).

8. FastAPI serializes the `AnswerResponse` into JSON. If an uncaught error occurs in the route’s `try` block, it logs the exception **type**, not the question or document text, and returns a generic 503 response. Transformation and reranking failures are handled earlier as fallbacks; failures in required steps such as search or answer generation can reach this 503 handler.

## The Chat Page Path

The page at `GET /chat` sends questions to `POST /api/ask/stream`. Validation and steps 3–7 are the same, through `AnswerGenerator.stream_answer()`. Instead of one JSON response, the browser receives `status`, `passages`, `token` and `done` events. A failure after the stream starts arrives as an `error` event, and the page discards the partial answer. See [static/js/index.js](static/js/index.js).

## Where the Indexes Come From

Before answering questions, the app needs indexes built from the PDFs. `POST /api/ingest` loads PDFs in `data/`, splits each page into overlapping chunks, adds a one-based `page_number`, builds the Chroma vector index and saves the BM25 index. After that, it clears both cached factories so the next request rebuilds them using the new indexes. The implementation is in [agent/ingestion.py](agent/ingestion.py) and the route is in [app/main.py](app/main.py).

When the context retriever is first built, it opens Chroma and loads the BM25 pickle. Those indexes are local; query transformation, embedding, reranking, and answer generation use hosted models. So questions and retrieved passages are sent to the configured endpoint. The tests use fake models and retrievers to check the fallback and no-context behavior offline; see [tests/test_context_retrieval.py](tests/test_context_retrieval.py) and [tests/test_answer_generation.py](tests/test_answer_generation.py).

The whole system is intended for educational answers grounded in the reference PDFs, not for diagnosis or treatment. **Do not enter real patient data.**
