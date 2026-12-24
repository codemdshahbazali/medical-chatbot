import logging
from functools import lru_cache
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import CHAT_PAGE, VECTOR_STORE_DIR
from src.generation import Answer, Chatbot, LLMError, Turn, load_chatbot
from src.prompt import DISCLAIMER
from store_index import store_embeddings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Medical Chatbot API")

# Two ingestions at once would write the same index files and corrupt them.
# This protects a single server process, which is all we run.
_indexing_lock = Lock()


class StoreIndexResponse(BaseModel):
    status: str
    vector_store_path: str
    chunks_stored: int


class ChatRequest(BaseModel):
    # Limits stop one request from running up a huge LLM bill
    question: str = Field(min_length=3, max_length=500, pattern=r"\S")
    # The client sends earlier turns back, so the server stores no medical chats
    history: list[Turn] = Field(default_factory=list, max_length=20)


class ChatResponse(Answer):
    disclaimer: str = DISCLAIMER


@lru_cache(maxsize=1)
def get_chatbot() -> Chatbot:
    """Load the models on the first question, then reuse them."""
    return load_chatbot()


# Served by the API itself: same address, so the browser needs no CORS rules
@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(CHAT_PAGE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Plain `def`, not `async def`: ingestion is slow, blocking work, and FastAPI
# runs plain functions in a worker thread so /health still answers meanwhile.
@app.post("/store-index", response_model=StoreIndexResponse)
def store_index() -> StoreIndexResponse:
    if not _indexing_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Indexing is already running")
    try:
        chunks_stored = store_embeddings()
        get_chatbot.cache_clear()  # the next question must use the new index
    except ValueError as exc:
        # Something the caller can fix, e.g. no PDFs in data/
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Full details go to the log, not to the client
        logger.exception("Indexing failed")
        raise HTTPException(status_code=500, detail="Indexing failed") from exc
    finally:
        _indexing_lock.release()

    return StoreIndexResponse(
        status="success",
        vector_store_path=VECTOR_STORE_DIR.name,
        chunks_stored=chunks_stored,
    )


# Plain `def` for the same reason: searching and waiting for the LLM both block.
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = get_chatbot().ask(request.question, request.history)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="No index yet. Call POST /store-index first"
        ) from exc
    except LLMError as exc:
        logger.exception("LLM call failed")
        raise HTTPException(
            status_code=502, detail="The language model is unavailable, try again"
        ) from exc
    return ChatResponse(**result.model_dump())
