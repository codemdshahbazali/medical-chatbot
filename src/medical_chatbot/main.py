from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from medical_chatbot.api import chat, ingestion, pages
from medical_chatbot.api.middleware import request_id_middleware
from medical_chatbot.config import WEB_DIR, Settings, load_settings
from medical_chatbot.request_logging import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    if app.state.http_client is not None:
        app.state.http_client.close()


def create_app(load_settings: Callable[[], Settings] = load_settings) -> FastAPI:
    """Settings load on first use, so the app starts without an API key or index."""
    configure_logging()
    app = FastAPI(lifespan=lifespan)
    app.state.load_settings = load_settings
    app.state.services = None
    app.state.services_lock = Lock()
    app.state.http_client = None
    app.state.ingest_lock = Lock()
    app.add_middleware(request_id_middleware)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    for module in (pages, chat, ingestion):
        app.include_router(module.router)
    return app


app = create_app()
