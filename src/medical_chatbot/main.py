import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from medical_chatbot.api import chat, ingestion, pages
from medical_chatbot.config import WEB_DIR, Settings, load_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    if app.state.http_client is not None:
        app.state.http_client.close()


def configure_logging() -> None:
    # INFO for this project's loggers only, so libraries stay quiet
    logging.basicConfig(format="%(levelname)s:%(name)s: %(message)s")
    logging.getLogger("medical_chatbot").setLevel(logging.INFO)


def create_app(load_settings: Callable[[], Settings] = load_settings) -> FastAPI:
    """Settings load on first use, so the app starts without an API key or index."""
    configure_logging()
    app = FastAPI(lifespan=lifespan)
    app.state.load_settings = load_settings
    app.state.services = None
    app.state.services_lock = Lock()
    app.state.http_client = None
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    for module in (pages, chat, ingestion):
        app.include_router(module.router)
    return app


app = create_app()
