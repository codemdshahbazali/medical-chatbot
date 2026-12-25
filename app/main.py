import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from agent.config import PROJECT_ROOT, Settings, load_settings
from app import routes


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    if app.state.http_client is not None:
        app.state.http_client.close()


def configure_logging() -> None:
    # INFO for this project's loggers only, so libraries stay quiet
    logging.basicConfig(format="%(levelname)s:%(name)s: %(message)s")
    for package in ("agent", "app"):
        logging.getLogger(package).setLevel(logging.INFO)


def create_app(load_settings: Callable[[], Settings] = load_settings) -> FastAPI:
    """Settings load on first use, so the app starts without an API key or index."""
    configure_logging()
    app = FastAPI(lifespan=lifespan)
    app.state.load_settings = load_settings
    app.state.services = None
    app.state.services_lock = Lock()
    app.state.http_client = None
    app.mount(
        "/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static"
    )
    app.include_router(routes.router)
    return app


app = create_app()
