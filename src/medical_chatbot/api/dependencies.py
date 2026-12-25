"""Access to the services shared by all requests."""

from collections.abc import Callable
from functools import partial
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request

from medical_chatbot.config import Settings
from medical_chatbot.services import Services, build_services


def _build(app: FastAPI, settings: Settings) -> Services:
    # Created after settings load, because .env may hold proxy variables
    if app.state.http_client is None:
        app.state.http_client = httpx.Client()
    return build_services(settings, app.state.http_client)


def get_services(app: FastAPI) -> Services:
    """Builds once; a failed build is retried on the next call."""
    with app.state.services_lock:
        if app.state.services is None:
            app.state.services = _build(app, app.state.load_settings())
        return app.state.services


def reload_services(app: FastAPI, settings: Settings) -> None:
    with app.state.services_lock:
        app.state.services = _build(app, settings)


def service_provider(request: Request) -> Callable[[], Services]:
    # A provider lets routes turn a failed build into their own error response
    return partial(get_services, request.app)


ServiceProvider = Annotated[Callable[[], Services], Depends(service_provider)]
