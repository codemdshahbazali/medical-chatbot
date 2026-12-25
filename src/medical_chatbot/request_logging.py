"""Application logs, tagged with the ID of the request that caused them."""

import logging
from contextvars import ContextVar

request_id: ContextVar[str] = ContextVar("request_id", default="-")


def add_request_id(record: logging.LogRecord) -> bool:
    record.request_id = request_id.get()
    return True


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.addFilter(add_request_id)
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s",
        handlers=[handler],
    )
    # INFO for this project's loggers only, so libraries stay quiet
    logging.getLogger("medical_chatbot").setLevel(logging.INFO)
