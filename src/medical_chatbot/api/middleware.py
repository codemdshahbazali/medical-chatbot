import re
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from medical_chatbot.request_logging import request_id

HEADER = "X-Request-ID"
# Anything else could forge log lines
VALID_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def request_id_middleware(app: ASGIApp) -> ASGIApp:
    """Plain ASGI, so streamed responses are not buffered."""

    async def handle(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return

        received = Headers(scope=scope).get(HEADER, "")
        current = received if VALID_ID.fullmatch(received) else uuid4().hex

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[HEADER] = current
            await send(message)

        token = request_id.set(current)
        try:
            await app(scope, receive, send_with_id)
        finally:
            request_id.reset(token)

    return handle
