from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

from medical_chatbot.config import WEB_DIR

router = APIRouter()
templates = Jinja2Templates(directory=WEB_DIR / "templates")

# Framing is blocked so another site cannot trick a user into clicking Re-ingest
CHAT_CSP = (
    "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


@router.get("/")
def home():
    return {
        "message": "Welcome to RAG based Medical Chatbot"
    }


@router.get("/chat", include_in_schema=False)
def chat(request: Request):
    return templates.TemplateResponse(
        request, "chat.html", headers={"Content-Security-Policy": CHAT_CSP}
    )


# Liveness only: checks neither the indexes nor the paid model endpoint
@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
