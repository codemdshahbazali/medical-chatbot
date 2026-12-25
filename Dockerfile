FROM python:3.12-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-editable

FROM python:3.12-slim-trixie
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/DB /app/data \
    && chown app:app /app/DB
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" APP_HOME=/app PYTHONUNBUFFERED=1
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
# One worker: ingestion reloads the indexes only in the process that ran it
CMD ["uvicorn", "medical_chatbot.main:app", "--host", "0.0.0.0", "--port", "8000"]
