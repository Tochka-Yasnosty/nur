FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY fastapi ./fastapi
COPY ml ./ml

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/fastapi:/app" \
    ML_INFERENCE_BACKEND="mock"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "fastapi", "--host", "0.0.0.0", "--port", "8000"]
