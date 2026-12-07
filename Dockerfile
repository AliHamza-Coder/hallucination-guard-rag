FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.9.9 /uv /uvx /bin/

COPY pyproject.toml uv.lock alembic.ini ./
RUN uv sync --frozen --no-dev

COPY app ./app
COPY docker-entrypoint.sh ./

# Bake the free local embedding model into the image so a container needs no
# Hugging Face download at runtime. Compose pins EMBEDDING_CACHE_DIR here.
ENV EMBEDDING_CACHE_DIR=/app/models
RUN uv run --no-sync python -c "from fastembed import TextEmbedding; \
    TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/app/models').embed(['warmup'])"

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chmod +x /app/docker-entrypoint.sh \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

ENTRYPOINT ["/app/docker-entrypoint.sh"]

# create_app is a factory so importing the module never requires secrets.
CMD ["uv", "run", "--no-sync", "uvicorn", "app.main:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
