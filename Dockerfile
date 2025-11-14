FROM python:3.13-slim

LABEL org.opencontainers.image.source=https://github.com/proapi/rag-core

ENV PYTHONUNBUFFERED=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY . /app

WORKDIR /app

RUN uv sync --frozen --no-cache

# Run the application.
CMD ["uv", "run", "rag-api"]
