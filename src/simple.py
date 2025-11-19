"""
FastAPI server exposing HTTP endpoints for the RAG core service.

Start locally:
  uv run rag-api
or
  uv run uvicorn src.api.server:app --reload

OpenAPI docs:
  http://127.0.0.1:8000/docs
  http://127.0.0.1:8000/redoc
"""
from __future__ import annotations

from fastapi import FastAPI
from starlette.responses import Response


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG System API",
        description=(
            "HTTP API for indexing documents and querying with Retrieval-Augmented Generation (RAG).\n\n"
            "Key capabilities:\n"
            "- Build or rebuild the vector index from a documents directory\n"
            "- Run queries with optional source citations\n"
            "- Stream responses token-by-token\n"
            "- Upload documents to the data directory\n"
            "- Inspect configuration and index statistics\n"
            "\nDocs: /docs (Swagger UI), /redoc (ReDoc)"
        ),
        contact={
            "name": "RAG System",
            "url": "https://github.com/yourusername/rag-system",
        },
        license_info={"name": "MIT"},
        # Custom Swagger UI with token persistence
        swagger_ui_parameters={
            "persistAuthorization": True,  # Enable built-in persistence
        },
    )

    @app.get("/up")
    def up() -> Response:
        return Response(status_code=200)

    @app.get("/")
    def root() -> Response:
        return Response(status_code=200, content="Hello World!")

    return app


app = create_app()
