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

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import AsyncGenerator, Dict, Optional, Any

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.openapi.utils import get_openapi
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

try:  # Python 3.8+
    from importlib.metadata import version as pkg_version, PackageNotFoundError
except Exception:  # pragma: no cover - very old Python
    from importlib_metadata import version as pkg_version, PackageNotFoundError  # type: ignore

from src.config import config
from src.indexer import RAGIndexer
from src.query_engine import QueryEngine
from src.index_status import status_tracker, IndexStatus
from src.database import index_db
from src.tasks import get_job_result, worker_ping
from src.queue import check_redis_connection, get_indexing_queue
from src.exceptions import (
    IndexNotFoundError,
    IndexCreationError,
    StorageError,
    QueryError,
    LLMError,
    DocumentLoadError,
    EmbeddingError,
)
from .schemas import (
    BuildIndexRequest,
    ChatRequest,
    ConfigResponse,
    DocumentInfo,
    HealthResponse,
    IndexDetail,
    IndexesResponse,
    IndexOperationResponse,
    QueryRequest,
    QueryResponse,
    Source,
    StatsResponse,
    StorageMetadata,
    UploadResponse,
    JobStatusResponse,
)

# Logger will be configured by setup_logging() in create_app()
logger = logging.getLogger(__name__)

# Create core singletons
indexer = RAGIndexer()
query_engine = QueryEngine(indexer=indexer)

def get_service_version() -> str:
    try:
        return pkg_version("rag-core")
    except PackageNotFoundError:
        # Fallback if running from source without install
        return os.getenv("RAG_CORE_VERSION", "0.0.0-dev")


def gather_storage_metadata(storage_dir: Path) -> Optional[StorageMetadata]:
    """
    Gather metadata from storage folder files.

    Returns StorageMetadata object with file sizes and status information,
    or None if storage directory doesn't exist.
    """
    import json

    if not storage_dir.exists():
        return None

    metadata = StorageMetadata()

    # Get file sizes for main storage files
    docstore_path = storage_dir / "docstore.json"
    if docstore_path.exists():
        metadata.docstore_size_bytes = docstore_path.stat().st_size

    vector_store_path = storage_dir / "default__vector_store.json"
    if vector_store_path.exists():
        metadata.vector_store_size_bytes = vector_store_path.stat().st_size

    index_store_path = storage_dir / "index_store.json"
    if index_store_path.exists():
        metadata.index_store_size_bytes = index_store_path.stat().st_size

    # Read last_indexed.json
    last_indexed_path = storage_dir / "last_indexed.json"
    if last_indexed_path.exists():
        try:
            with open(last_indexed_path, "r") as f:
                last_indexed_data = json.load(f)
                metadata.last_indexed_at = last_indexed_data.get("last_indexed_at")
                metadata.last_indexed_at_local = last_indexed_data.get("last_indexed_at_local")
        except Exception as e:
            logger.warning(f"Failed to read last_indexed.json: {e}")

    # Read index_status.json
    status_path = storage_dir / "index_status.json"
    if status_path.exists():
        try:
            with open(status_path, "r") as f:
                status_data = json.load(f)
                metadata.current_status = status_data.get("status")
                metadata.status_message = status_data.get("message")
                metadata.status_updated_at = status_data.get("updated_at")
        except Exception as e:
            logger.warning(f"Failed to read index_status.json: {e}")

    return metadata


def create_app() -> FastAPI:
    # Configure logging for API component
    from src.logging_config import setup_logging
    setup_logging("api")

    app = FastAPI(
        title="RAG System API",
        version=get_service_version(),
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
            "url": "https://github.com/proapi/rag-core",
        },
        license_info={"name": "MIT"},
        # Custom Swagger UI with token persistence
        swagger_ui_parameters={
            "persistAuthorization": True,  # Enable built-in persistence
        },
    )

    # CORS - restrict to configured origins for security
    # Configure allowed origins in .env with ALLOWED_ORIGINS="http://localhost:3000,https://yourdomain.com"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Customize OpenAPI to include Bearer auth globally
    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        components = openapi_schema.setdefault("components", {})
        security_schemes = components.setdefault("securitySchemes", {})
        security_schemes["BearerAuth"] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": "Use your API token in the Authorization header: Bearer <token>",
        }
        # Apply globally; individual operations can override with security: []
        openapi_schema["security"] = [{"BearerAuth": []}]
        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi  # type: ignore

    # Authentication middleware: protect all routes except public ones
    PUBLIC_PATHS = {
        "/up",
        "/health",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/docs/oauth2-redirect",
    }

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):  # type: ignore
        # Allow CORS preflight and public paths
        path = request.url.path.rstrip("/") or "/"
        if request.method == "OPTIONS" or path in PUBLIC_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Not authenticated"},
                headers={"WWW-Authenticate": 'Bearer realm="rag-api"'},
            )
        token = auth_header.split(" ", 1)[1].strip()
        if token != config.API_TOKEN:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid token"},
                headers={"WWW-Authenticate": 'Bearer realm="rag-api"'},
            )

        return await call_next(request)

    @app.on_event("startup")
    def on_startup() -> None:
        # Ensure directories exist and config is sane, but don't block startup
        try:
            config.validate()
        except Exception as e:
            logger.warning("Config validation warning at startup: %s", e)

        # Enforce presence of API token for server startup
        if not config.API_TOKEN:
            logger.error("RAG_API_TOKEN is not set. Refusing to start the API server.")
            raise RuntimeError("RAG_API_TOKEN is required for API authentication.")

        # Attempt to load an index if present (non-fatal)
        try:
            if indexer.get_index() is not None:
                logger.info("Index ready: %s", indexer.get_index_stats())
            else:
                logger.info("No index available yet. Use POST /index/build to create one.")
        except Exception as e:
            logger.warning("Index not ready at startup: %s", e)

    # ----------- Health & Info -----------
    @app.get("/up", tags=["meta"], openapi_extra={"security": []})
    def up() -> Response:
        return Response(status_code=200)

    @app.get("/health", response_model=HealthResponse, tags=["meta"], openapi_extra={"security": []})
    def health() -> HealthResponse:
        idx = indexer.get_index()
        idx_status = "Active" if idx is not None else "NotReady"
        return HealthResponse(status="ok", version=get_service_version(), index_status=idx_status)

    @app.get("/version", tags=["meta"])
    def version() -> Dict[str, str]:
        return {"version": get_service_version()}

    @app.get("/config", response_model=ConfigResponse, tags=["meta"])
    def get_config() -> ConfigResponse:
        # Sanitize: do not expose secrets
        settings = config.get_settings_dict()
        if "OPENROUTER_API_KEY" in settings:
            settings["OPENROUTER_API_KEY"] = "***"
        return ConfigResponse(settings=settings)

    # ----------- Query & Chat -----------
    @app.post("/query", response_model=QueryResponse, tags=["query"])
    def query(req: QueryRequest):
        # Ensure index exists
        idx = indexer.get_index()
        if idx is None:
            raise HTTPException(status_code=409, detail="No index available. Build the index first.")

        # Select engine (respect top_k override without mutating global)
        engine = query_engine if req.top_k is None else QueryEngine(indexer=indexer, top_k=req.top_k)

        if req.stream:
            # Stream response as text/plain
            def stream_gen() -> Optional[AsyncGenerator[bytes, None]]:  # type: ignore
                try:
                    for chunk in engine.stream_query(req.question):
                        yield chunk.encode("utf-8")
                except IndexNotFoundError as e:
                    yield f"\n[ERROR] No index available: {e}".encode("utf-8")
                except LLMError as e:
                    yield f"\n[ERROR] LLM service error: {e}".encode("utf-8")
                except QueryError as e:
                    yield f"\n[ERROR] Query failed: {e}".encode("utf-8")
                except Exception as e:
                    logger.exception("Error while streaming query: %s", e)
                    yield f"\n[ERROR] {e}".encode("utf-8")

            return StreamingResponse(stream_gen(), media_type="text/plain")

        # Non-streaming path
        try:
            if req.sources:
                result = engine.query_with_sources(req.question)
                sources = [
                    Source(text=s["text"], score=s.get("score"), metadata=s.get("metadata", {}))
                    for s in result.get("sources", [])
                ]
                return QueryResponse(answer=result.get("answer", ""), sources=sources)
            else:
                answer = engine.query(req.question)
                return QueryResponse(answer=answer)
        except IndexNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except LLMError as e:
            raise HTTPException(status_code=502, detail=f"LLM service error: {e}")
        except QueryError as e:
            raise HTTPException(status_code=500, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.exception("Query failed: %s", e)
            raise HTTPException(status_code=500, detail="Internal error during query")

    @app.post("/chat", tags=["query"])
    def chat(req: ChatRequest):
        # Stateless chat equivalent to query but without sources
        idx = indexer.get_index()
        if idx is None:
            raise HTTPException(status_code=409, detail="No index available. Build the index first.")

        engine = query_engine if req.top_k is None else QueryEngine(indexer=indexer, top_k=req.top_k)

        if req.stream:
            def stream_gen() -> Optional[AsyncGenerator[bytes, None]]:  # type: ignore
                try:
                    for chunk in engine.stream_query(req.question):
                        yield chunk.encode("utf-8")
                except IndexNotFoundError as e:
                    yield f"\n[ERROR] No index available: {e}".encode("utf-8")
                except LLMError as e:
                    yield f"\n[ERROR] LLM service error: {e}".encode("utf-8")
                except QueryError as e:
                    yield f"\n[ERROR] Query failed: {e}".encode("utf-8")
                except Exception as e:
                    logger.exception("Error while streaming chat: %s", e)
                    yield f"\n[ERROR] {e}".encode("utf-8")

            return StreamingResponse(stream_gen(), media_type="text/plain")

        try:
            answer = engine.query(req.question)
            return {"answer": answer}
        except IndexNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except LLMError as e:
            raise HTTPException(status_code=502, detail=f"LLM service error: {e}")
        except QueryError as e:
            raise HTTPException(status_code=500, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.exception("Chat failed: %s", e)
            raise HTTPException(status_code=500, detail="Internal error during chat")

    # ----------- Index management -----------
    @app.post("/index/build", response_model=Dict[str, str], tags=["index"])
    def build_index(req: BuildIndexRequest) -> Dict[str, str]:
        """
        Start indexing in a background process.

        Returns immediately with status information.
        Use GET /index/status to check progress.
        """
        try:
            # Check if already running
            current_status = status_tracker.get_status()
            if current_status.get("status") == IndexStatus.RUNNING:
                return {
                    "status": "already_running",
                    "message": "Indexing is already in progress. Use GET /index/status to check progress."
                }

            # Mark as started
            status_tracker.start_indexing(force_rebuild=req.force)

            # Build command to execute
            # Use 'uv run rag index' to leverage the existing CLI with proper environment
            cmd = ["uv", "run", "rag", "index"]
            if req.force:
                cmd.append("--force")

            # Launch subprocess in background (detached from API server)
            logger.info(f"Starting background indexing process: {' '.join(cmd)}")
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,  # Detach from parent process
                cwd=config.BASE_DIR,  # Run from project root
            )

            logger.info(f"Indexing process started with force_rebuild={req.force}")

            return {
                "status": "started",
                "message": "Indexing started in background process. Use GET /index/status to check progress."
            }

        except Exception as e:
            logger.exception("Failed to start indexing process: %s", e)
            status_tracker.fail_indexing(str(e))
            raise HTTPException(status_code=500, detail=f"Failed to start indexing: {e}")

    @app.get("/index/status", response_model=Dict[str, Any], tags=["index"])
    def get_index_status() -> Dict[str, Any]:
        """
        Get current indexing status.

        Returns status information including progress if available.
        """
        try:
            status = status_tracker.get_status()
            return status
        except Exception as e:
            logger.exception("Failed to get index status: %s", e)
            raise HTTPException(status_code=500, detail=f"Failed to get status: {e}")

    @app.post("/index/reset", response_model=IndexOperationResponse, tags=["index"])
    def reset_index() -> IndexOperationResponse:
        try:
            indexer.delete_index()
            return IndexOperationResponse(status="Index reset. No index loaded.")
        except StorageError as e:
            logger.exception("Index reset failed: %s", e)
            raise HTTPException(status_code=500, detail=str(e))
        except Exception as e:
            logger.exception("Index reset failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Failed to reset index: {e}")

    @app.get("/index/stats", response_model=StatsResponse, tags=["index"])
    def index_stats() -> StatsResponse:
        stats = indexer.get_index_stats()

        # Add latest operation info from database
        latest_op = index_db.get_latest_completed_operation()
        if latest_op:
            stats['latest_operation_id'] = latest_op['id']
            stats['operation_status'] = latest_op['status']
            stats['operation_triggered_by'] = latest_op['triggered_by']

        return StatsResponse(**stats)

    @app.get("/indexes", response_model=IndexesResponse, tags=["index"])
    def list_indexes() -> IndexesResponse:
        """
        List all index operations with complete metadata from database and storage.

        Returns all index operations with their database records and storage metadata
        for the most recent operation.
        """
        try:
            # Get all operations from database (no pagination for now, use large limit)
            operations = index_db.list_operations(status=None, limit=10000, offset=0)

            # Get storage metadata for the most recent operation
            storage_metadata = None
            if operations:
                # Only gather storage metadata once for the current/latest index
                storage_dir = Path(config.STORAGE_DIR)
                storage_metadata = gather_storage_metadata(storage_dir)

            # Convert each operation to IndexDetail
            index_details = []
            for idx, op in enumerate(operations):
                # Parse metadata JSON if present
                metadata = None
                if op.get('metadata'):
                    try:
                        import json
                        metadata = json.loads(op['metadata']) if isinstance(op['metadata'], str) else op['metadata']
                    except Exception as e:
                        logger.warning(f"Failed to parse metadata for operation {op['id']}: {e}")
                        metadata = None

                # Only attach storage metadata to the first (most recent) operation
                index_detail = IndexDetail(
                    operation_id=op['id'],
                    status=op['status'],
                    embedding_model=op['embedding_model'],
                    storage_dir=op['storage_dir'],
                    data_dir=op['data_dir'],
                    chunk_size=op['chunk_size'],
                    chunk_overlap=op['chunk_overlap'],
                    top_k=op['top_k'],
                    force_rebuild=bool(op['force_rebuild']),
                    triggered_by=op['triggered_by'],
                    num_documents=op.get('num_documents'),
                    duration_seconds=op.get('duration_seconds'),
                    error_message=op.get('error_message'),
                    scheduled_at=op['scheduled_at'],
                    started_at=op.get('started_at'),
                    completed_at=op.get('completed_at'),
                    metadata=metadata,
                    storage=storage_metadata if idx == 0 else None,
                )
                index_details.append(index_detail)

            return IndexesResponse(
                total=len(index_details),
                indexes=index_details
            )

        except Exception as e:
            logger.exception("Failed to list indexes: %s", e)
            raise HTTPException(status_code=500, detail=f"Failed to list indexes: {e}")

    # ----------- Job Status -----------
    @app.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["jobs"])
    def get_job_status(job_id: str) -> JobStatusResponse:
        """
        Check the status of a background job.

        Returns job status, timestamps, and result if completed.
        """
        result = get_job_result(job_id)

        if result is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        return JobStatusResponse(**result)

    # ----------- Worker diagnostics -----------
    @app.post("/jobs/ping", tags=["jobs"])
    def ping_worker() -> Dict[str, str]:
        """
        Enqueue a minimal worker task to verify invocation and file writing.

        Returns a job_id to check with GET /jobs/{job_id}.
        """
        if not check_redis_connection():
            raise HTTPException(status_code=503, detail="Redis is not available.")

        try:
            queue = get_indexing_queue()
            job = queue.enqueue(
                worker_ping,
                job_timeout="5m",
                result_ttl=3600,
                failure_ttl=3600,
            )
            return {"status": "Ping enqueued", "job_id": job.id}
        except Exception as e:
            logger.exception("Failed to enqueue ping: %s", e)
            raise HTTPException(status_code=500, detail=f"Failed to enqueue ping: {e}")

    # ----------- Documents -----------
    @app.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
    def list_documents():
        docs = indexer.list_documents()
        return [DocumentInfo(**d) for d in docs]

    @app.post("/documents/upload", response_model=UploadResponse, tags=["documents"])
    async def upload_document(
        file: UploadFile = File(...),
        auto_index: bool = Form(False),
    ) -> UploadResponse:
        # Save to configured data dir
        data_dir: Path = config.DATA_DIR
        data_dir.mkdir(parents=True, exist_ok=True)
        dest_path = data_dir / file.filename

        try:
            content = await file.read()
            with open(dest_path, "wb") as f:
                f.write(content)
            size = dest_path.stat().st_size

            indexed = False
            note = None
            if auto_index:
                try:
                    _, operation_id = indexer.index_directory(
                        directory=data_dir,
                        force_rebuild=False,
                        triggered_by="api"
                    )
                    indexed = True
                    note = f"Indexed with operation ID #{operation_id}"
                except (DocumentLoadError, IndexCreationError, StorageError, EmbeddingError) as e:
                    # Non-fatal: file saved, index unchanged
                    note = f"Saved, but not indexed automatically: {e}"
                    logger.warning("Auto-index failed: %s", e)
                except Exception as e:
                    # Non-fatal: file saved, index unchanged
                    note = f"Saved, but not indexed automatically: {e}"
                    logger.warning("Auto-index failed: %s", e)

            return UploadResponse(
                status="uploaded",
                file_name=file.filename,
                file_size=size,
                indexed=indexed,
                note=note,
            )
        except OSError as e:
            logger.exception("File upload failed due to filesystem error: %s", e)
            raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
        except Exception as e:
            logger.exception("Upload failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Failed to upload file: {e}")

    return app


app = create_app()


def run(host: str = "0.0.0.0", port: Optional[int] = None, reload: bool = True) -> None:
    """Entry point for `rag-api` console script.

    Port selection precedence:
    1) Explicit `port` argument (if provided)
    2) `PORT` environment variable (if valid integer in 1..65535)
    3) Default 8000
    """
    import uvicorn

    # Determine port from argument or configuration
    selected_port: int
    if port is not None:
        selected_port = int(port)
    else:
        selected_port = config.get_port(default=8000)

    logger.info("Starting RAG API on %s:%s (reload=%s)", host, selected_port, reload)
    uvicorn.run("src.api.server:app", host=host, port=selected_port, reload=reload, factory=False)
