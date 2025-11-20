"""
Background tasks for the RAG system.

This module contains all RQ background tasks, primarily for CPU-intensive
document indexing operations.
"""

import logging
import datetime
from pathlib import Path
from typing import Optional

from src.config import config

logger = logging.getLogger(__name__)

def run_document_indexing(
    force_rebuild: bool = False
) -> dict:
    """
    Background task to index documents.

    This is a CPU-intensive operation that:
    1. Loads documents from the storage directory
    2. Generates embeddings using local FastEmbed model
    3. Stores vectors in ChromaDB
    4. Persists the index to disk

    Args:
        force_rebuild: If True, rebuild index even if it exists.

    Returns:
        Dictionary with indexing results including:
        - status: Success or error message
        - num_documents: Number of documents indexed
        - timestamp: When indexing completed
        - error: Error message if failed

    Raises:
        Exception: If indexing fails (RQ will automatically handle retries)
    """
    start_time = datetime.datetime.now(datetime.UTC)
    logger.info(f"Starting document indexing task (force_rebuild={force_rebuild})")

    # Lazy import heavy modules to keep worker startup fast
    try:
        from src.indexer import RAGIndexer
        from src.document_loader import DocumentLoader
        logger.info("Successfully imported indexer and document loader modules")
    except Exception as e:
        logger.exception("Failed to import required modules")
        raise

    try:
        # Get data directory
        dir_path = Path(config.DATA_DIR) if config.DATA_DIR else None
        logger.info(f"Using data directory: {dir_path}")

        # Initialize document loader
        loader = DocumentLoader(data_dir=dir_path)
        logger.info("DocumentLoader initialized")

        # Load documents
        logger.info(f"Loading documents from {dir_path}...")
        documents = loader.load_documents()
        logger.info(f"Loaded {len(documents)} documents")

        if not documents:
            error_msg = f"No documents found in directory: {dir_path or 'default data dir'}"
            logger.warning(error_msg)
            return {
                "status": "warning",
                "message": error_msg,
                "num_documents": 0,
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
            }

        # Create indexer
        logger.info("Creating RAGIndexer...")
        indexer = RAGIndexer()
        logger.info(f"RAGIndexer created with storage_dir: {indexer.storage_dir}")

        # Build index (with database tracking)
        logger.info("Building index with embeddings (this may take a while)...")
        index, operation_id = indexer.index_directory(
            directory=dir_path,
            force_rebuild=force_rebuild,
            triggered_by="worker"
        )
        logger.info(f"Index created successfully with operation_id: {operation_id}")

        end_time = datetime.datetime.now(datetime.UTC)
        duration = (end_time - start_time).total_seconds()

        # Get stats to count documents
        stats = indexer.get_index_stats()
        num_documents = stats.get('num_documents', 0)

        result = {
            "status": "success",
            "message": f"Successfully indexed {num_documents} documents",
            "operation_id": operation_id,
            "num_documents": num_documents,
            "timestamp": end_time.isoformat(),
            "duration_seconds": duration,
            "storage_dir": str(indexer.storage_dir),
        }

        logger.info(f"Task completed in {duration:.2f}s: {len(documents)} documents indexed")
        return result

    except Exception as e:
        logger.exception(f"Indexing failed: {e}")
        # Re-raise exception to let RQ handle failure and retries properly
        raise


def get_job_result(job_id: str) -> Optional[dict]:
    """
    Get the result of a completed job.

    Args:
        job_id: RQ job ID

    Returns:
        Job result dictionary or None if not found/not finished
    """
    from rq.job import Job
    from src.queue import get_redis_connection

    try:
        job = Job.fetch(job_id, connection=get_redis_connection())

        result = {
            "job_id": job.id,
            "status": job.get_status(),
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "ended_at": job.ended_at.isoformat() if job.ended_at else None,
        }

        # Add a result if a job is finished
        if job.is_finished:
            result["result"] = job.result
        elif job.is_failed:
            result["error"] = str(job.exc_info) if job.exc_info else "Unknown error"

        return result

    except Exception as e:
        logger.error(f"Failed to fetch job {job_id}: {e}")
        return None


def worker_ping() -> dict:
    """
    Minimal diagnostic task to verify that the worker can invoke functions and
    write to the project BASE_DIR. It avoids importing any heavy ML libraries.

    Returns a small payload with timestamps and paths.
    """
    try:
        base_dir = Path(config.BASE_DIR / "tmp")
        base_dir.mkdir(parents=True, exist_ok=True)

        marker = base_dir / "ping.txt"
        now = datetime.datetime.now(datetime.UTC).isoformat()
        with open(marker, "a") as f:
            f.write(f"{now} | worker_ping executed.\n")
            f.flush()

        logger.info(f"worker_ping wrote marker at {marker}")
        return {
            "status": "ok",
            "message": "worker_ping executed",
            "marker_path": str(marker),
            "timestamp": now,
        }
    except Exception as e:
        logger.exception("worker_ping failed: %s", e)
        return {
            "status": "error",
            "message": "worker_ping failed",
            "error": str(e),
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        }
