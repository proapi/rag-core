"""
RQ queue configuration for background job processing.

This module sets up Redis Queue (RQ) for background job processing with:
- Default pickle serialization (required for enqueuing function references)
- Dedicated queue for CPU-intensive indexing jobs
- Centralized Redis connection management
"""

import logging
from typing import Optional

from redis import Redis
from rq import Queue

from src.config import config

logger = logging.getLogger(__name__)


# Global Redis connection
_redis_conn: Optional[Redis] = None


def get_redis_connection() -> Redis:
    """
    Get or create Redis connection singleton.

    Returns:
        Redis connection instance.
    """
    global _redis_conn
    if _redis_conn is None:
        redis_url = config.get_redis_url()
        logger.info(f"Connecting to Redis: {redis_url.split('@')[-1]}")  # Hide password in logs
        _redis_conn = Redis.from_url(redis_url)
    return _redis_conn


def get_indexing_queue() -> Queue:
    """
    Get the dedicated queue for indexing jobs.

    Returns:
        Queue instance for indexing operations.
    """
    conn = get_redis_connection()
    # Uses default pickle serializer for compatibility with function references
    return Queue("indexing", connection=conn)


def get_queue_stats() -> dict:
    """
    Get statistics about the indexing queue.

    Returns:
        Dictionary with queue statistics.
    """
    try:
        queue = get_indexing_queue()
        return {
            "queue_name": queue.name,
            "pending_jobs": len(queue),
            "started_jobs": queue.started_job_registry.count,
            "finished_jobs": queue.finished_job_registry.count,
            "failed_jobs": queue.failed_job_registry.count,
        }
    except Exception as e:
        logger.error(f"Failed to get queue stats: {e}")
        return {"error": str(e)}


def check_redis_connection() -> bool:
    """
    Check if Redis is accessible.

    Returns:
        True if Redis is accessible, False otherwise.
    """
    try:
        conn = get_redis_connection()
        conn.ping()
        return True
    except Exception as e:
        logger.error(f"Redis connection failed: {e}")
        return False
