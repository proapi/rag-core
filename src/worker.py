"""
RQ Worker entry point with proper logging configuration.

This module provides the entry point for running RQ workers with
proper logging setup for background task processing.

Usage:
    # Start a worker
    rq worker --url redis://localhost:6379/0 --worker-class src.worker.LoggingWorker

    # Or use the console script if configured
    rag-worker
"""

import logging
import sys

from rq import Worker
from rq.worker import StopRequested

from src.logging_config import setup_logging
from src.queue import get_redis_connection, get_indexing_queue


class LoggingWorker(Worker):
    """
    Custom RQ Worker with proper logging configuration.

    This worker ensures that logging is set up before processing any jobs,
    which is critical for background task monitoring and debugging.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the worker with logging setup."""
        # Setup logging for worker component BEFORE anything else
        setup_logging("worker")
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing LoggingWorker")

        super().__init__(*args, **kwargs)

    def work(self, *args, **kwargs):
        """Override work method to add additional logging."""
        self.logger.info("Worker starting job processing")
        try:
            return super().work(*args, **kwargs)
        except StopRequested:
            self.logger.info("Worker stop requested")
            raise
        except Exception as e:
            self.logger.exception(f"Worker encountered error: {e}")
            raise


def run_worker():
    """
    Console script entry point for running the worker.

    This can be configured as a console script in pyproject.toml:
    [project.scripts]
    rag-worker = "src.worker:run_worker"
    """
    # Setup logging first
    setup_logging("worker")
    logger = logging.getLogger(__name__)

    try:
        logger.info("Starting RAG system worker")

        # Get Redis connection and queue
        connection = get_redis_connection()
        queue = get_indexing_queue()

        # Create and run worker
        worker = LoggingWorker(
            [queue],
            connection=connection,
            name="rag-worker",
        )

        logger.info(f"Worker initialized for queue: {queue.name}")
        logger.info("Worker ready to process jobs. Press Ctrl+C to stop.")

        # Start the worker
        worker.work(with_scheduler=False)

    except KeyboardInterrupt:
        logger.info("Worker shutdown requested by user")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"Worker failed to start: {e}")
        sys.exit(1)


if __name__ == "__main__":
    run_worker()
