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

import os

# ==================================================================================
# CRITICAL: Set threading environment variables BEFORE any other imports!
# ==================================================================================
# This prevents a deadlock when PyTorch/HuggingFace models are imported in forked
# worker processes. RQ uses fork() to create worker processes, and libraries like
# PyTorch initialize OpenMP/MKL thread pools. If these thread pools are initialized
# before the fork, the child process inherits a corrupted state (threads don't
# survive fork), causing the worker to hang indefinitely.
#
# Setting these variables to "1" forces single-threaded execution within these
# libraries, which is fork-safe. Parallelism is achieved by running multiple
# worker processes, NOT through multi-threading within a single job.
#
# DO NOT REMOVE OR MOVE THESE LINES - they must execute before torch/numpy imports!
# ==================================================================================

os.environ["OMP_NUM_THREADS"] = "1"           # OpenMP threads
os.environ["MKL_NUM_THREADS"] = "1"           # Intel MKL threads
os.environ["OPENBLAS_NUM_THREADS"] = "1"      # OpenBLAS threads
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate framework
os.environ["NUMEXPR_NUM_THREADS"] = "1"       # NumExpr threads

# ==================================================================================
# CRITICAL: Disable GPU/CUDA detection to prevent fork-related deadlock
# ==================================================================================
# PyTorch and HuggingFace Transformers attempt to detect and initialize GPU/CUDA
# devices when imported. GPU driver state (CUDA context, device handles, etc.)
# does NOT survive fork() cleanly - the forked child process inherits corrupted
# GPU state, causing PyTorch to hang indefinitely when it tries to communicate
# with the GPU driver.
#
# This is a well-known PyTorch limitation when using multiprocessing with fork:
# https://pytorch.org/docs/stable/notes/multiprocessing.html
#
# Setting CUDA_VISIBLE_DEVICES="" makes PyTorch skip ALL GPU detection entirely,
# forcing CPU-only execution. Since we're running background jobs via RQ (which
# uses fork()), and our embedding models are lightweight enough for CPU, this is
# the safest approach.
#
# DO NOT REMOVE - without this, worker will hang when loading HuggingFace models!
# ==================================================================================

os.environ["CUDA_VISIBLE_DEVICES"] = ""              # No CUDA devices visible
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"      # Disable macOS Metal Performance Shaders

# Now safe to import other modules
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
