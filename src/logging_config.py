"""
Centralized logging configuration for the RAG system.

This module provides a unified logging setup for all components (CLI, API, Worker)
with support for:
- Component-specific log files (cli.log, api.log, worker.log)
- Consolidated application logs (application.log)
- Automatic log rotation
- Process-safe logging for workers
- Environment-aware configuration
- Testing support

Usage:
    from src.logging_config import setup_logging

    # At the start of your entry point
    setup_logging("cli")  # or "api", "worker", "script"
"""

import logging
import logging.config
import os
import sys
from pathlib import Path


def setup_logging(component: str) -> None:
    """
    Set up logging configuration for the application.

    Args:
        component: The name of the component (e.g., 'api', 'worker', 'cli', 'script').
                   This determines the log filename and handler type.

    Environment Variables:
        LOG_LEVEL: Logging level (DEBUG, INFO, WARNING, ERROR). Default: INFO
        LOG_TO_FILE: Enable file logging (true/false). Default: true
                     Set to false for Docker/containerized environments
        LOG_MAX_BYTES: Maximum log file size in bytes. Default: 10485760 (10MB)
        LOG_BACKUP_COUNT: Number of backup log files to keep. Default: 5
    """
    # Get configuration from environment
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_to_file = os.getenv("LOG_TO_FILE", "true").lower() == "true"
    log_max_bytes = int(os.getenv("LOG_MAX_BYTES", "10485760"))  # 10MB default
    log_backup_count = int(os.getenv("LOG_BACKUP_COUNT", "5"))

    # Determine log directory (relative to project root)
    base_dir = Path(__file__).parent.parent
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Use process-safe handler for worker component to prevent log corruption
    # when multiple worker processes write to the same file
    if component == "worker":
        try:
            import concurrent_log_handler  # noqa: F401
            file_handler_class = "concurrent_log_handler.ConcurrentRotatingFileHandler"
        except ImportError:
            # Fallback to standard handler if concurrent-log-handler not installed
            logging.warning(
                "concurrent-log-handler not installed. "
                "Worker logs may be corrupted with multiple processes. "
                "Install with: pip install concurrent-log-handler"
            )
            file_handler_class = "logging.handlers.RotatingFileHandler"
    else:
        file_handler_class = "logging.handlers.RotatingFileHandler"

    # Base logging configuration using dictConfig
    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
            "detailed": {
                "format": "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "standard",
                "level": log_level,
                "stream": "ext://sys.stdout",
            },
        },
        "loggers": {
            # Dedicated logger for RAG system-wide logs
            "rag_system": {
                "handlers": [],
                "level": "INFO",
                "propagate": False,  # Don't propagate to root logger
            },
        },
        "root": {
            "level": log_level,
            "handlers": ["console"],
        },
    }

    # Add file handlers only if LOG_TO_FILE is enabled
    if log_to_file:
        # Component-specific log file (cli.log, api.log, worker.log, etc.)
        component_file_path = str(log_dir / f"{component}.log")
        config["handlers"][f"{component}_file"] = {
            "class": file_handler_class,
            "formatter": "standard",
            "filename": component_file_path,
            "maxBytes": log_max_bytes,
            "backupCount": log_backup_count,
            "encoding": "utf8",
        }
        config["root"]["handlers"].append(f"{component}_file")

        # Consolidated application.log for all application logs
        rag_system_file_path = str(log_dir / "application.log")
        config["handlers"]["rag_system_file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "detailed",
            "filename": rag_system_file_path,
            "maxBytes": log_max_bytes,
            "backupCount": log_backup_count,
            "encoding": "utf8",
        }
        config["loggers"]["rag_system"]["handlers"].append("rag_system_file")

    # Disable file logging during tests (auto-detect pytest)
    if "pytest" in sys.modules or os.getenv("TESTING", "").lower() == "true":
        # Keep only console handler for tests
        config["root"]["handlers"] = ["console"]
        config["loggers"]["rag_system"]["handlers"] = []
        # Also reduce verbosity in tests unless explicitly set
        if "LOG_LEVEL" not in os.environ:
            config["root"]["level"] = "WARNING"

    # Apply the configuration
    logging.config.dictConfig(config)

    # Log the initialization (use root logger for this meta-message)
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized for component: {component} (level: {log_level})")


def get_rag_logger() -> logging.Logger:
    """
    Get the dedicated RAG system logger.

    This logger writes to application.log and should be used for
    application-wide logging that needs to be tracked separately.

    Returns:
        Logger instance for RAG system logging.
    """
    return logging.getLogger("rag_system")


def disable_logging() -> None:
    """
    Disable all logging (useful for tests).

    This sets all loggers to CRITICAL level and removes all handlers.
    """
    logging.disable(logging.CRITICAL)
