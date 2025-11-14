"""
Index status tracking for background indexing operations.

This module provides utilities for tracking the status of indexing operations
that run in background processes (via subprocess). Status is persisted to a
JSON file for cross-process communication.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any
from enum import Enum

from src.config import config

logger = logging.getLogger(__name__)


class IndexStatus(str, Enum):
    """Possible states for an indexing operation."""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class IndexStatusTracker:
    """
    Manages status tracking for background indexing operations.

    Uses a JSON file in the storage directory for cross-process communication.
    Thread-safe and process-safe through atomic file operations.
    """

    def __init__(self, status_file: Optional[Path] = None):
        """
        Initialize the status tracker.

        Args:
            status_file: Path to status file. Defaults to storage_dir/index_status.json
        """
        self.status_file = status_file or (config.STORAGE_DIR / "index_status.json")
        # Ensure storage directory exists
        self.status_file.parent.mkdir(parents=True, exist_ok=True)

    def get_status(self) -> Dict[str, Any]:
        """
        Read current indexing status.

        Returns:
            Dictionary with status information, or default idle status if file doesn't exist.
        """
        if not self.status_file.exists():
            return {
                "status": IndexStatus.IDLE,
                "message": "No indexing operation has been started",
            }

        try:
            with open(self.status_file, 'r') as f:
                data = json.load(f)

            # Validate status field
            if "status" not in data:
                logger.warning("Status file missing 'status' field, returning idle")
                return {"status": IndexStatus.IDLE}

            return data

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse status file: {e}")
            return {
                "status": IndexStatus.FAILED,
                "error": "Status file corrupted",
            }
        except Exception as e:
            logger.error(f"Failed to read status file: {e}")
            return {
                "status": IndexStatus.FAILED,
                "error": str(e),
            }

    def set_status(
        self,
        status: IndexStatus,
        message: Optional[str] = None,
        error: Optional[str] = None,
        progress: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Update indexing status.

        Args:
            status: Current status
            message: Optional human-readable message
            error: Optional error message (for FAILED status)
            progress: Optional progress information (files processed, etc.)
        """
        data = {
            "status": status.value,
            "updated_at": datetime.now().isoformat(),
        }

        if message:
            data["message"] = message

        if error:
            data["error"] = error

        if progress:
            data["progress"] = progress

        try:
            # Atomic write: write to temp file, then rename
            temp_file = self.status_file.with_suffix('.tmp')
            with open(temp_file, 'w') as f:
                json.dump(data, f, indent=2)

            # Atomic rename (replaces existing file)
            temp_file.replace(self.status_file)

            logger.debug(f"Updated index status: {status.value}")

        except Exception as e:
            logger.error(f"Failed to write status file: {e}")
            raise

    def start_indexing(self, force_rebuild: bool = False) -> None:
        """
        Mark indexing as started.

        Args:
            force_rebuild: Whether this is a forced rebuild
        """
        message = "Indexing started"
        if force_rebuild:
            message += " (force rebuild)"

        self.set_status(
            status=IndexStatus.RUNNING,
            message=message,
            progress={"started_at": datetime.now().isoformat()}
        )

    def update_progress(
        self,
        files_processed: Optional[int] = None,
        total_files: Optional[int] = None,
        current_file: Optional[str] = None,
    ) -> None:
        """
        Update indexing progress.

        Args:
            files_processed: Number of files processed so far
            total_files: Total number of files to process
            current_file: Name of file currently being processed
        """
        current_status = self.get_status()

        # Only update if currently running
        if current_status.get("status") != IndexStatus.RUNNING:
            logger.warning("Attempted to update progress when not running")
            return

        progress = current_status.get("progress", {})

        if files_processed is not None:
            progress["files_processed"] = files_processed

        if total_files is not None:
            progress["total_files"] = total_files

        if current_file is not None:
            progress["current_file"] = current_file

        message = "Indexing in progress"
        if files_processed is not None and total_files is not None:
            message += f" ({files_processed}/{total_files} files)"

        self.set_status(
            status=IndexStatus.RUNNING,
            message=message,
            progress=progress
        )

    def complete_indexing(
        self,
        num_documents: Optional[int] = None,
        duration_seconds: Optional[float] = None,
    ) -> None:
        """
        Mark indexing as completed successfully.

        Args:
            num_documents: Number of documents indexed
            duration_seconds: Time taken for indexing
        """
        progress = {}

        if num_documents is not None:
            progress["num_documents"] = num_documents

        if duration_seconds is not None:
            progress["duration_seconds"] = duration_seconds

        progress["completed_at"] = datetime.now().isoformat()

        message = "Indexing completed successfully"
        if num_documents is not None:
            message += f" ({num_documents} documents)"

        self.set_status(
            status=IndexStatus.COMPLETED,
            message=message,
            progress=progress
        )

    def fail_indexing(self, error: str) -> None:
        """
        Mark indexing as failed.

        Args:
            error: Error message describing the failure
        """
        self.set_status(
            status=IndexStatus.FAILED,
            message="Indexing failed",
            error=error,
            progress={"failed_at": datetime.now().isoformat()}
        )

    def reset_status(self) -> None:
        """Reset status to idle state."""
        self.set_status(
            status=IndexStatus.IDLE,
            message="Ready for indexing"
        )


# Create a singleton instance
status_tracker = IndexStatusTracker()
