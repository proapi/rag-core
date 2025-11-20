"""
Database module for tracking index operations.

This module provides a SQLite-based system for tracking all indexing operations
with auto-incremented identifiers, status tracking, and parameter history.
"""

import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
from enum import Enum

from src.config import config

logger = logging.getLogger(__name__)


class IndexOperationStatus(str, Enum):
    """Status values for index operations."""
    SCHEDULED = "scheduled"      # Index operation has been scheduled
    IN_PROGRESS = "in_progress"  # Index operation is currently running
    COMPLETED = "completed"      # Index operation completed successfully
    ERROR = "error"              # Index operation failed with an error


class IndexDatabase:
    """
    Manages SQLite database for tracking index operations.

    Provides methods to create, update, and query index operation records
    with auto-incremented identifiers and comprehensive status tracking.
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize the database connection.

        Args:
            db_path: Path to SQLite database file. Defaults to storage_dir/db.sqlite3
        """
        self.db_path = db_path or (config.STORAGE_DIR / "db.sqlite3")
        # Ensure storage directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize database schema
        self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory for dict-like access."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Initialize database schema if it doesn't exist."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS index_operations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        status TEXT NOT NULL,

                        -- Configuration parameters
                        embedding_model TEXT NOT NULL,
                        storage_dir TEXT NOT NULL,
                        data_dir TEXT NOT NULL,
                        chunk_size INTEGER NOT NULL,
                        chunk_overlap INTEGER NOT NULL,
                        top_k INTEGER NOT NULL,

                        -- Operation details
                        force_rebuild BOOLEAN NOT NULL DEFAULT 0,
                        triggered_by TEXT NOT NULL,  -- 'cli' or 'api'

                        -- Results (nullable until completed)
                        num_documents INTEGER,
                        duration_seconds REAL,
                        error_message TEXT,

                        -- Timestamps
                        scheduled_at TEXT NOT NULL,
                        started_at TEXT,
                        completed_at TEXT,

                        -- Additional metadata (JSON string for extensibility)
                        metadata TEXT
                    )
                """)

                # Create index on status for efficient queries
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_status
                    ON index_operations(status)
                """)

                # Create index on scheduled_at for chronological queries
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_scheduled_at
                    ON index_operations(scheduled_at DESC)
                """)

                conn.commit()
                logger.info(f"Database schema initialized at {self.db_path}")

        except sqlite3.Error as e:
            logger.error(f"Failed to initialize database schema: {e}")
            raise

    def create_index_operation(
        self,
        triggered_by: str,
        force_rebuild: bool = False,
        embedding_model: Optional[str] = None,
        storage_dir: Optional[Path] = None,
        data_dir: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        top_k: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Create a new index operation record with SCHEDULED status.

        Args:
            triggered_by: Source of the operation ('cli' or 'api')
            force_rebuild: Whether this is a forced rebuild
            embedding_model: Embedding model name (defaults to config)
            storage_dir: Storage directory (defaults to config)
            data_dir: Data directory (defaults to config)
            chunk_size: Chunk size (defaults to config)
            chunk_overlap: Chunk overlap (defaults to config)
            top_k: Top K results (defaults to config)
            metadata: Additional metadata as dict

        Returns:
            Auto-incremented identifier for the new operation
        """
        try:
            # Use config defaults if not provided
            embedding_model = embedding_model or config.EMBEDDING_MODEL
            storage_dir = storage_dir or config.STORAGE_DIR
            data_dir = data_dir or config.DATA_DIR
            chunk_size = chunk_size or config.CHUNK_SIZE
            chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
            top_k = top_k or config.TOP_K

            scheduled_at = datetime.utcnow().isoformat()

            # Convert metadata to JSON string if provided
            import json
            metadata_json = json.dumps(metadata) if metadata else None

            with self._get_connection() as conn:
                cursor = conn.execute("""
                    INSERT INTO index_operations (
                        status, embedding_model, storage_dir, data_dir,
                        chunk_size, chunk_overlap, top_k,
                        force_rebuild, triggered_by, scheduled_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    IndexOperationStatus.SCHEDULED.value,
                    embedding_model,
                    str(storage_dir),
                    str(data_dir),
                    chunk_size,
                    chunk_overlap,
                    top_k,
                    force_rebuild,
                    triggered_by,
                    scheduled_at,
                    metadata_json,
                ))
                conn.commit()
                operation_id = cursor.lastrowid

            logger.info(
                f"Created index operation #{operation_id} "
                f"(triggered_by={triggered_by}, force_rebuild={force_rebuild})"
            )
            return operation_id

        except sqlite3.Error as e:
            logger.error(f"Failed to create index operation: {e}")
            raise

    def update_status(
        self,
        operation_id: int,
        status: IndexOperationStatus,
        num_documents: Optional[int] = None,
        duration_seconds: Optional[float] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """
        Update the status of an index operation.

        Args:
            operation_id: Operation identifier
            status: New status
            num_documents: Number of documents (for COMPLETED status)
            duration_seconds: Duration in seconds (for COMPLETED status)
            error_message: Error message (for ERROR status)
        """
        try:
            with self._get_connection() as conn:
                # Build update query dynamically based on status
                updates = ["status = ?"]
                params = [status.value]

                if status == IndexOperationStatus.IN_PROGRESS:
                    updates.append("started_at = ?")
                    params.append(datetime.utcnow().isoformat())

                elif status == IndexOperationStatus.COMPLETED:
                    updates.append("completed_at = ?")
                    params.append(datetime.utcnow().isoformat())

                    if num_documents is not None:
                        updates.append("num_documents = ?")
                        params.append(num_documents)

                    if duration_seconds is not None:
                        updates.append("duration_seconds = ?")
                        params.append(duration_seconds)

                elif status == IndexOperationStatus.ERROR:
                    updates.append("completed_at = ?")
                    params.append(datetime.utcnow().isoformat())

                    if error_message is not None:
                        updates.append("error_message = ?")
                        params.append(error_message)

                # Add operation_id to params
                params.append(operation_id)

                query = f"""
                    UPDATE index_operations
                    SET {', '.join(updates)}
                    WHERE id = ?
                """

                conn.execute(query, params)
                conn.commit()

            logger.info(f"Updated index operation #{operation_id} to status: {status.value}")

        except sqlite3.Error as e:
            logger.error(f"Failed to update index operation #{operation_id}: {e}")
            raise

    def get_operation(self, operation_id: int) -> Optional[Dict[str, Any]]:
        """
        Get details of a specific index operation.

        Args:
            operation_id: Operation identifier

        Returns:
            Dictionary with operation details or None if not found
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT * FROM index_operations WHERE id = ?",
                    (operation_id,)
                )
                row = cursor.fetchone()

                if row:
                    # Convert Row to dict and parse metadata
                    result = dict(row)
                    if result.get('metadata'):
                        import json
                        result['metadata'] = json.loads(result['metadata'])
                    return result

                return None

        except sqlite3.Error as e:
            logger.error(f"Failed to get index operation #{operation_id}: {e}")
            raise

    def get_latest_operation(self) -> Optional[Dict[str, Any]]:
        """
        Get the most recently scheduled index operation.

        Returns:
            Dictionary with operation details or None if no operations exist
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    SELECT * FROM index_operations
                    ORDER BY scheduled_at DESC
                    LIMIT 1
                """)
                row = cursor.fetchone()

                if row:
                    result = dict(row)
                    if result.get('metadata'):
                        import json
                        result['metadata'] = json.loads(result['metadata'])
                    return result

                return None

        except sqlite3.Error as e:
            logger.error(f"Failed to get latest index operation: {e}")
            raise

    def get_latest_completed_operation(self) -> Optional[Dict[str, Any]]:
        """
        Get the most recently completed index operation.

        Returns:
            Dictionary with operation details or None if no completed operations exist
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    SELECT * FROM index_operations
                    WHERE status = ?
                    ORDER BY completed_at DESC
                    LIMIT 1
                """, (IndexOperationStatus.COMPLETED.value,))
                row = cursor.fetchone()

                if row:
                    result = dict(row)
                    if result.get('metadata'):
                        import json
                        result['metadata'] = json.loads(result['metadata'])
                    return result

                return None

        except sqlite3.Error as e:
            logger.error(f"Failed to get latest completed operation: {e}")
            raise

    def list_operations(
        self,
        status: Optional[IndexOperationStatus] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        List index operations with optional filtering.

        Args:
            status: Filter by status (None for all)
            limit: Maximum number of results
            offset: Number of results to skip

        Returns:
            List of operation dictionaries
        """
        try:
            with self._get_connection() as conn:
                if status:
                    cursor = conn.execute("""
                        SELECT * FROM index_operations
                        WHERE status = ?
                        ORDER BY scheduled_at DESC
                        LIMIT ? OFFSET ?
                    """, (status.value, limit, offset))
                else:
                    cursor = conn.execute("""
                        SELECT * FROM index_operations
                        ORDER BY scheduled_at DESC
                        LIMIT ? OFFSET ?
                    """, (limit, offset))

                rows = cursor.fetchall()
                results = []

                for row in rows:
                    result = dict(row)
                    if result.get('metadata'):
                        import json
                        result['metadata'] = json.loads(result['metadata'])
                    results.append(result)

                return results

        except sqlite3.Error as e:
            logger.error(f"Failed to list index operations: {e}")
            raise

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get overall statistics about index operations.

        Returns:
            Dictionary with statistics
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    SELECT
                        COUNT(*) as total_operations,
                        SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) as scheduled_count,
                        SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) as in_progress_count,
                        SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) as completed_count,
                        SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) as error_count,
                        AVG(CASE WHEN status = ? THEN duration_seconds END) as avg_duration,
                        MAX(scheduled_at) as last_scheduled_at
                    FROM index_operations
                """, (
                    IndexOperationStatus.SCHEDULED.value,
                    IndexOperationStatus.IN_PROGRESS.value,
                    IndexOperationStatus.COMPLETED.value,
                    IndexOperationStatus.ERROR.value,
                    IndexOperationStatus.COMPLETED.value,
                ))

                row = cursor.fetchone()
                return dict(row) if row else {}

        except sqlite3.Error as e:
            logger.error(f"Failed to get index statistics: {e}")
            raise


# Create a singleton instance
index_db = IndexDatabase()
