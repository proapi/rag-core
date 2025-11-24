"""
Indexer module for creating and managing vector indexes.

This module avoids importing heavy ML libraries at import time to keep RQ workers
responsive. All llama_index / embeddings imports are performed lazily inside
methods right before use.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Any, Tuple

from src.config import config
from src.database import index_db, IndexOperationStatus
from src.exceptions import (
    IndexNotFoundError,
    IndexCreationError,
    StorageError,
    EmbeddingError,
)

logger = logging.getLogger(__name__)


class RAGIndexer:
    """Manages document indexing and vector store operations."""

    def __init__(
        self,
        storage_dir: Optional[Path] = None,
        embedding_model: Optional[str] = None
    ):
        """
        Initialize the RAG indexer.

        Args:
            storage_dir: Directory for storing the index. Defaults to config.STORAGE_DIR.
            embedding_model: FastEmbed model for embeddings. Defaults to config.EMBEDDING_MODEL.
        """
        self.storage_dir = storage_dir or config.STORAGE_DIR
        self.embedding_model_name = embedding_model or config.EMBEDDING_MODEL

        # Ensure storage directory exists
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components (embeddings loaded lazily when needed)
        self._embeddings_loaded = False
        self._index = None
        self._index_loaded_at = None  # Track when index was loaded into memory

        # Timestamp file for tracking last indexing
        self._timestamp_file = self.storage_dir / "last_indexed.json"

    def _setup_embeddings(self):
        """Initialize the embedding model (lazy import to avoid worker hangs).

        Raises:
            EmbeddingError: If embedding model initialization fails.
        """
        # Skip if already loaded
        if self._embeddings_loaded:
            logger.debug("Embedding model already loaded, skipping initialization")
            return

        logger.info(f"Starting embedding model initialization: {self.embedding_model_name}")
        logger.info("This may take a few moments on first run (downloading model)...")

        try:
            # Lazy import heavy deps
            logger.info("Importing LLAMAIndex settings...")
            from llama_index.core import Settings
            logger.info("Importing FastEmbed dependencies...")
            from llama_index.embeddings.fastembed import FastEmbedEmbedding

            logger.info(f"Creating embedding model instance...")

            # FastEmbed uses ONNX Runtime - much lighter than PyTorch
            # Automatically uses CPU efficiently
            embed_model = FastEmbedEmbedding(
                model_name=self.embedding_model_name,
            )

            logger.info("Setting global embedding model in LlamaIndex Settings...")
            Settings.embed_model = embed_model
            self._embeddings_loaded = True

            logger.info(f"✓ Embedding model '{self.embedding_model_name}' loaded successfully")

        except ImportError as e:
            error_msg = f"Failed to import embedding dependencies: {e}"
            logger.error(error_msg)
            logger.error("Make sure llama-index-embeddings-fastembed is installed")
            raise EmbeddingError(f"Missing required dependencies: {e}")
        except OSError as e:
            # This often happens when model download fails or cache issues
            error_msg = f"Failed to download/load model files: {e}"
            logger.error(error_msg)
            logger.error("Possible causes: network issues, disk space, corrupted cache")
            raise EmbeddingError(f"Model file error for '{self.embedding_model_name}': {e}")
        except RuntimeError as e:
            error_msg = f"Runtime error during model initialization: {e}"
            logger.error(error_msg)
            logger.error("This may indicate insufficient memory or incompatible model")
            raise EmbeddingError(f"Runtime error loading '{self.embedding_model_name}': {e}")
        except Exception as e:
            error_msg = f"Unexpected error loading embedding model: {e}"
            logger.exception(error_msg)  # Include full traceback
            raise EmbeddingError(f"Failed to initialize embedding model '{self.embedding_model_name}': {e}")

    def create_index(
        self,
        documents: List[Any],
        show_progress: bool = True
    ):
        """
        Create a new vector index from documents.

        Args:
            documents: List of documents to index.
            show_progress: Whether to show progress during indexing.

        Returns:
            VectorStoreIndex instance.

        Raises:
            IndexCreationError: If index creation fails.
            EmbeddingError: If embedding model initialization fails.
        """
        logger.info(f"Creating index from {len(documents)} documents...")

        # Setup embeddings before creating index (lazy loading)
        self._setup_embeddings()

        try:
            # Lazy import heavy deps
            from llama_index.core import VectorStoreIndex

            # Create the index
            self._index = VectorStoreIndex.from_documents(
                documents,
                show_progress=show_progress
            )

            logger.info("Index created successfully")
            return self._index

        except ImportError as e:
            logger.error(f"Failed to import index dependencies: {e}")
            raise IndexCreationError(f"Missing required dependencies: {e}")
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise IndexCreationError(f"Index creation failed: {e}")

    def update_last_indexed_timestamp(self) -> None:
        """Update the timestamp of the last successful indexing operation."""
        try:
            timestamp_data = {
                "last_indexed_at": datetime.utcnow().isoformat(),
                "last_indexed_at_local": datetime.now().isoformat(),
            }
            with open(self._timestamp_file, 'w') as f:
                json.dump(timestamp_data, f, indent=2)
            logger.info(f"Updated last indexed timestamp: {timestamp_data['last_indexed_at']}")
        except Exception as e:
            logger.warning(f"Failed to update timestamp: {str(e)}")

    def get_last_indexed_timestamp(self) -> Optional[str]:
        """
        Get the timestamp of the last successful indexing operation.

        Returns:
            ISO format timestamp string or None if never indexed.
        """
        try:
            if self._timestamp_file.exists():
                with open(self._timestamp_file, 'r') as f:
                    data = json.load(f)
                    return data.get('last_indexed_at')
        except Exception as e:
            logger.warning(f"Failed to read timestamp: {str(e)}")
        return None

    def save_index(self) -> None:
        """Save the current index to disk.

        Raises:
            ValueError: If no index exists to save.
            StorageError: If saving the index fails.
        """
        if self._index is None:
            raise ValueError("No index to save. Create an index first.")

        try:
            logger.info(f"Saving index to {self.storage_dir}")
            self._index.storage_context.persist(persist_dir=str(self.storage_dir))
            logger.info("Index saved successfully")
            # Update timestamp after successful save
            self.update_last_indexed_timestamp()
        except OSError as e:
            logger.error(f"Failed to save index due to filesystem error: {e}")
            raise StorageError(f"Failed to save index to {self.storage_dir}: {e}")
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
            raise StorageError(f"Index save operation failed: {e}")

    def _get_index_modified_time(self) -> Optional[float]:
        """
        Get the modification time of the index files on disk.

        Returns:
            Timestamp of the most recently modified index file, or None if no index exists.
        """
        docstore_path = self.storage_dir / "docstore.json"
        if not docstore_path.exists():
            return None

        return docstore_path.stat().st_mtime

    def _should_reload_index(self) -> bool:
        """
        Check if the index should be reloaded from disk.

        Returns True if:
        - Index is not loaded yet
        - Index files on disk are newer than the loaded index
        """
        if self._index is None:
            return True

        if self._index_loaded_at is None:
            return True

        disk_modified = self._get_index_modified_time()
        if disk_modified is None:
            return False

        # Reload if disk version is newer than our in-memory version
        return disk_modified > self._index_loaded_at

    def load_index(self, force_reload: bool = False):
        """
        Load an existing index from disk.

        Args:
            force_reload: If True, reload even if already loaded.

        Returns:
            VectorStoreIndex instance.

        Raises:
            IndexNotFoundError: If no saved index exists.
            StorageError: If loading the index fails.
            EmbeddingError: If embedding model setup fails.
        """
        if not (self.storage_dir / "docstore.json").exists():
            raise IndexNotFoundError(
                f"No saved index found in {self.storage_dir}. "
                "Create a new index first."
            )

        # CRITICAL: Setup embeddings BEFORE loading index
        # LlamaIndex needs the embedding model configured to properly load the index
        self._setup_embeddings()

        try:
            logger.info(f"Loading index from {self.storage_dir}")
            # Lazy import heavy deps
            from llama_index.core import StorageContext, load_index_from_storage

            storage_context = StorageContext.from_defaults(
                persist_dir=str(self.storage_dir)
            )
            self._index = load_index_from_storage(storage_context)
            self._index_loaded_at = datetime.now().timestamp()
            logger.info("Index loaded successfully")
            return self._index
        except ImportError as e:
            logger.error(f"Failed to import storage dependencies: {e}")
            raise StorageError(f"Missing required dependencies: {e}")
        except OSError as e:
            logger.error(f"Failed to load index due to filesystem error: {e}")
            raise StorageError(f"Failed to load index from {self.storage_dir}: {e}")
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            raise StorageError(f"Index load operation failed: {e}")

    def index_directory(
        self,
        directory: Optional[Path] = None,
        force_rebuild: bool = False,
        triggered_by: str = "unknown"
    ) -> Tuple[Any, int]:
        """
        Index all documents in a directory with database tracking.

        Args:
            directory: Directory containing documents. Defaults to config.DATA_DIR.
            force_rebuild: If True, rebuild index even if it exists.
            triggered_by: Source of the operation ('cli' or 'api'). Defaults to 'unknown'.

        Returns:
            Tuple of (VectorStoreIndex instance, operation_id).

        Raises:
            IndexCreationError: If index creation fails.
            StorageError: If saving the index fails.
        """
        # Create database record with SCHEDULED status
        operation_id = index_db.create_index_operation(
            triggered_by=triggered_by,
            force_rebuild=force_rebuild,
            embedding_model=self.embedding_model_name,
            storage_dir=self.storage_dir,
            data_dir=directory or config.DATA_DIR,
        )
        logger.info(f"Created index operation #{operation_id}")

        try:
            # Try to load existing index unless force rebuild
            if not force_rebuild:
                try:
                    index = self.load_index()
                    # Mark as completed immediately (no actual work done)
                    index_db.update_status(
                        operation_id=operation_id,
                        status=IndexOperationStatus.COMPLETED,
                        num_documents=len(self._index.docstore.docs) if self._index else 0,
                        duration_seconds=0.0,
                    )
                    return index, operation_id
                except IndexNotFoundError:
                    logger.info("No existing index found, creating new one...")

            # Update status to IN_PROGRESS
            index_db.update_status(
                operation_id=operation_id,
                status=IndexOperationStatus.IN_PROGRESS
            )

            start_time = datetime.utcnow()

            # Load documents (import loader lazily to avoid heavy imports at module import)
            from src.document_loader import DocumentLoader
            loader = DocumentLoader(data_dir=directory)
            documents = loader.load_documents()

            # Create and save index
            index = self.create_index(documents)
            self.save_index()

            # Calculate duration
            end_time = datetime.utcnow()
            duration = (end_time - start_time).total_seconds()

            # Update status to COMPLETED
            index_db.update_status(
                operation_id=operation_id,
                status=IndexOperationStatus.COMPLETED,
                num_documents=len(documents),
                duration_seconds=duration,
            )

            return index, operation_id

        except Exception as e:
            # Update status to ERROR
            index_db.update_status(
                operation_id=operation_id,
                status=IndexOperationStatus.ERROR,
                error_message=str(e),
            )
            logger.error(f"Index operation #{operation_id} failed: {e}")
            raise

    def get_index(self) -> Optional[Any]:
        """
        Get the current index, loading or reloading from disk if necessary.

        Automatically reloads the index if it has been updated on disk since
        it was last loaded into memory.

        Returns:
            VectorStoreIndex instance or None.
        """
        # Check if we need to (re)load the index
        if self._should_reload_index():
            try:
                if self._index is not None:
                    logger.info("Index has been updated on disk, reloading...")
                self.load_index()
            except IndexNotFoundError:
                logger.warning("No index available")
                return None

        return self._index

    def delete_index(self) -> None:
        """Delete the saved index from disk.

        Raises:
            StorageError: If deletion fails.
        """
        try:
            if self.storage_dir.exists():
                import shutil
                shutil.rmtree(self.storage_dir)
                self.storage_dir.mkdir(parents=True, exist_ok=True)
                self._index = None
                self._index_loaded_at = None
                logger.info("Index deleted successfully")
        except OSError as e:
            logger.error(f"Failed to delete index due to filesystem error: {e}")
            raise StorageError(f"Failed to delete index from {self.storage_dir}: {e}")
        except Exception as e:
            logger.error(f"Failed to delete index: {e}")
            raise StorageError(f"Index deletion failed: {e}")

    def get_index_stats(self) -> dict:
        """
        Get statistics about the current index.

        Returns:
            Dictionary with index statistics including last indexed timestamp.
        """
        # Get last indexed timestamp (works even if index not loaded)
        last_indexed = self.get_last_indexed_timestamp()

        # Try to load index if not already loaded (same as get_index())
        if self._index is None:
            try:
                self.load_index()
            except IndexNotFoundError:
                # Index doesn't exist on disk
                return {
                    "status": "No index loaded",
                    "last_indexed_at": last_indexed
                }
            except Exception as e:
                # Failed to load index
                logger.error(f"Failed to load index for stats: {e}")
                return {
                    "status": "Error loading index",
                    "error": str(e),
                    "last_indexed_at": last_indexed
                }

        try:
            docstore = self._index.docstore
            return {
                "status": "Active",
                "num_documents": len(docstore.docs),
                "storage_dir": str(self.storage_dir),
                "embedding_model": self.embedding_model_name,
                "last_indexed_at": last_indexed
            }
        except Exception as e:
            logger.error(f"Failed to get index stats: {str(e)}")
            return {
                "status": "Error",
                "error": str(e),
                "last_indexed_at": last_indexed
            }

    def list_documents(self) -> List[dict]:
        """
        List all unique documents in the index with their metadata.

        Returns:
            List of dictionaries containing unique document information (deduplicated by file_path).
        """
        if self._index is None:
            try:
                self.load_index()
            except IndexNotFoundError:
                return []

        try:
            docstore = self._index.docstore
            # Use dictionary to deduplicate by file_path
            unique_docs = {}

            for doc_id, doc in docstore.docs.items():
                metadata = doc.metadata or {}
                file_path = metadata.get("file_path", "Unknown")

                # Only add if we haven't seen this file_path before
                if file_path not in unique_docs:
                    unique_docs[file_path] = {
                        "doc_id": doc_id,
                        "file_name": metadata.get("file_name", "Unknown"),
                        "file_path": file_path,
                        "file_type": metadata.get("file_type", "Unknown"),
                    }

            # Return as list, sorted by file_name
            return sorted(unique_docs.values(), key=lambda x: x["file_name"])
        except Exception as e:
            logger.error(f"Failed to list documents: {str(e)}")
            return []
