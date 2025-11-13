"""
Document loader module for loading and processing various file types.

To keep RQ workers responsive, avoid importing heavy LlamaIndex modules at
module import time. We lazily import inside methods right before use.
"""

import logging
from pathlib import Path
from typing import List, Optional, Any
from src.config import config
from src.exceptions import DocumentLoadError

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles loading documents from a directory with various file types."""

    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize the document loader.

        Args:
            data_dir: Directory containing documents to load.
                     Defaults to config.DATA_DIR if not provided.
        """
        self.data_dir = data_dir or config.DATA_DIR
        self.supported_extensions = list(config.SUPPORTED_EXTENSIONS)

    def load_documents(
        self,
        directory: Optional[Path] = None,
        recursive: bool = True,
        required_exts: Optional[List[str]] = None
    ) -> List[Any]:
        """
        Load documents from the specified directory.

        Args:
            directory: Directory to load documents from. Defaults to self.data_dir.
            recursive: Whether to recursively scan subdirectories.
            required_exts: List of file extensions to load. None means all supported.

        Returns:
            List of LlamaIndex Document objects.

        Raises:
            DocumentLoadError: If directory doesn't exist, is empty, or loading fails.
        """
        load_dir = directory or self.data_dir

        if not load_dir.exists():
            raise DocumentLoadError(f"Directory does not exist: {load_dir}")

        logger.info(f"Loading documents from: {load_dir}")

        try:
            # Lazy import to avoid heavy deps at module import time
            from llama_index.core import SimpleDirectoryReader

            # Use LlamaIndex's SimpleDirectoryReader
            reader = SimpleDirectoryReader(
                input_dir=str(load_dir),
                recursive=recursive,
                required_exts=required_exts or self.supported_extensions,
                exclude_hidden=True,
                errors='ignore'  # Skip files that can't be read
            )

            documents = reader.load_data()

            if not documents:
                raise DocumentLoadError(f"No documents found in {load_dir}")

            logger.info(f"Successfully loaded {len(documents)} documents")

            # Add metadata
            for doc in documents:
                if hasattr(doc, 'metadata') and 'file_path' in doc.metadata:
                    file_path = Path(doc.metadata['file_path'])
                    doc.metadata['file_name'] = file_path.name
                    doc.metadata['file_type'] = file_path.suffix
                    doc.metadata['file_size'] = file_path.stat().st_size if file_path.exists() else 0

            return documents

        except DocumentLoadError:
            # Re-raise our custom exceptions
            raise
        except ImportError as e:
            logger.error(f"Failed to import document reader dependencies: {e}")
            raise DocumentLoadError(f"Missing required dependencies: {e}")
        except OSError as e:
            logger.error(f"Filesystem error while loading documents: {e}")
            raise DocumentLoadError(f"Failed to read documents from {load_dir}: {e}")
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            raise DocumentLoadError(f"Document loading failed: {e}")

    def get_text_splitter(self):
        """
        Create and return a text splitter for chunking documents.

        Returns:
            SentenceSplitter configured with settings from config.
        """
        # Lazy import to avoid heavy deps at module import time
        from llama_index.core.node_parser import SentenceSplitter

        return SentenceSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )

    def split_documents(self, documents: List[Any]) -> List[Any]:
        """
        Split documents into smaller chunks.

        Args:
            documents: List of documents to split.

        Returns:
            List of document chunks.
        """
        splitter = self.get_text_splitter()
        nodes = splitter.get_nodes_from_documents(documents)

        logger.info(f"Split {len(documents)} documents into {len(nodes)} chunks")

        return nodes

    def count_files(self, directory: Optional[Path] = None) -> int:
        """
        Count the number of supported files in the directory.

        Args:
            directory: Directory to count files in. Defaults to self.data_dir.

        Returns:
            Number of supported files found.
        """
        count_dir = directory or self.data_dir

        if not count_dir.exists():
            return 0

        count = 0
        for ext in self.supported_extensions:
            count += len(list(count_dir.rglob(f"*{ext}")))

        return count

    def list_files(self, directory: Optional[Path] = None) -> List[Path]:
        """
        List all supported files in the directory.

        Args:
            directory: Directory to list files from. Defaults to self.data_dir.

        Returns:
            List of file paths.
        """
        list_dir = directory or self.data_dir

        if not list_dir.exists():
            return []

        files = []
        for ext in self.supported_extensions:
            files.extend(list_dir.rglob(f"*{ext}"))

        return sorted(files)
