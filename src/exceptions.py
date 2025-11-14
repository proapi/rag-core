"""
Custom exception classes for the RAG system.

Provides a domain-specific exception hierarchy for better error handling
and more semantic error reporting throughout the application.
"""


class RAGException(Exception):
    """Base exception for all RAG system errors."""
    pass


class ConfigurationError(RAGException):
    """Raised when configuration is invalid or missing required values."""
    pass


class IndexNotFoundError(RAGException):
    """Raised when attempting to use an index that doesn't exist."""
    pass


class IndexCreationError(RAGException):
    """Raised when index creation fails."""
    pass


class DocumentLoadError(RAGException):
    """Raised when document loading or parsing fails."""
    pass


class QueryError(RAGException):
    """Raised when query processing fails."""
    pass


class EmbeddingError(RAGException):
    """Raised when embedding model initialization or operation fails."""
    pass


class LLMError(RAGException):
    """Raised when LLM client initialization or operation fails."""
    pass


class StorageError(RAGException):
    """Raised when storage operations (save/load) fail."""
    pass
