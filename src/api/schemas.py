"""
Pydantic schemas for the RAG FastAPI server.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="Overall service status")
    version: Optional[str] = Field(default=None, description="Service version")
    index_status: Optional[str] = Field(default=None, description="Index status summary")


class ConfigResponse(BaseModel):
    settings: Dict[str, Any] = Field(description="Current configuration settings (sanitized)")


class Source(BaseModel):
    text: str = Field(description="Excerpt of the source content")
    score: Optional[float] = Field(default=None, description="Similarity score of the source")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Source metadata")


class QueryRequest(BaseModel):
    question: str = Field(..., description="User question to ask against the indexed documents")
    sources: bool = Field(False, description="Whether to return source documents")
    stream: bool = Field(False, description="Whether to stream the answer")
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of source documents to retrieve (1-20). Overrides default when provided.",
    )


class QueryResponse(BaseModel):
    answer: str = Field(description="Generated answer text")
    sources: Optional[List[Source]] = Field(default=None, description="List of source snippets")


class ChatRequest(BaseModel):
    question: str = Field(..., description="User message to chat with the documents")
    stream: bool = Field(False, description="Whether to stream the assistant response")
    top_k: Optional[int] = Field(
        default=None, ge=1, le=20, description="Retrieval depth for this chat turn"
    )


class BuildIndexRequest(BaseModel):
    force: bool = Field(
        default=False, description="Force rebuild of index even if it already exists."
    )


class IndexOperationResponse(BaseModel):
    status: str = Field(description="Operation status message")
    stats: Optional[Dict[str, Any]] = Field(
        default=None, description="Index statistics after the operation"
    )


class StatsResponse(BaseModel):
    status: str
    num_documents: Optional[int] = None
    storage_dir: Optional[str] = None
    embedding_model: Optional[str] = None
    last_indexed_at: Optional[str] = None
    latest_operation_id: Optional[int] = None
    operation_status: Optional[str] = None
    operation_triggered_by: Optional[str] = None
    error: Optional[str] = None


class DocumentInfo(BaseModel):
    doc_id: str
    file_name: str
    file_path: str
    file_type: str


class UploadResponse(BaseModel):
    status: str
    file_name: str
    file_size: int
    indexed: bool = False
    note: Optional[str] = None


class JobStatusResponse(BaseModel):
    job_id: str = Field(description="RQ job ID")
    status: str = Field(description="Job status: queued, started, finished, failed, deferred")
    created_at: Optional[str] = Field(default=None, description="When the job was created")
    started_at: Optional[str] = Field(default=None, description="When the job started")
    ended_at: Optional[str] = Field(default=None, description="When the job ended")
    result: Optional[Dict[str, Any]] = Field(default=None, description="Job result if finished")
    error: Optional[str] = Field(default=None, description="Error message if failed")


class StorageMetadata(BaseModel):
    """Metadata from storage folder files"""

    docstore_size_bytes: Optional[int] = Field(
        default=None, description="Size of docstore.json file in bytes"
    )
    vector_store_size_bytes: Optional[int] = Field(
        default=None, description="Size of vector store file in bytes"
    )
    index_store_size_bytes: Optional[int] = Field(
        default=None, description="Size of index store file in bytes"
    )
    last_indexed_at: Optional[str] = Field(
        default=None, description="Timestamp from last_indexed.json"
    )
    last_indexed_at_local: Optional[str] = Field(
        default=None, description="Local timestamp from last_indexed.json"
    )
    current_status: Optional[str] = Field(
        default=None, description="Current status from index_status.json"
    )
    status_message: Optional[str] = Field(
        default=None, description="Status message from index_status.json"
    )
    status_updated_at: Optional[str] = Field(
        default=None, description="When status was last updated"
    )


class IndexDetail(BaseModel):
    """Comprehensive information about a single index operation"""

    # Database operation data
    operation_id: int = Field(description="Unique operation ID from database")
    status: str = Field(description="Operation status (scheduled, in_progress, completed, error)")
    embedding_model: str = Field(description="Embedding model used for this index")
    storage_dir: str = Field(description="Storage directory path")
    data_dir: str = Field(description="Data directory path")
    chunk_size: int = Field(description="Chunk size used for indexing")
    chunk_overlap: int = Field(description="Chunk overlap used for indexing")
    top_k: int = Field(description="Top K value for retrieval")
    force_rebuild: bool = Field(description="Whether this was a forced rebuild")
    triggered_by: str = Field(description="How the operation was triggered (cli or api)")
    num_documents: Optional[int] = Field(default=None, description="Number of documents indexed")
    duration_seconds: Optional[float] = Field(
        default=None, description="Duration of the operation in seconds"
    )
    error_message: Optional[str] = Field(default=None, description="Error message if failed")
    scheduled_at: str = Field(description="When the operation was scheduled")
    started_at: Optional[str] = Field(default=None, description="When the operation started")
    completed_at: Optional[str] = Field(default=None, description="When the operation completed")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Additional metadata as JSON"
    )

    # Storage metadata (only for the latest/most recent operation)
    storage: Optional[StorageMetadata] = Field(
        default=None, description="Storage folder metadata (for most recent index only)"
    )


class IndexesResponse(BaseModel):
    """Response containing all index operations"""

    total: int = Field(description="Total number of index operations")
    indexes: List[IndexDetail] = Field(description="List of all index operations")
