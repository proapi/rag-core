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
