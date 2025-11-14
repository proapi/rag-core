"""
Query engine module for RAG query processing.
"""

import logging
from typing import Optional, Generator
from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.response_synthesizers import ResponseMode
from src.config import config
from src.indexer import RAGIndexer
from src.llm_client import get_llm_client
from llama_index.core import Settings
from src.exceptions import QueryError, LLMError, IndexNotFoundError

logger = logging.getLogger(__name__)


class QueryEngine:
    """Handles query processing and response generation using RAG."""

    def __init__(
        self,
        indexer: Optional[RAGIndexer] = None,
        top_k: Optional[int] = None,
        response_mode: str = "compact"
    ):
        """
        Initialize the query engine.

        Args:
            indexer: RAGIndexer instance. Creates new one if not provided.
            top_k: Number of top documents to retrieve. Defaults to config.TOP_K.
            response_mode: Response synthesis mode. Options: 'refine', 'compact', 'tree_summarize'.
        """
        self.indexer = indexer or RAGIndexer()
        self.top_k = top_k or config.TOP_K
        self.response_mode = response_mode
        self._query_engine = None

    def _create_query_engine(self, index: VectorStoreIndex) -> RetrieverQueryEngine:
        """
        Create a query engine from an index.

        Args:
            index: VectorStoreIndex to create query engine from.

        Returns:
            RetrieverQueryEngine instance.

        Raises:
            LLMError: If LLM initialization fails.
        """
        # ALWAYS set our OpenRouter LLM (don't check if None - LlamaIndex may set defaults)
        logger.info("Initializing LLM for query engine")
        Settings.llm = get_llm_client().llm

        # Create retriever
        retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=self.top_k
        )

        # Create response synthesizer
        response_synthesizer = get_response_synthesizer(
            response_mode=ResponseMode(self.response_mode)
        )

        # Create query engine
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer
        )

        return query_engine

    def query(self, question: str) -> str:
        """
        Query the RAG system with a question.

        Args:
            question: User's question.

        Returns:
            Answer string from the RAG system.

        Raises:
            IndexNotFoundError: If no index is available.
            QueryError: If query processing fails.

        Note:
            For streaming responses, use stream_query() instead.
        """
        # Get or load index
        index = self.indexer.get_index()
        if index is None:
            raise IndexNotFoundError(
                "No index available. Please index documents first using 'index' command."
            )

        # Create query engine if needed
        if self._query_engine is None:
            logger.info(f"Creating query engine with top_k={self.top_k}")
            self._query_engine = self._create_query_engine(index)

        try:
            logger.info(f"Processing query: {question}")
            response = self._query_engine.query(question)
            return str(response)

        except Exception as e:
            logger.error(f"Error during query: {e}")
            raise QueryError(f"Query processing failed: {e}")

    def query_with_sources(self, question: str) -> dict:
        """
        Query and return answer with source documents.

        Args:
            question: User's question.

        Returns:
            Dictionary with 'answer' and 'sources' keys.

        Raises:
            IndexNotFoundError: If no index is available.
            QueryError: If query processing fails.
        """
        # Get or load index
        index = self.indexer.get_index()
        if index is None:
            raise IndexNotFoundError("No index available. Please index documents first.")

        # Create query engine if needed
        if self._query_engine is None:
            self._query_engine = self._create_query_engine(index)

        try:
            response = self._query_engine.query(question)

            # Extract source information
            sources = []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    source_info = {
                        'text': node.node.text[:200] + "...",  # Preview
                        'score': node.score,
                        'metadata': node.node.metadata
                    }
                    sources.append(source_info)

            return {
                'answer': str(response),
                'sources': sources
            }

        except Exception as e:
            logger.error(f"Error during query with sources: {e}")
            raise QueryError(f"Query with sources failed: {e}")

    def stream_query(self, question: str) -> Generator[str, None, None]:
        """
        Stream query response token by token.

        Args:
            question: User's question.

        Yields:
            Response chunks as they are generated.

        Raises:
            IndexNotFoundError: If no index is available.
            LLMError: If LLM configuration fails.
            QueryError: If streaming query fails.
        """
        # Get or load index
        index = self.indexer.get_index()
        if index is None:
            raise IndexNotFoundError("No index available. Please index documents first.")

        # ALWAYS set our OpenRouter LLM (don't check if None - LlamaIndex may set defaults)
        try:
            Settings.llm = get_llm_client().llm
        except Exception as e:
            raise LLMError(f"Failed to configure LLM for streaming: {e}")

        try:
            logger.info(f"Processing streaming query: {question}")

            # Create streaming query engine with class configuration
            streaming_engine = index.as_query_engine(
                streaming=True,
                similarity_top_k=self.top_k,
                response_mode=self.response_mode
            )

            streaming_response = streaming_engine.query(question)

            # Stream response tokens
            for text in streaming_response.response_gen:
                yield text

        except Exception as e:
            logger.error(f"Error during streaming query: {e}")
            raise QueryError(f"Streaming query failed: {e}")

    def reset(self):
        """Reset the query engine, forcing recreation on next query."""
        self._query_engine = None
        logger.info("Query engine reset")


def create_query_engine(
    indexer: Optional[RAGIndexer] = None,
    top_k: Optional[int] = None
) -> QueryEngine:
    """
    Factory function to create a QueryEngine instance.

    Args:
        indexer: Optional RAGIndexer instance.
        top_k: Number of top documents to retrieve.

    Returns:
        Configured QueryEngine instance.
    """
    return QueryEngine(indexer=indexer, top_k=top_k)
