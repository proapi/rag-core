"""
LLM client module for OpenRouter integration.
"""

import logging
from typing import Optional
from llama_index.llms.openrouter import OpenRouter
from llama_index.core.llms import ChatMessage
from src.config import config
from src.exceptions import LLMError, ConfigurationError

logger = logging.getLogger(__name__)


class LLMClient:
    """Manages LLM interactions through OpenRouter."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ):
        """
        Initialize the LLM client.

        Args:
            api_key: OpenRouter API key. Defaults to config value.
            model: Model identifier. Defaults to config value.
            temperature: Sampling temperature. Defaults to config value.
            max_tokens: Maximum tokens in response. Defaults to config value.

        Raises:
            ConfigurationError: If API key is not provided.
        """
        self.api_key = api_key or config.OPENROUTER_API_KEY
        self.model = model or config.LLM_MODEL
        self.temperature = temperature if temperature is not None else config.TEMPERATURE
        self.max_tokens = max_tokens or config.MAX_TOKENS

        if not self.api_key:
            raise ConfigurationError("OpenRouter API key is required")

        self._llm = None

    @property
    def llm(self) -> OpenRouter:
        """
        Lazy-load and return the LLM instance.

        Returns:
            Configured OpenRouter LLM instance.

        Raises:
            LLMError: If LLM initialization fails.
        """
        if self._llm is None:
            logger.info(f"Initializing OpenRouter with model: {self.model}")
            try:
                self._llm = OpenRouter(
                    api_key=self.api_key,
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
            except ImportError as e:
                logger.error(f"Failed to import OpenRouter: {e}")
                raise LLMError(f"Missing required dependencies: {e}")
            except Exception as e:
                logger.error(f"Failed to initialize OpenRouter: {e}")
                raise LLMError(f"LLM initialization failed for model '{self.model}': {e}")

        return self._llm

    def chat(self, messages: list[ChatMessage]) -> str:
        """
        Send chat messages to the LLM and get a response.

        Args:
            messages: List of ChatMessage objects.

        Returns:
            Response text from the LLM.

        Raises:
            LLMError: If chat request fails.
        """
        try:
            response = self.llm.chat(messages)
            return response.message.content
        except Exception as e:
            logger.error(f"Error during chat: {e}")
            raise LLMError(f"Chat request failed: {e}")

    def complete(self, prompt: str) -> str:
        """
        Send a completion prompt to the LLM.

        Args:
            prompt: Text prompt to complete.

        Returns:
            Completion text from the LLM.

        Raises:
            LLMError: If completion request fails.
        """
        try:
            response = self.llm.complete(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Error during completion: {e}")
            raise LLMError(f"Completion request failed: {e}")

    def stream_chat(self, messages: list[ChatMessage]):
        """
        Stream chat responses from the LLM.

        Args:
            messages: List of ChatMessage objects.

        Yields:
            Response chunks from the LLM.

        Raises:
            LLMError: If streaming request fails.
        """
        try:
            response = self.llm.stream_chat(messages)
            for chunk in response:
                yield chunk.delta
        except Exception as e:
            logger.error(f"Error during streaming: {e}")
            raise LLMError(f"Streaming request failed: {e}")

    def get_model_info(self) -> dict:
        """
        Get information about the current model configuration.

        Returns:
            Dictionary with model information.
        """
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }


def get_llm_client() -> LLMClient:
    """
    Factory function to create and return an LLM client instance.

    Returns:
        Configured LLMClient instance.
    """
    return LLMClient()
