"""
Configuration management for the RAG system.
Loads settings from environment variables with sensible defaults.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from src.exceptions import ConfigurationError

# Load environment variables from .env file
load_dotenv()

# Module-level logger
logger = logging.getLogger(__name__)

# Set threading environment variables to prevent fork-related deadlocks
# These are defensive settings - worker.py sets them explicitly, but we set them
# here as well in case config.py is imported first or by other entry points.
# Only set if not already configured.
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = "1"
if "MKL_NUM_THREADS" not in os.environ:
    os.environ["MKL_NUM_THREADS"] = "1"
if "OPENBLAS_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
if "VECLIB_MAXIMUM_THREADS" not in os.environ:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
if "NUMEXPR_NUM_THREADS" not in os.environ:
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Set tokenizers parallelism to avoid fork warnings
if "TOKENIZERS_PARALLELISM" not in os.environ:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Disable GPU/CUDA detection to prevent fork-related deadlocks with PyTorch
# This is defensive - worker.py sets these explicitly, but we set them here too
# in case config.py is imported first or by other entry points.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
if "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"


class Config:
    """Configuration class for RAG system settings."""

    # API Configuration
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-4-turbo")
    # FastEmbed model - uses ONNX Runtime (much lighter than PyTorch)
    # Supported models: BAAI/bge-small-en-v1.5, sentence-transformers/all-MiniLM-L6-v2
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # HTTP API Authentication
    API_TOKEN: str = os.getenv("RAG_API_TOKEN", "")

    # CORS Configuration
    # Comma-separated list of allowed origins
    # Example: "http://localhost:3000,https://yourdomain.com"
    # Use "*" for development only (allows all origins)
    ALLOWED_ORIGINS: list = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://localhost:8000"
    ).split(",")

    # Redis Configuration for RQ
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB: int = int(os.getenv("REDIS_DB", "0"))

    @classmethod
    def get_redis_url(cls) -> str:
        """Build Redis URL from configuration."""
        return f"redis://{cls.REDIS_HOST}:{cls.REDIS_PORT}/{cls.REDIS_DB}"

    # Directory Configuration
    BASE_DIR: Path = Path(__file__).parent.parent
    STORAGE_DIR: Path = BASE_DIR / os.getenv("STORAGE_DIR", "storage")
    DATA_DIR: Path = BASE_DIR / os.getenv("DATA_DIR", "data")

    # Database Configuration
    # SQLite database for tracking index operations
    DB_PATH: Path = STORAGE_DIR / os.getenv("DB_NAME", "db.sqlite3")

    # Indexing Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1024"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # LLM Configuration
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1000"))

    # Supported file extensions
    SUPPORTED_EXTENSIONS = {
        ".txt", ".md", ".pdf", ".docx",
        ".py", ".js", ".java", ".cpp", ".c", ".h",
        ".json", ".yaml", ".yml", ".xml",
        ".html", ".css", ".rst"
    }

    @classmethod
    def validate(cls) -> bool:
        """Validate critical configuration settings.

        Raises:
            ConfigurationError: If required configuration is missing or invalid.
        """
        if not cls.OPENROUTER_API_KEY:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is not set. "
                "Please set it in your .env file or environment variables."
            )

        # Create directories if they don't exist
        try:
            cls.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
            cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ConfigurationError(f"Failed to create required directories: {e}")

        return True

    @classmethod
    def get_settings_summary(cls) -> str:
        """Return a formatted summary of current settings."""
        return f"""
Configuration Summary:
---------------------
LLM Model: {cls.LLM_MODEL}
Embedding Model: {cls.EMBEDDING_MODEL}
Storage Directory: {cls.STORAGE_DIR}
Data Directory: {cls.DATA_DIR}
Chunk Size: {cls.CHUNK_SIZE}
Chunk Overlap: {cls.CHUNK_OVERLAP}
Top K Results: {cls.TOP_K}
Temperature: {cls.TEMPERATURE}
Max Tokens: {cls.MAX_TOKENS}
"""

    @classmethod
    def get_settings_dict(cls) -> dict:
        """Return configuration settings as a dictionary."""
        return {
            "LLM_MODEL": cls.LLM_MODEL,
            "EMBEDDING_MODEL": cls.EMBEDDING_MODEL,
            "STORAGE_DIR": str(cls.STORAGE_DIR),
            "DATA_DIR": str(cls.DATA_DIR),
            "CHUNK_SIZE": cls.CHUNK_SIZE,
            "CHUNK_OVERLAP": cls.CHUNK_OVERLAP,
            "TOP_K": cls.TOP_K,
            "TEMPERATURE": cls.TEMPERATURE,
            "MAX_TOKENS": cls.MAX_TOKENS,
        }

    @classmethod
    def get_port(cls, default: int = 8000) -> int:
        """
        Resolve the HTTP server port from the environment with validation.

        Order of precedence handled by the caller:
        - Explicit function arg to server.run() (if provided)
        - PORT env var (this function)
        - default value

        Returns a valid port in range 1..65535. Logs warnings and falls back to
        the provided default when invalid.
        """
        env_port = os.getenv("PORT")
        if env_port is None:
            return default
        try:
            parsed = int(env_port)
            if 1 <= parsed <= 65535:
                return parsed
            logger.warning("Invalid PORT value %s; falling back to %s", env_port, default)
            return default
        except ValueError:
            logger.warning("Non-integer PORT value %s; falling back to %s", env_port, default)
            return default


# Create a singleton instance
config = Config()
