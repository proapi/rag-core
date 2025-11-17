# ============================================
# Builder Stage: Install dependencies
# ============================================
FROM python:3.13-slim AS builder

# Install uv package manager
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Copy dependency files first for better caching
# These files change less frequently than source code
# README.md is required by hatchling during package build
COPY pyproject.toml uv.lock README.md ./

# Install dependencies in a virtual environment
# --frozen: Don't update lockfile (production safety)
# --no-cache: Don't cache downloads (smaller layer)
# --no-dev: Skip development dependencies
RUN uv sync --frozen --no-cache --no-dev

# ============================================
# Runtime Stage: Minimal production image
# ============================================
FROM python:3.13-slim AS runtime

LABEL org.opencontainers.image.source=https://github.com/proapi/rag-core
LABEL org.opencontainers.image.description="Production-ready RAG API service"
LABEL org.opencontainers.image.licenses="MIT"

# Security: Create non-root user
RUN groupadd -r app && \
    useradd -r -g app -u 1000 -m -s /sbin/nologin app

# Set working directory
WORKDIR /app

# Copy uv binary from builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy virtual environment from builder stage
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/uv.lock ./

# Copy application source code
COPY --chown=app:app src/ ./src/
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app README.md ./

# Create directories for runtime data with proper permissions
RUN mkdir -p storage logs && \
    chown -R app:app storage logs

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    LOG_TO_FILE=false \
    PORT=8000

# Expose API port (can be overridden via PORT environment variable)
EXPOSE ${PORT}

# Health check for container orchestration
# Uses PORT environment variable (defaults to 8000)
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\", \"8000\")}/up').read()" || exit 1

# Switch to non-root user for security
USER app

# Run the application
CMD ["uv", "run", "rag-api"]
