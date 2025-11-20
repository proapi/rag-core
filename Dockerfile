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

# Gains a little bit of space on the final container
# Ensures wheels/caches aren’t included in the venv
RUN find /app/.venv -name "__pycache__" -type d -exec rm -rf {} +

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
COPY --chown=app:app Makefile ./

# Create directories for runtime data with proper permissions
RUN mkdir -p data logs storage tmp && \
    chown -R app:app data logs storage tmp

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    LOG_TO_FILE=false \
    PORT=8000

# Expose API port (can be overridden via PORT environment variable)
EXPOSE ${PORT}

# Switch to non-root user for security
USER app

# Run the application (using shell to expand $PORT environment variable)
CMD ["/bin/sh", "-c", "/app/.venv/bin/uvicorn src.api.server:app --host 0.0.0.0 --port $PORT"]