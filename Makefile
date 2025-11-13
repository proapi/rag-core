.PHONY: help install sync run-index run-query run-chat run-stats run-list run-validate run-config test coverage format lint clean redis-start redis-stop redis-status worker api dashboard

help:
	@echo "RAG System - UV-based Makefile with Typer CLI"
	@echo ""
	@echo "Available commands:"
	@echo "  make install       - Install UV and sync dependencies"
	@echo "  make sync          - Sync dependencies with uv.lock"
	@echo ""
	@echo "Background Jobs (RQ):"
	@echo "  make redis-start   - Start Redis via Docker Compose"
	@echo "  make redis-stop    - Stop Redis"
	@echo "  make redis-status  - Check Redis status"
	@echo "  make worker        - Start RQ worker for background indexing"
	@echo "  make api           - Start FastAPI server"
	@echo "  make dashboard     - Start RQ dashboard (optional monitoring UI)"
	@echo ""
	@echo "CLI Commands:"
	@echo "  make run-index     - Index documents in data/"
	@echo "  make run-query     - Run a query (set QUERY='your question')"
	@echo "  make run-chat      - Start interactive chat mode"
	@echo "  make run-stats     - Show index statistics"
	@echo "  make run-list      - List all indexed documents"
	@echo "  make run-validate  - Validate configuration and setup"
	@echo "  make run-config    - Display configuration settings"
	@echo ""
	@echo "Development:"
	@echo "  make test          - Run tests with pytest"
	@echo "  make coverage      - Run tests with coverage report"
	@echo "  make format        - Format code with black"
	@echo "  make lint          - Lint code with ruff"
	@echo "  make clean         - Remove cache and build files"

install:
	@echo "Installing UV..."
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	@echo "Syncing dependencies..."
	uv sync
	@echo ""
	@echo "Installation complete! Try: make run-validate"

sync:
	uv sync

run-index:
	uv run rag index

run-query:
	@if [ -z "$(QUERY)" ]; then \
		echo "Error: Please set QUERY variable"; \
		echo "Example: make run-query QUERY='What are the main topics?'"; \
		exit 1; \
	fi
	uv run rag query "$(QUERY)"

run-chat:
	uv run rag chat

run-stats:
	uv run rag stats

run-list:
	uv run rag list

run-validate:
	uv run rag validate

run-config:
	uv run rag config

# Background Jobs & Services
redis-start:
	@echo "Starting Redis via Docker Compose..."
	docker-compose up -d redis
	@echo "Redis started! Check status with: make redis-status"

redis-stop:
	@echo "Stopping Redis..."
	docker-compose down

redis-status:
	@docker-compose ps redis
	@echo ""
	@docker-compose exec redis redis-cli ping 2>/dev/null || echo "Redis not responding"

worker:
	@echo "Starting RQ worker for indexing jobs..."
	@echo "Make sure Redis is running (make redis-start)"
	@echo ""
	uv run rq worker indexing \
		--url $${REDIS_URL:-redis://localhost:6379/0} \
		--verbose

api:
	@echo "Starting FastAPI server..."
	@echo "Make sure Redis is running (make redis-start)"
	@echo "API will be available at: http://localhost:$${PORT:-8000}"
	@echo "Docs: http://localhost:$${PORT:-8000}/docs"
	uv run rag-api

dashboard:
	@echo "Starting RQ Dashboard..."
	@echo "Dashboard will be available at: http://localhost:9181"
	uv run rq-dashboard --redis-url $${REDIS_URL:-redis://localhost:6379/0}

test:
	uv run pytest tests/ -v

coverage:
	uv run pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

format:
	uv sync --dev
	uv run black src/ tests/

lint:
	uv sync --dev
	uv run ruff check src/ tests/

clean:
	@echo "Cleaning cache and build files..."
	rm -rf __pycache__
	rm -rf src/__pycache__
	rm -rf tests/__pycache__
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf htmlcov
	rm -rf .coverage
	rm -rf dist
	rm -rf *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	@echo "Clean complete!"
