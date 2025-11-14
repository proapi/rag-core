# Contributing to RAG System

Thank you for your interest in contributing to the RAG System! This document provides guidelines and instructions for contributing.

## Development Setup

### Prerequisites

- Python 3.9 or higher
- UV package manager ([Install instructions](https://docs.astral.sh/uv/getting-started/installation/))
- OpenRouter API key for testing

### Quick Setup

```bash
# Clone the repository
git clone <repository-url>
cd rag-system

# Run the setup script
./setup.sh

# Or manually:
uv sync
cp .env.example .env
# Edit .env and add your API key
```

## Development Workflow

### Installing Dependencies

```bash
# Sync all dependencies (including dev dependencies)
uv sync

# Add a new runtime dependency
uv add <package-name>

# Add a new dev dependency
uv add --dev <package-name>

# Remove a dependency
uv remove <package-name>
```

### Running the Application

```bash
# Index documents
uv run python -m src.main index

# Query documents
uv run python -m src.main query "your question"

# Start chat mode
uv run python -m src.main chat

# Using Makefile shortcuts
make run-index
make run-chat
make run-query QUERY="your question"
```

### Code Quality

We use several tools to maintain code quality:

```bash
# Format code with Black
uv run black src/

# Lint code with Ruff
uv run ruff check src/

# Type checking with mypy
uv run mypy src/

# Or use Makefile
make format
make lint
```

### Testing

```bash
# Run all tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src

# Run specific test file
uv run pytest tests/test_specific.py

# Or use Makefile
make test
```

## Project Structure

```
rag-system/
├── src/
│   ├── __init__.py
│   ├── config.py           # Configuration management
│   ├── document_loader.py  # Document loading and parsing
│   ├── indexer.py          # Vector index creation
│   ├── llm_client.py       # OpenRouter LLM client
│   ├── query_engine.py     # RAG query processing
│   └── main.py             # CLI interface
├── tests/                  # Test files (to be added)
├── data/                   # Sample documents for testing
├── storage/                # Vector index storage
├── pyproject.toml          # Project configuration and dependencies
├── uv.lock                 # Locked dependency versions
├── Makefile                # Common development tasks
├── setup.sh                # Quick setup script
└── README.md               # User documentation
```

## Code Style Guidelines

### Python Style

- Follow PEP 8 guidelines
- Use type hints where appropriate
- Maximum line length: 100 characters
- Use meaningful variable and function names
- Add docstrings to all public functions and classes

### Docstring Format

```python
def function_name(param1: str, param2: int) -> bool:
    """
    Brief description of what the function does.

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of return value.

    Raises:
        ValueError: When something goes wrong.
    """
    pass
```

### Commit Messages

- Use clear, descriptive commit messages
- Start with a verb in present tense (Add, Fix, Update, Remove)
- Keep the first line under 50 characters
- Add details in the body if needed

Example:
```
Add support for PPTX documents

- Integrate python-pptx library
- Add PPTX to supported extensions
- Update documentation
```

## Making Changes

1. **Create a branch** for your changes:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following the style guidelines

3. **Test your changes**:
   ```bash
   make test
   make lint
   ```

4. **Commit your changes**:
   ```bash
   git add .
   git commit -m "Your descriptive commit message"
   ```

5. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```

6. **Create a Pull Request** with a clear description of your changes

## Areas for Contribution

We welcome contributions in these areas:

### Features
- [ ] Additional document format support (images, audio, video)
- [ ] Multiple index management
- [ ] Conversation memory for chat mode
- [ ] Web UI interface
- [ ] Document update detection
- [ ] Custom prompt templates
- [ ] Metadata filtering in queries

### Improvements
- [ ] Add comprehensive test suite
- [ ] Improve error handling and logging
- [ ] Add progress bars for long operations
- [ ] Optimize indexing performance
- [ ] Add caching for queries
- [ ] Better configuration validation

### Documentation
- [ ] Add code examples
- [ ] Create video tutorials
- [ ] Improve API documentation
- [ ] Add troubleshooting guides
- [ ] Write blog posts about use cases

## Questions?

Feel free to open an issue for:
- Bug reports
- Feature requests
- Questions about contributing
- General discussion

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (MIT).

Thank you for contributing! 🎉
