# RAG System CORE

A simple yet powerful Retrieval-Augmented Generation (RAG) system built with LlamaIndex and OpenRouter. This system allows you to index documents from a directory and query them using natural language.

## Features

- **Multiple File Type Support**: Process `.txt`, `.md`, `.pdf`, `.docx`, `.py`, `.json`, and more
- **OpenRouter Integration**: Use any LLM available through OpenRouter (GPT-4, Claude, Gemini, etc.)
- **Local Embeddings**: Free embeddings using FastEmbed models
- **Persistent Storage**: Index once, query multiple times
- **Interactive Chat**: Chat interface for ongoing conversations
- **Source Citations**: See which documents were used to answer your questions
- **Streaming Responses**: Real-time response generation
- **Modern CLI with Typer**: Type-safe, intuitive command-line interface with auto-completion
- **Multiple Output Formats**: JSON, table, and text formats for stats and configuration
- **Validation Tools**: Built-in diagnostics to check configuration and dependencies
- **Verbose & Quiet Modes**: Control output verbosity for your workflow
- **Dry-Run Mode**: Preview files before indexing
- **Background Jobs with RQ**: CPU-intensive indexing runs in background workers (see [BACKGROUND_JOBS.md](misc/BACKGROUND_JOBS.md))
- **HTTP API with FastAPI**: Full REST API for integration with other services
- **Job Status Tracking**: Monitor background job progress and get timestamps of last indexing

## Installation

### Prerequisites

- Python 3.9 or higher
- UV package manager ([Install here](https://docs.astral.sh/uv/getting-started/installation/))
- OpenRouter API key ([Get one here](https://openrouter.ai/))

### Quick Start with UV

UV is a fast Python package manager that makes installation a breeze!

**Install UV** (one-time setup):
```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Setup the project:**

1. **Clone or download the project**

```bash
cd rag-core
```

2. **Install dependencies** (UV handles everything automatically!)

```bash
uv sync
```

This single command:
- Creates a virtual environment
- Installs all dependencies
- Creates a lock file for reproducibility
- Takes only 2-5 seconds! ⚡

3. **Configure environment variables**

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenRouter API key:

```env
OPENROUTER_API_KEY=your_actual_api_key_here
LLM_MODEL=openai/gpt-4-turbo
```

### Alternative: Traditional pip/venv (slower)

If you prefer the traditional approach:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

## Usage

All commands use the `rag` CLI which automatically manages your virtual environment with UV:

### Getting Help

```bash
# View all available commands
uv run rag --help

# Get help for a specific command
uv run rag index --help
uv run rag query --help
```

### Global Options

Available for all commands:
- `--version, -v`: Show version information
- `--verbose, -V`: Enable verbose output with debug information
- `--quiet, -q`: Suppress all non-error output

### 1. Index Documents

Place your documents in the `data/` directory, then create the index:

```bash
uv run rag index
```

**Options:**
- `--directory, -d PATH`: Specify a different directory to index
- `--force, -f`: Force rebuild of existing index
- `--dry-run`: Preview files without actually indexing

**Examples:**
```bash
# Index default data directory
uv run rag index

# Index custom directory
uv run rag index -d /path/to/your/documents

# Force rebuild existing index
uv run rag index --force

# Preview files before indexing
uv run rag index --dry-run

# Quiet mode (minimal output)
uv run rag --quiet index
```

### 2. Query Documents

Ask questions about your indexed documents:

```bash
uv run rag query "What are the main topics in the documents?"
```

**Options:**
- `--sources, -s`: Show source documents used for the answer
- `--stream`: Stream the response in real-time
- `--top-k, -k NUMBER`: Number of source documents to retrieve (1-20)

**Examples:**
```bash
# Basic query
uv run rag query "Explain the key concepts"

# With source citations
uv run rag query "What are the main themes?" --sources

# With real-time streaming
uv run rag query "Summarize the content" --stream

# Retrieve more context
uv run rag query "Give me details" --top-k 10
```

### 3. Interactive Chat

Start a chat session for multiple questions:

```bash
uv run rag chat
```

Type your questions and press Enter. Type `exit`, `quit`, or `q` to end the session.

### 4. List Indexed Documents

View all documents in your index:

```bash
uv run rag list
```

**Options:**
- `--format, -f FORMAT`: Output format (table, json, text)

**Examples:**
```bash
# Table view (default)
uv run rag list

# JSON format for scripting
uv run rag list --format json

# Simple text list
uv run rag list -f text
```

### 5. View Statistics

Display information about your index:

```bash
uv run rag stats
```

**Options:**
- `--format, -f FORMAT`: Output format (table, json, text)

**Examples:**
```bash
# Rich table output
uv run rag stats

# JSON for parsing
uv run rag stats --format json

# Plain text
uv run rag stats -f text
```

### 6. View Configuration

See all configuration settings:

```bash
uv run rag config
```

**Options:**
- `--format, -f FORMAT`: Output format (text, json, table)

**Examples:**
```bash
# Formatted panel (default)
uv run rag config

# JSON output
uv run rag config --format json

# Table format
uv run rag config -f table
```

### 7. Validate Setup

Check configuration and dependencies:

```bash
uv run rag validate
```

This command verifies:
- Configuration is valid
- Directories exist
- Documents are available
- Index status

**Example:**
```bash
uv run rag validate
```

### 8. Reset Index

Delete the existing index:

```bash
uv run rag reset
```

**Options:**
- `--force, -f`: Skip confirmation prompt

**Examples:**
```bash
# With confirmation prompt
uv run rag reset

# Force without confirmation
uv run rag reset --force
```

### Quick Command Reference

| Task | Command |
|------|---------|
| Get help | `uv run rag --help` |
| Show version | `uv run rag --version` |
| Index documents | `uv run rag index` |
| Preview files (dry-run) | `uv run rag index --dry-run` |
| Query documents | `uv run rag query "your question"` |
| Query with sources | `uv run rag query "question" --sources` |
| Chat mode | `uv run rag chat` |
| List documents | `uv run rag list` |
| View stats | `uv run rag stats` |
| View config | `uv run rag config` |
| Validate setup | `uv run rag validate` |
| Reset index | `uv run rag reset` |
| Enable shell completion | `uv run rag --install-completion` |

## Configuration

All configuration is managed through environment variables in the `.env` file:

| Variable | Description                           | Default |
|----------|---------------------------------------|---------|
| `OPENROUTER_API_KEY` | Your OpenRouter API key               | Required |
| `LLM_MODEL` | Model to use for responses            | `openai/gpt-4-turbo` |
| `EMBEDDING_MODEL` | FastEmbed model for embeddings        | `BAAI/bge-small-en-v1.5` |
| `CHUNK_SIZE` | Size of text chunks for indexing      | `1024` |
| `CHUNK_OVERLAP` | Overlap between chunks                | `200` |
| `TOP_K` | Number of relevant chunks to retrieve | `5` |
| `TEMPERATURE` | LLM temperature (0-1)                 | `0.7` |
| `MAX_TOKENS` | Maximum tokens in response            | `1000` |

### Supported LLM Models

You can use any model available on OpenRouter. Popular options:

- `openai/gpt-4-turbo`
- `openai/gpt-3.5-turbo`
- `anthropic/claude-3.5-sonnet`
- `anthropic/claude-3-opus`
- `google/gemini-pro`
- `meta-llama/llama-3.1-70b-instruct`

See [OpenRouter Models](https://openrouter.ai/models) for the full list.

## Supported File Types

The system can process the following file types:

- Text: `.txt`, `.md`, `.rst`
- Documents: `.pdf`, `.docx`
- Code: `.py`, `.js`, `.java`, `.cpp`, `.c`, `.h`
- Data: `.json`, `.yaml`, `.yml`, `.xml`
- Web: `.html`, `.css`

## Project Structure

```
rag-core/
   src/
      __init__.py
      config.py           # Configuration management
      document_loader.py  # Document loading and parsing
      indexer.py          # Vector index creation and management
      llm_client.py       # OpenRouter LLM client
      query_engine.py     # RAG query processing
      main.py             # CLI interface
   data/                   # Place your documents here
   storage/                # Vector index storage (auto-created)
   .env                    # Your configuration (create from .env.example)
   .env.example            # Example configuration
   requirements.txt        # Python dependencies
   README.md              # This file
```

## How It Works

1. **Document Loading**: The system scans your `data/` directory and loads all supported files.

2. **Chunking**: Documents are split into smaller chunks (default: 1024 tokens) with overlap for better context.

3. **Embedding**: Each chunk is converted to a vector embedding using a FastEmbed model (runs locally, no API costs).

4. **Indexing**: Embeddings are stored in a vector database (ChromaDB) for fast retrieval.

5. **Query Processing**:
   - Your question is converted to an embedding
   - The system finds the most similar document chunks (default: top 5)
   - Relevant chunks are sent to the LLM along with your question
   - The LLM generates an answer based on the retrieved context

6. **Response**: The answer is displayed to you, optionally with source citations.

## Example Workflow

```bash
# 1. Install UV and set up the project
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# 2. Configure your API key
cp .env.example .env
# Edit .env and add your OpenRouter API key

# 3. Validate your setup
uv run rag validate

# 4. Add some documents to the data folder
cp ~/Documents/my-notes/*.md data/

# 5. Preview what will be indexed
uv run rag index --dry-run

# 6. Create the index
uv run rag index

# 7. View indexed documents
uv run rag list

# 8. Ask questions
uv run rag query "What are the main themes?" --sources

# 9. Or start a chat session
uv run rag chat

# 10. Check stats
uv run rag stats --format table
```

## Troubleshooting

### "OPENROUTER_API_KEY is not set"
Make sure you've created a `.env` file and added your API key. Run `uv run rag validate` to check your configuration.

### "No documents found"
Check that your documents are in the `data/` directory and have supported file extensions. Use `uv run rag index --dry-run` to preview which files will be indexed.

### "No index available"
Run `uv run rag index` to create the index before querying. Use `uv run rag validate` to check the status of your index.

### Embedding model download is slow
The first time you run the system, it needs to download the embedding model (~100MB). This is a one-time download.

### Out of memory errors
Try reducing `CHUNK_SIZE` or the number of documents you're indexing.

## Performance Tips

- **Use smaller embedding models** for faster indexing: `sentence-transformers/all-MiniLM-L6-v2`
- **Adjust TOP_K** to balance between context quality and cost (fewer chunks = less API cost)
- **Use cheaper LLM models** for testing: `openai/gpt-3.5-turbo` or `google/gemini-flash`
- **Index once, query many times** - the index is persisted and doesn't need to be rebuilt

## Cost Considerations

- **Embeddings**: FREE (runs locally using FastEmbed)
- **Vector Storage**: FREE (ChromaDB, stored locally)
- **LLM Queries**: Paid (through OpenRouter, varies by model)
  - GPT-3.5-Turbo: ~$0.001 per query
  - GPT-4-Turbo: ~$0.01 per query
  - Claude 3.5 Sonnet: ~$0.015 per query

## Why UV?

This project uses [UV](https://docs.astral.sh/uv/) instead of traditional pip/venv for several key benefits:

- **⚡ Lightning Fast**: 10-100x faster than pip for installing dependencies (2-5s vs 30-60s)
- **🔒 Reproducible**: `uv.lock` ensures everyone gets the exact same dependency versions
- **🎯 Modern**: Uses `pyproject.toml` (PEP 621 standard) instead of legacy `requirements.txt`
- **🔧 All-in-One**: Single tool for environments, dependencies, and running scripts
- **🚀 Better Errors**: Clearer error messages and faster dependency resolution

**Speed Comparison:**
```bash
# Traditional pip (30-60 seconds)
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt

# UV (2-5 seconds)
uv sync
```

**Simple Commands:**
```bash
uv sync              # Install/update all dependencies
uv add <package>     # Add a new dependency
uv remove <package>  # Remove a dependency
uv run <command>     # Run a command in the environment
uv pip list          # List installed packages
```

## Development

### Adding Dependencies

```bash
# Add a runtime dependency
uv add <package-name>

# Add a development dependency
uv add --dev <package-name>

# Example: Add pytest for testing
uv add --dev pytest
```

### Running Tests (when implemented)

```bash
uv run pytest
```

### Code Formatting (optional dev tools)

```bash
# Install dev tools
uv sync --dev

# Format code
uv run black src/

# Lint code
uv run ruff check src/
```

## License

This project is provided as-is for educational and commercial use.

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the logs in `application.log`
3. Open an issue on GitHub

## Future Enhancements

Potential improvements for this system:

- [ ] Web UI interface
- [ ] Support for image documents
- [ ] Multiple index management
- [ ] Conversation memory for chat mode
- [ ] Document update detection and incremental indexing
- [ ] Export conversations
- [ ] Custom prompt templates
- [ ] Metadata filtering in queries


## HTTP API (FastAPI)

In addition to the CLI, the core service now exposes an HTTP API using FastAPI, complete with OpenAPI docs.

- Start the API server:
  - With UV console script: `uv run rag-api`
  - Or with Uvicorn: `uv run uvicorn src.api.server:app --reload`
- OpenAPI documentation:
  - Swagger UI: http://127.0.0.1:8000/docs
  - ReDoc: http://127.0.0.1:8000/redoc
- Server port:
  - The `rag-api` script will use the `PORT` environment variable if set; otherwise it defaults to `8000`.
  - Example:
    ```bash
    export PORT=8787
    uv run rag-api
    # Now the server is at http://127.0.0.1:8787
    ```
  - Alternatively, when using Uvicorn directly you can pass `--port`:
    ```bash
    uv run uvicorn src.api.server:app --reload --port 8787
    ```

### Authentication

All API endpoints (except `/health` and the docs at `/docs`, `/redoc`, `/openapi.json`) require a Bearer token.

- Set `RAG_API_TOKEN` in your `.env` (see `.env.example`). The server refuses to start without it.
- Send the token with each request:
  - Header: `Authorization: Bearer <your_token>`
- In Swagger UI, click the “Authorize” button and enter your token to try endpoints.

### Endpoints overview

- Meta
  - GET `/health` → service and index status
  - GET `/version` → service version
  - GET `/config` → current sanitized configuration

- Query & Chat
  - POST `/query` → JSON body `{ question, sources?: bool, stream?: bool, top_k?: int }`
    - When `stream=true`, the response is `text/plain` streamed; otherwise returns JSON:
      ```json
      { "answer": "...", "sources": [{"text": "...", "score": 0.9, "metadata": {}}] }
      ```
  - POST `/chat` → same shape as `/query` but no sources; supports streaming

- Index management
  - POST `/index/build` → build (or rebuild) index; body `{ directory?: string, force?: bool }`
  - POST `/index/reset` → delete saved index
  - GET `/index/stats` → index stats

- Documents
  - GET `/documents` → list documents in the current index
  - POST `/documents/upload` (multipart form) → fields: `file`, `auto_index?=false`

### Curl examples

- Health
  ```bash
  curl -s http://127.0.0.1:8000/health | jq
  ```

- Build index (default data directory)
  ```bash
  curl -s -X POST http://127.0.0.1:8000/index/build \
    -H "Authorization: Bearer $RAG_API_TOKEN" \
    -H 'Content-Type: application/json' \
    -d '{"force": true}' | jq
  ```

- Query (JSON response)
  ```bash
  curl -s -X POST http://127.0.0.1:8000/query \
    -H "Authorization: Bearer $RAG_API_TOKEN" \
    -H 'Content-Type: application/json' \
    -d '{"question":"What are the main themes?","sources":true}' | jq
  ```

- Query (streaming)
  ```bash
  curl -N -X POST http://127.0.0.1:8000/query \
    -H "Authorization: Bearer $RAG_API_TOKEN" \
    -H 'Content-Type: application/json' \
    -d '{"question":"Summarize the methodology","stream":true}'
  ```

- Upload a file and auto-index
  ```bash
  curl -s -X POST http://127.0.0.1:8000/documents/upload \
    -F 'file=@/path/to/my-notes.md' -F 'auto_index=true' | jq
  ```

### Notes

- The API uses the same configuration as the CLI (see `.env`). Ensure `OPENROUTER_API_KEY` is set.
- If no index is present, `/query` and `/chat` return HTTP 409 until you call `/index/build`.
- CORS is enabled for all origins by default for ease of local development.
- OpenAPI is auto-generated by FastAPI and available at `/openapi.json`.
