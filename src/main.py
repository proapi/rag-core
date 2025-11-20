"""
Main CLI interface for the RAG system using Typer.
"""

import json
import logging
import time
from enum import Enum
from pathlib import Path
from typing import Optional, List

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from src.config import config
from src.indexer import RAGIndexer
from src.query_engine import QueryEngine
from src.document_loader import DocumentLoader
from src.index_status import status_tracker
from src.database import index_db

# Logger will be configured by setup_logging() in cli()
logger = logging.getLogger(__name__)

# Rich console for pretty output
console = Console()

# Create Typer app
app = typer.Typer(
    name="rag",
    help="RAG System - A Retrieval-Augmented Generation system using LlamaIndex. Index documents and query them using natural language.",
    add_completion=True,
    rich_markup_mode="rich",
)


class OutputFormat(str, Enum):
    """Output format options for various commands."""
    table = "table"
    json = "json"
    text = "text"


class VerbosityLevel(str, Enum):
    """Verbosity level for logging."""
    quiet = "quiet"
    normal = "normal"
    verbose = "verbose"


# Global state for verbosity
state = {"verbosity": VerbosityLevel.normal}


def version_callback(value: bool):
    """Print version and exit."""
    if value:
        console.print("RAG System version: [bold]1.0.0[/bold]")
        raise typer.Exit()


def set_verbosity(verbosity: VerbosityLevel):
    """Set logging verbosity level."""
    state["verbosity"] = verbosity

    if verbosity == VerbosityLevel.quiet:
        logging.getLogger().setLevel(logging.ERROR)
    elif verbosity == VerbosityLevel.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.INFO)


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-v",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-V",
        help="Enable verbose output with debug information.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress all non-error output.",
    ),
):
    """
    RAG System CLI - Index and query documents using AI.

    This tool allows you to build a searchable index of your documents
    and query them using natural language with AI-powered responses.
    """
    # Set verbosity based on flags
    if quiet:
        set_verbosity(VerbosityLevel.quiet)
    elif verbose:
        set_verbosity(VerbosityLevel.verbose)


@app.command()
def index(
    directory: Optional[Path] = typer.Option(
        None,
        "--directory",
        "-d",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
        help="Directory containing documents to index. Defaults to ./data",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Force rebuild of index even if it exists.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview files to be indexed without actually indexing.",
    ),
):
    """
    Index documents from a directory.

    Supports: PDF, DOCX, TXT, MD, PPTX files.

    Examples:
        $ rag index
        $ rag index -d /path/to/documents
        $ rag index --force  # Rebuild existing index
        $ rag index --dry-run  # Preview without indexing
    """
    start_time = time.time()

    try:
        # Validate configuration
        config.validate()

        target_dir = directory or config.DATA_DIR
        console.print(f"\n[bold blue]Indexing documents from:[/bold blue] {target_dir}")

        # Check for documents
        loader = DocumentLoader(data_dir=target_dir)
        file_count = loader.count_files()

        if file_count == 0:
            console.print(f"[bold red]Error:[/bold red] No supported documents found in {target_dir}")
            console.print("\n[bold]Supported file types:[/bold]")
            for ext in sorted(config.SUPPORTED_EXTENSIONS):
                console.print(f"  • {ext}")
            raise typer.Exit(code=1)

        console.print(f"[green]✓ Found {file_count} documents[/green]\n")

        if dry_run:
            console.print("[yellow]Dry run mode - listing files without indexing:[/yellow]\n")
            files = loader.list_files()
            for i, file_path in enumerate(files, 1):
                console.print(f"  {i}. {file_path.name} [dim]({file_path.suffix})[/dim]")
            console.print(f"\n[dim]Total: {len(files)} files[/dim]")
            return

        # Update status: Starting indexing
        status_tracker.start_indexing(force_rebuild=force)
        status_tracker.update_progress(
            total_files=file_count,
            files_processed=0,
            current_file="Initializing..."
        )

        # Create indexer and index documents
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Creating vector index...", total=None)

            indexer = RAGIndexer()

            # Update status: Processing
            status_tracker.update_progress(
                total_files=file_count,
                files_processed=0,
                current_file="Loading documents..."
            )

            index, operation_id = indexer.index_directory(
                directory=target_dir,
                force_rebuild=force,
                triggered_by="cli"
            )

            progress.update(task, completed=True)

        # Show stats
        stats = indexer.get_index_stats()
        num_documents = stats.get('num_documents', 0)
        duration = time.time() - start_time

        # Update status: Completed
        status_tracker.complete_indexing(
            num_documents=num_documents,
            duration_seconds=duration
        )

        console.print("\n[bold green]✓ Indexing completed successfully![/bold green]")
        console.print(f"Index Operation ID: [bold cyan]#{operation_id}[/bold cyan]")
        console.print(f"Documents indexed: [bold]{num_documents}[/bold]")
        console.print(f"Storage location: {stats.get('storage_dir', 'N/A')}")
        console.print(f"Duration: [bold]{duration:.2f}s[/bold]")
        if stats.get('last_indexed_at'):
            console.print(f"Last indexed: {stats['last_indexed_at']}")

    except ValueError as e:
        status_tracker.fail_indexing(f"Configuration error: {str(e)}")
        console.print(f"[bold red]Configuration Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)
    except Exception as e:
        status_tracker.fail_indexing(str(e))
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        logger.exception("Failed to index documents")
        raise typer.Exit(code=1)


@app.command()
def query(
    question: List[str] = typer.Argument(
        ...,
        help="The question to ask about your indexed documents.",
    ),
    sources: bool = typer.Option(
        False,
        "--sources",
        "-s",
        help="Show source documents used for the answer.",
    ),
    stream: bool = typer.Option(
        False,
        "--stream",
        help="Stream the response in real-time.",
    ),
    top_k: Optional[int] = typer.Option(
        None,
        "--top-k",
        "-k",
        min=1,
        max=20,
        help="Number of source documents to retrieve (1-20).",
    ),
):
    """
    Query indexed documents with a question.

    Ask natural language questions and get AI-powered answers
    based on your indexed documents.

    Examples:
        $ rag query "What is the main topic?"
        $ rag query "Summarize the key points" --sources
        $ rag query "Explain the methodology" --stream
    """
    try:
        # Validate configuration
        config.validate()

        # Join question words
        question_text = " ".join(question)

        console.print(f"\n[bold blue]Question:[/bold blue] {question_text}\n")

        # Create query engine
        query_engine = QueryEngine()

        if sources:
            # Query with sources
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task("Searching documents...", total=None)
                result = query_engine.query_with_sources(question_text)
                progress.update(task, completed=True)

            # Display answer
            console.print(Panel(
                Markdown(result['answer']),
                title="Answer",
                border_style="green"
            ))

            # Display sources
            if result['sources']:
                console.print("\n[bold]📚 Sources:[/bold]")
                for i, source in enumerate(result['sources'], 1):
                    console.print(f"\n{i}. [cyan]{source['metadata'].get('file_name', 'Unknown')}[/cyan]")
                    console.print(f"   Relevance Score: [yellow]{source['score']:.4f}[/yellow]")
                    console.print(f"   [dim]{source['text'][:200]}...[/dim]")

        elif stream:
            # Stream response
            console.print("[bold green]Answer:[/bold green] ", end="")
            for chunk in query_engine.stream_query(question_text):
                console.print(chunk, end='')
            console.print("\n")

        else:
            # Regular query
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task("Generating answer...", total=None)
                answer = query_engine.query(question_text)
                progress.update(task, completed=True)

            console.print(Panel(
                Markdown(answer),
                title="Answer",
                border_style="green"
            ))

    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        console.print("\n[yellow]💡 Tip:[/yellow] Run [bold]rag index[/bold] first to create an index.")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        logger.exception("Failed to process query")
        raise typer.Exit(code=1)


@app.command()
def chat():
    """
    Start an interactive chat session.

    Have a conversation with your documents using natural language.
    Type 'exit', 'quit', or 'q' to end the session.

    Example:
        $ rag chat
    """
    try:
        # Validate configuration
        config.validate()

        console.print("\n[bold green]💬 RAG Chat Session Started[/bold green]")
        console.print("[dim]Type 'exit', 'quit', or 'q' to end the session.[/dim]\n")

        query_engine = QueryEngine()

        while True:
            # Get user input
            question = console.input("[bold blue]You:[/bold blue] ").strip()

            if question.lower() in ['exit', 'quit', 'q']:
                console.print("\n[yellow]👋 Goodbye![/yellow]")
                break

            if not question:
                continue

            try:
                # Get answer with streaming
                console.print("\n[bold green]Assistant:[/bold green] ", end='')
                for chunk in query_engine.stream_query(question):
                    console.print(chunk, end='')
                console.print("\n")

            except Exception as e:
                console.print(f"\n[bold red]Error:[/bold red] {str(e)}\n")

    except ValueError as e:
        console.print(f"[bold red]Configuration Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        console.print("\n\n[yellow]Chat session ended.[/yellow]")
        raise typer.Exit(code=0)


@app.command()
def stats(
    output_format: OutputFormat = typer.Option(
        OutputFormat.table,
        "--format",
        "-f",
        help="Output format for statistics.",
    ),
):
    """
    Show statistics about the current index.

    Display information about indexed documents, storage,
    and configuration settings.

    Examples:
        $ rag stats
        $ rag stats --format json
        $ rag stats -f table
    """
    try:
        indexer = RAGIndexer()
        stats_data = indexer.get_index_stats()

        # Get latest index operation from database
        latest_op = index_db.get_latest_completed_operation()
        if latest_op:
            stats_data['latest_operation_id'] = latest_op['id']
            stats_data['operation_status'] = latest_op['status']
            stats_data['operation_triggered_by'] = latest_op['triggered_by']

        if output_format == OutputFormat.json:
            console.print(json.dumps(stats_data, indent=2))
        elif output_format == OutputFormat.table:
            console.print("\n[bold]📊 Index Statistics:[/bold]\n")

            table = Table(show_header=True, header_style="bold cyan")
            table.add_column("Property", style="dim")
            table.add_column("Value", style="green")

            for key, value in stats_data.items():
                table.add_row(key, str(value))

            console.print(table)
            console.print()
        else:  # text format
            console.print("\n[bold]Index Statistics:[/bold]\n")
            for key, value in stats_data.items():
                console.print(f"  {key}: {value}")
            console.print()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def reset(
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Skip confirmation prompt.",
    ),
):
    """
    Delete the existing index.

    This will remove all indexed data. You'll need to run
    'rag index' again to rebuild the index.

    Examples:
        $ rag reset  # With confirmation
        $ rag reset --force  # Skip confirmation
    """
    try:
        if not force:
            confirmed = typer.confirm("Are you sure you want to delete the index?")
            if not confirmed:
                console.print("[yellow]Reset cancelled.[/yellow]")
                raise typer.Exit(code=0)

        indexer = RAGIndexer()
        indexer.delete_index()
        console.print("[bold green]✓ Index deleted successfully![/bold green]")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command(name="config")
def config_command(
    output_format: OutputFormat = typer.Option(
        OutputFormat.text,
        "--format",
        "-f",
        help="Output format for configuration.",
    ),
):
    """
    Display current configuration settings.

    Show all configuration parameters including model settings,
    directories, and indexing parameters.

    Examples:
        $ rag config
        $ rag config --format json
    """
    try:
        settings = config.get_settings_dict()

        if output_format == OutputFormat.json:
            console.print(json.dumps(settings, indent=2, default=str))
        elif output_format == OutputFormat.table:
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Setting", style="dim")
            table.add_column("Value", style="cyan")

            for key, value in settings.items():
                table.add_row(key, str(value))

            console.print("\n")
            console.print(table)
            console.print()
        else:  # text format
            console.print(Panel(
                config.get_settings_summary(),
                title="⚙️  Configuration",
                border_style="blue"
            ))
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command(name="list")
def list_documents(
    output_format: OutputFormat = typer.Option(
        OutputFormat.table,
        "--format",
        "-f",
        help="Output format for document list.",
    ),
):
    """
    List all indexed documents with metadata.

    Display information about each document in the index
    including file names, types, and sizes.

    Examples:
        $ rag list
        $ rag list --format json
    """
    try:
        # Get indexed documents
        indexer = RAGIndexer()
        documents = indexer.list_documents()

        if not documents:
            console.print("[yellow]No documents found in index.[/yellow]")
            console.print("\n[dim]Run 'rag index' to index documents.[/dim]")
            return

        if output_format == OutputFormat.json:
            console.print(json.dumps(documents, indent=2, default=str))
        elif output_format == OutputFormat.table:
            console.print(f"\n[bold]📄 Indexed Documents ({len(documents)} total):[/bold]\n")

            table = Table(show_header=True, header_style="bold cyan")
            table.add_column("#", style="dim", width=4)
            table.add_column("File Name", style="green")
            table.add_column("Type", style="yellow", width=10)

            for i, doc in enumerate(documents, 1):
                file_name = doc.get('file_name', 'Unknown')
                file_type = doc.get('file_type', 'N/A')
                table.add_row(str(i), file_name, file_type)

            console.print(table)
            console.print()
        else:  # text format
            console.print(f"\n[bold]Indexed Documents ({len(documents)} total):[/bold]\n")
            for i, doc in enumerate(documents, 1):
                file_name = doc.get('file_name', 'Unknown')
                file_type = doc.get('file_type', 'N/A')
                console.print(f"  {i}. {file_name} [dim]({file_type})[/dim]")
            console.print()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command()
def validate():
    """
    Validate configuration and check dependencies.

    Run diagnostics to ensure the system is properly configured
    and all required dependencies are available.

    Example:
        $ rag validate
    """
    try:
        console.print("\n[bold]🔍 Running validation checks...[/bold]\n")

        issues = []

        # Check configuration
        try:
            config.validate()
            console.print("[green]✓[/green] Configuration is valid")
        except ValueError as e:
            console.print(f"[red]✗[/red] Configuration error: {e}")
            issues.append(f"Configuration: {e}")

        # Check data directory
        if config.DATA_DIR.exists():
            console.print(f"[green]✓[/green] Data directory exists: {config.DATA_DIR}")
        else:
            console.print(f"[yellow]⚠[/yellow] Data directory not found: {config.DATA_DIR}")
            issues.append(f"Data directory missing: {config.DATA_DIR}")

        # Check storage directory
        if config.STORAGE_DIR.exists():
            console.print(f"[green]✓[/green] Storage directory exists: {config.STORAGE_DIR}")
        else:
            console.print(f"[yellow]⚠[/yellow] Storage directory not found (will be created on first index)")

        # Check for documents
        try:
            loader = DocumentLoader(data_dir=config.DATA_DIR)
            file_count = loader.count_files()
            if file_count > 0:
                console.print(f"[green]✓[/green] Found {file_count} documents to index")
            else:
                console.print(f"[yellow]⚠[/yellow] No documents found in data directory")
                issues.append("No documents found")
        except Exception as e:
            console.print(f"[red]✗[/red] Error checking documents: {e}")
            issues.append(f"Document check failed: {e}")

        # Check index (without loading it - just check if files exist)
        try:
            indexer = RAGIndexer()
            # Check if index exists on disk without loading it
            index_file = indexer.storage_dir / "docstore.json"
            if index_file.exists():
                # Get timestamp without loading index
                last_indexed = indexer.get_last_indexed_timestamp()
                timestamp_info = f" (last indexed: {last_indexed})" if last_indexed else ""
                console.print(f"[green]✓[/green] Index exists{timestamp_info}")
            else:
                console.print(f"[yellow]⚠[/yellow] Index not found")
                issues.append("Index not created yet")
        except Exception as e:
            console.print(f"[yellow]⚠[/yellow] Index check: {e}")

        # Summary
        console.print()
        if not issues:
            console.print("[bold green]✓ All checks passed![/bold green]")
        else:
            console.print(f"[bold yellow]⚠ Found {len(issues)} issue(s):[/bold yellow]")
            for issue in issues:
                console.print(f"  • {issue}")
            console.print("\n[dim]Note: These are warnings, not blocking errors.[/dim]")
        console.print()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


def cli():
    """Entry point for the CLI application."""
    from src.logging_config import setup_logging
    setup_logging("cli")
    app()


if __name__ == '__main__':
    cli()
