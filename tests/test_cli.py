"""
Tests for the Typer CLI interface.
"""

import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from typer.testing import CliRunner

from src.main import app


# Create a test runner
runner = CliRunner()


class TestCLIBasics:
    """Test basic CLI functionality."""

    def test_help_command(self):
        """Test that help command works."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "RAG System" in result.stdout
        assert "index" in result.stdout
        assert "query" in result.stdout
        assert "chat" in result.stdout

    def test_version_command(self):
        """Test that version flag works."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "1.0.0" in result.stdout

    def test_command_list(self):
        """Test that all expected commands are listed."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0

        expected_commands = [
            "index", "query", "chat", "stats",
            "reset", "config", "list", "validate"
        ]
        for cmd in expected_commands:
            assert cmd in result.stdout


class TestConfigCommand:
    """Test config command functionality."""

    @patch('src.main.config')
    def test_config_text_format(self, mock_config):
        """Test config command with text output."""
        mock_config.get_settings_summary.return_value = "Test Config"
        mock_config.get_settings_dict.return_value = {"TEST": "value"}

        result = runner.invoke(app, ["config"])
        assert result.exit_code == 0
        assert "Configuration" in result.stdout or "Test Config" in result.stdout

    @patch('src.main.config')
    def test_config_json_format(self, mock_config):
        """Test config command with JSON output."""
        test_config = {
            "LLM_MODEL": "test-model",
            "EMBEDDING_MODEL": "test-embedding",
            "STORAGE_DIR": "/test/storage",
        }
        mock_config.get_settings_dict.return_value = test_config

        result = runner.invoke(app, ["config", "--format", "json"])
        assert result.exit_code == 0

        # Verify JSON output
        output_data = json.loads(result.stdout.strip())
        assert output_data["LLM_MODEL"] == "test-model"

    @patch('src.main.config')
    def test_config_table_format(self, mock_config):
        """Test config command with table output."""
        test_config = {
            "LLM_MODEL": "test-model",
            "STORAGE_DIR": "/test/storage",
        }
        mock_config.get_settings_dict.return_value = test_config

        result = runner.invoke(app, ["config", "--format", "table"])
        assert result.exit_code == 0


class TestValidateCommand:
    """Test validate command functionality."""

    @patch('src.main.Path')
    @patch('src.main.DocumentLoader')
    @patch('src.main.RAGIndexer')
    @patch('src.main.config')
    def test_validate_success(self, mock_config, mock_indexer, mock_loader, mock_path_class):
        """Test validate command with successful validation."""
        # Setup mocks
        mock_config.validate.return_value = True

        # Create mock paths
        mock_data_dir = MagicMock()
        mock_data_dir.exists.return_value = True
        mock_data_dir.__str__ = Mock(return_value="/test/data")
        mock_config.DATA_DIR = mock_data_dir

        mock_storage_dir = MagicMock()
        mock_storage_dir.exists.return_value = True
        mock_storage_dir.__str__ = Mock(return_value="/test/storage")
        mock_config.STORAGE_DIR = mock_storage_dir

        mock_loader_instance = Mock()
        mock_loader_instance.count_files.return_value = 5
        mock_loader.return_value = mock_loader_instance

        mock_indexer_instance = Mock()
        mock_indexer_instance.get_index_stats.return_value = {"num_documents": 5}
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 0
        assert "Running validation checks" in result.stdout

    @patch('src.main.config')
    def test_validate_missing_config(self, mock_config):
        """Test validate command with missing configuration."""
        mock_config.validate.side_effect = ValueError("API key missing")

        result = runner.invoke(app, ["validate"])
        # Should still complete but show warnings
        assert "Configuration error" in result.stdout or "API key missing" in result.stdout


class TestIndexCommand:
    """Test index command functionality."""

    def test_index_help(self):
        """Test index command help."""
        result = runner.invoke(app, ["index", "--help"])
        assert result.exit_code == 0
        assert "Index documents" in result.stdout
        assert "--directory" in result.stdout
        assert "--force" in result.stdout
        assert "--dry-run" in result.stdout

    @patch('src.main.RAGIndexer')
    @patch('src.main.DocumentLoader')
    @patch('src.main.config')
    def test_index_dry_run(self, mock_config, mock_loader, mock_indexer):
        """Test index command with dry-run flag."""
        mock_config.validate.return_value = True
        mock_config.DATA_DIR = Path("/test/data")
        mock_config.SUPPORTED_EXTENSIONS = {".txt", ".pdf"}

        mock_loader_instance = Mock()
        mock_loader_instance.count_files.return_value = 3
        mock_loader_instance.list_files.return_value = [
            Path("/test/file1.txt"),
            Path("/test/file2.pdf"),
        ]
        mock_loader.return_value = mock_loader_instance

        result = runner.invoke(app, ["index", "--dry-run"])
        assert result.exit_code == 0
        assert "Dry run mode" in result.stdout
        assert "file1.txt" in result.stdout

    @patch('src.main.DocumentLoader')
    @patch('src.main.config')
    def test_index_no_documents(self, mock_config, mock_loader):
        """Test index command with no documents found."""
        mock_config.validate.return_value = True
        mock_config.DATA_DIR = Path("/test/data")
        mock_config.SUPPORTED_EXTENSIONS = {".txt"}

        mock_loader_instance = Mock()
        mock_loader_instance.count_files.return_value = 0
        mock_loader.return_value = mock_loader_instance

        result = runner.invoke(app, ["index"])
        assert result.exit_code == 1
        assert "No supported documents found" in result.stdout


class TestQueryCommand:
    """Test query command functionality."""

    def test_query_help(self):
        """Test query command help."""
        result = runner.invoke(app, ["query", "--help"])
        assert result.exit_code == 0
        assert "Query indexed documents" in result.stdout
        assert "--sources" in result.stdout
        assert "--stream" in result.stdout

    @patch('src.main.QueryEngine')
    @patch('src.main.config')
    def test_query_basic(self, mock_config, mock_query_engine):
        """Test basic query command."""
        mock_config.validate.return_value = True

        mock_engine_instance = Mock()
        mock_engine_instance.query.return_value = "Test answer"
        mock_query_engine.return_value = mock_engine_instance

        result = runner.invoke(app, ["query", "What", "is", "this?"])
        assert result.exit_code == 0
        assert "Question:" in result.stdout

    @patch('src.main.QueryEngine')
    @patch('src.main.config')
    def test_query_with_sources(self, mock_config, mock_query_engine):
        """Test query command with sources flag."""
        mock_config.validate.return_value = True

        mock_engine_instance = Mock()
        mock_engine_instance.query_with_sources.return_value = {
            "answer": "Test answer",
            "sources": [
                {
                    "metadata": {"file_name": "test.txt"},
                    "score": 0.95,
                    "text": "Test source text"
                }
            ]
        }
        mock_query_engine.return_value = mock_engine_instance

        result = runner.invoke(app, ["query", "test", "question", "--sources"])
        assert result.exit_code == 0


class TestStatsCommand:
    """Test stats command functionality."""

    @patch('src.main.RAGIndexer')
    def test_stats_table_format(self, mock_indexer):
        """Test stats command with table format."""
        mock_indexer_instance = Mock()
        mock_indexer_instance.get_index_stats.return_value = {
            "status": "Active",
            "num_documents": 10,
            "storage_dir": "/test/storage"
        }
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["stats"])
        assert result.exit_code == 0
        assert "Index Statistics" in result.stdout

    @patch('src.main.RAGIndexer')
    def test_stats_json_format(self, mock_indexer):
        """Test stats command with JSON format."""
        test_stats = {
            "status": "Active",
            "num_documents": 10,
        }
        mock_indexer_instance = Mock()
        mock_indexer_instance.get_index_stats.return_value = test_stats
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["stats", "--format", "json"])
        assert result.exit_code == 0

        output_data = json.loads(result.stdout.strip())
        assert output_data["num_documents"] == 10


class TestListCommand:
    """Test list command functionality."""

    @patch('src.main.RAGIndexer')
    def test_list_documents(self, mock_indexer):
        """Test list command with documents."""
        mock_indexer_instance = Mock()
        mock_indexer_instance.list_documents.return_value = [
            {"file_name": "doc1.txt", "file_type": ".txt"},
            {"file_name": "doc2.pdf", "file_type": ".pdf"},
        ]
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "doc1.txt" in result.stdout
        assert "doc2.pdf" in result.stdout

    @patch('src.main.RAGIndexer')
    def test_list_no_documents(self, mock_indexer):
        """Test list command with no documents."""
        mock_indexer_instance = Mock()
        mock_indexer_instance.list_documents.return_value = []
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "No documents found" in result.stdout

    @patch('src.main.RAGIndexer')
    def test_list_json_format(self, mock_indexer):
        """Test list command with JSON format."""
        test_docs = [
            {"file_name": "test.txt", "file_type": ".txt"},
        ]
        mock_indexer_instance = Mock()
        mock_indexer_instance.list_documents.return_value = test_docs
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["list", "--format", "json"])
        assert result.exit_code == 0

        output_data = json.loads(result.stdout.strip())
        assert len(output_data) == 1
        assert output_data[0]["file_name"] == "test.txt"


class TestResetCommand:
    """Test reset command functionality."""

    @patch('src.main.RAGIndexer')
    def test_reset_with_force(self, mock_indexer):
        """Test reset command with force flag."""
        mock_indexer_instance = Mock()
        mock_indexer_instance.delete_index.return_value = None
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["reset", "--force"])
        assert result.exit_code == 0
        assert "deleted successfully" in result.stdout

    @patch('src.main.RAGIndexer')
    def test_reset_with_confirmation_yes(self, mock_indexer):
        """Test reset command with yes confirmation."""
        mock_indexer_instance = Mock()
        mock_indexer_instance.delete_index.return_value = None
        mock_indexer.return_value = mock_indexer_instance

        result = runner.invoke(app, ["reset"], input="y\n")
        assert result.exit_code == 0

    def test_reset_with_confirmation_no(self):
        """Test reset command with no confirmation."""
        result = runner.invoke(app, ["reset"], input="n\n")
        # Typer exits with code 1 when user aborts
        assert "Aborted" in result.stdout or result.exit_code == 1


class TestVerbosityFlags:
    """Test verbose and quiet flags."""

    def test_verbose_flag(self):
        """Test verbose flag."""
        result = runner.invoke(app, ["--verbose", "--help"])
        assert result.exit_code == 0

    def test_quiet_flag(self):
        """Test quiet flag."""
        result = runner.invoke(app, ["--quiet", "--help"])
        assert result.exit_code == 0

    @patch('src.main.config')
    def test_verbose_with_command(self, mock_config):
        """Test verbose flag with a command."""
        mock_config.get_settings_summary.return_value = "Test"
        mock_config.get_settings_dict.return_value = {"test": "value"}

        result = runner.invoke(app, ["--verbose", "config"])
        assert result.exit_code == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
