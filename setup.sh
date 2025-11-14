#!/bin/bash

# RAG System - Quick Setup Script
# This script installs UV and sets up the project

set -e  # Exit on error

echo "================================"
echo "RAG System - Quick Setup"
echo "================================"
echo ""

# Check if UV is installed
if command -v uv &> /dev/null; then
    echo "✓ UV is already installed"
    uv --version
else
    echo "Installing UV..."
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Add UV to PATH for current session
    export PATH="$HOME/.cargo/bin:$PATH"

    echo "✓ UV installed successfully"
fi

echo ""
echo "Syncing dependencies..."
uv sync

echo ""
echo "✓ Dependencies installed successfully"
echo ""

# Check for .env file
if [ ! -f .env ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your OpenRouter API key!"
    echo ""
else
    echo "✓ .env file already exists"
fi

# Create data directory if it doesn't exist
if [ ! -d data ]; then
    echo "Creating data directory..."
    mkdir -p data
    echo "✓ Data directory created"
fi

echo ""
echo "================================"
echo "Setup Complete! 🎉"
echo "================================"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your OpenRouter API key"
echo "2. Add documents to the data/ folder"
echo "3. Run: uv run python -m src.main index"
echo "4. Run: uv run python -m src.main query 'your question'"
echo ""
echo "Or use the Makefile:"
echo "  make run-index  - Index documents"
echo "  make run-chat   - Start chat mode"
echo ""
