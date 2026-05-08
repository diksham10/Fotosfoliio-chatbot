# FotosFollio AI Chatbot

Production-ready RAG chatbot for FotosFollio photography platform.

## Features

✅ Async FastAPI endpoints  
✅ PostgreSQL + pgvector for vector similarity search  
✅ Token-based chunking with tiktoken  
✅ Parallel embedding with concurrency control  
✅ Content deduplication via hash  
✅ Idempotent embedder (safe to re-run)  
✅ Timeout & retry protection  
✅ Document grouping in RAG retrieval  
✅ Streamlit test UI  

## Quick Start

### 1. Prerequisites

- Docker
- Python 3.11+
- Ollama running locally

### 2. Install

```bash
# clone repo
cd fotosfolio-chat

# install dependencies
uv sync
uv run playwright install chromium

# pull ollama models
ollama pull llama3.2
ollama pull nomic-embed-text# Fotosfoliio-chatbot
