# Kuro — local AI assistant with RAG

Kuro is a terminal AI assistant that runs fully on your machine. It talks to a local
[Ollama](https://ollama.com) model (or any OpenAI-compatible API), keeps every conversation
in SQLite, and can answer questions over your own PDF and DOCX files through a
Retrieval-Augmented Generation (RAG) pipeline.

Status: pet project, version 0.4. Core logic is covered by 61 pytest tests.

## Features

- Pluggable LLM providers: Ollama by default, OpenAI-compatible servers (OpenAI, LM Studio, vLLM) as an alternative.
- Streaming Markdown output in the terminal (Rich).
- Persistent chat sessions in SQLite with auto-generated titles, listing and resuming.
- Configurable context window (`MAX_HISTORY`) that limits what is sent to the model, while the full history stays on disk.
- RAG over local documents: index PDF and DOCX files, retrieve the most relevant chunks, and inject them into the prompt.
- Graceful degradation: if Ollama, the API endpoint, the configured model or the retrieval layer is unavailable, Kuro reports a readable error and keeps working without context.
- Rotating file logs, automatic cleanup of empty sessions.

## How RAG works

```
/index file.pdf
   │
   ├─ loaders.py        PDF (PyMuPDF) and DOCX (python-docx) → plain text
   ├─ hashing.py        content hash → duplicate documents are rejected
   ├─ chunking.py       chunks of CHUNK_SIZE chars with CHUNK_OVERLAP, split on natural boundaries
   ├─ embeddings/       Ollama embedding provider (nomic-embed-text by default), batched
   └─ storage/sqlite.py documents, chunks and embeddings persisted; indexing is validated and rolled back on failure

user question
   │
   ├─ embeddings/       question → vector
   ├─ similarity.py     cosine similarity against stored chunk vectors
   ├─ search.py         Top-K (RAG_TOP_K) above RAG_MIN_SIMILARITY, capped at RAG_MAX_CONTEXT_CHARS
   ├─ context.py        retrieved chunks assembled into a context block
   └─ messages.py       context + history + system prompt → LLM request
```

`/sources` shows which document chunks were used for the last answer.

## Requirements

- Python 3.11+
- Ollama with a chat model and an embedding model, or an OpenAI-compatible API

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

For Ollama:

```bash
ollama serve
ollama pull gemma3
ollama pull nomic-embed-text
```

## Run

```bash
python backend/main.py
```

## Commands

| Command | Action |
|---|---|
| `/help` | Show commands |
| `/new` | Start a new persistent chat |
| `/sessions` | List saved chats |
| `/resume` | Resume a chat by number or ID |
| `/history` | Show the current chat history |
| `/clear` | Clear the current chat, keep its ID |
| `/model` | Pick a model offered by the active provider |
| `/index <path>` | Index a PDF or DOCX file for retrieval |
| `/documents` | List indexed documents |
| `/remove <id>` | Remove a document and its chunks |
| `/sources` | Show the chunks used for the last answer |
| `Ctrl+C` | Exit |

## Configuration

All settings live in `.env` (see `.env.example`). The main ones:

```env
LLM_PROVIDER=ollama          # or openai
LLM_MODEL=gemma3
MAX_HISTORY=20
DATABASE_PATH=data/kuro.db

EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RAG_TOP_K=5
RAG_MIN_SIMILARITY=0.35
RAG_MAX_CONTEXT_CHARS=6000
```

OpenAI-compatible mode:

```env
LLM_PROVIDER=openai
LLM_MODEL=your-model-name
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your-key
```

Leave `OPENAI_API_KEY` empty for a local server without authentication.

## Architecture

```text
backend/
├── chat/        session state and context policy
├── commands/    terminal command handler
├── config/      settings loaded from .env
├── llm/         provider contract and implementations (ollama, openai_compatible)
├── prompts/     system prompts
├── rag/         loaders, chunking, embeddings, similarity, search, context, indexer, runtime
├── storage/     SQLite repository for sessions, documents, chunks and embeddings
├── ui/          Rich terminal rendering
└── utils/       logging
```

## Tests

```bash
pytest -q
```

Tests cover chunking, document loaders, the indexer, embedding providers, cosine similarity,
vector search, RAG context assembly, RAG runtime fallbacks, sessions, storage and commands.
Providers and storage are replaced with fakes from `tests/fakes.py`, so the suite runs without Ollama.

## Stack

Python 3.11, httpx, Pydantic, Rich, PyMuPDF, python-docx, SQLite, pytest.
