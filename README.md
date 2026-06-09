# Caselaw Discovery — Legal RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for searching and analyzing U.S. court opinions. Built on 2,622 court opinion JSON files from the [Harvard Caselaw Access Project](https://case.law/).

## Features

- **Hybrid retrieval** — dense (FAISS + InLegalBERT) + sparse (BM25) with RRF fusion
- **Query expansion** — LLM-powered rewrite, legal ontology (Black's Law Dictionary), Westlaw boolean syntax (`/p /s /n AND OR NOT`)
- **Citation graph** — NetworkX DiGraph with BFS/DFS traversal, PageRank scoring, overruled case detection
- **Cross-encoder reranking** — ms-marco-MiniLM blended with PageRank + overruled penalty
- **LLM answer generation** — Groq (LLaMA 3.3) or Anthropic (Claude) with inline citations and confidence scores
- **REST API** — FastAPI with endpoints for search, query expansion, and citation graph traversal

## Architecture

```
data/                  ← Harvard Caselaw JSON files (not included)
src/
  ingestion/           ← parser → chunker → embedder → FAISS indexer
  retrieval/           ← dense, sparse, hybrid RRF fusion
  query/               ← LLM expander, ontology, boolean parser
  graph/               ← citation graph (NetworkX)
  reranker/            ← cross-encoder reranker
  generation/          ← LLM answer generation
  api/                 ← FastAPI app
run_ingestion.py       ← build the index
run_api.py             ← start the API server
```

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/dm15072000/Caselaw-discovery.git
cd Caselaw-discovery
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your API key:

```
LLM_BACKEND=groq
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 3. Add data

Download court opinion JSON files from [Harvard Caselaw Access Project](https://case.law/) and place them in:

```
data/1 (1)/json/
```

### 4. Build the index

```bash
python run_ingestion.py
```

This parses all JSON files, chunks text, generates embeddings, and builds the FAISS index + BM25 corpus. Output goes to `output/` and `index/`.

### 5. Start the API

```bash
python run_api.py
```

API is available at `http://127.0.0.1:8000`. Docs at `http://127.0.0.1:8000/docs`.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/search` | Hybrid search with reranking and LLM answer |
| `POST` | `/expand` | Expand a query using LLM + ontology |
| `GET` | `/graph/precedents/{citation}` | Get precedent chain for a case |
| `GET` | `/graph/case/{citation}` | Get citation graph for a case |
| `GET` | `/health` | Health check |

### Example search request

```json
POST /search
{
  "query": "fourth amendment unreasonable search and seizure",
  "top_k": 10
}
```

## Running Tests

```bash
pytest tests/
```

46 tests covering RRF fusion, boolean parser, proximity search, citation graph, and API endpoints.

## Configuration

All settings are controlled via `.env`. Key options:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_BACKEND` | `groq` | `groq` or `anthropic` |
| `EMBED_MODEL` | `law-ai/InLegalBERT` | Embedding model |
| `FINAL_TOP_K` | `10` | Number of results returned |
| `ENABLE_RERANKER` | `true` | Toggle cross-encoder reranking |
| `ENABLE_CITATION_GRAPH` | `true` | Toggle PageRank scoring |
| `PAGERANK_WEIGHT` | `0.3` | Weight of PageRank in final score |

See `.env.example` for the full list.

## Tech Stack

- **FastAPI** — REST API
- **FAISS** — vector similarity search
- **InLegalBERT** — legal domain embeddings
- **BM25** — sparse keyword retrieval
- **NetworkX** — citation graph
- **Groq / Anthropic** — LLM backends
- **Pydantic v2** — data models
