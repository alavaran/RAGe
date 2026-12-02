# RAGe — Retrieval-Augmented Generation

A hands-on implementation of a Retrieval-Augmented Generation (RAG) system using Python and Weaviate.

The project explores the core components of a RAG pipeline: document loading, text chunking, embedding generation, vector storage, and semantic retrieval.

**Project status:** In development — document ingestion and semantic retrieval are implemented. LLM-based answer generation and the complete RAG pipeline are planned next.

## Overview

RAG combines information retrieval with Large Language Models (LLMs). Instead of relying exclusively on an LLM's internal knowledge, the system retrieves relevant information from an external knowledge base and uses it as context for generating answers.

The project is being built step by step to understand and implement each component independently.

## Current Features

- **Document Loading** — loads and preprocesses `.txt` documents from a local knowledge base.
- **Text Chunking** — splits documents into overlapping chunks while preserving source metadata.
- **Embeddings** — generates multilingual text embeddings using Sentence Transformers.
- **Vector Storage** — stores text chunks, metadata, and vectors in Weaviate.
- **Semantic Search** — retrieves the most relevant chunks using vector similarity.
- **Metadata Tracking** — keeps document names and chunk IDs for source identification.
- **Docker Integration** — runs Weaviate locally using Docker Compose.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Weaviate | Vector database |
| Sentence Transformers | Embedding generation |
| paraphrase-multilingual-MiniLM-L12-v2 | Embedding model |
| Docker Compose | Local Weaviate deployment |
| pytest | Testing |

## Architecture

The current ingestion and retrieval workflow:

```text
                  DOCUMENT INGESTION

Knowledge Base (.txt)
        |
        v
   Document Loader
        |
        v
    Text Chunking
        |
        v
  Embedding Model
        |
        v
   Vector Database
     (Weaviate)


                  RETRIEVAL

    User Query
        |
        v
  Embedding Model
        |
        v
   Vector Search
        |
        v
  Top-K Relevant Chunks
        |
        v
   Retrieved Context
```

## Project Structure

```text
RAGe/
│
├── knowledge_base/
│   ├── python_basics.txt
│   ├── machine_learning.txt
│   ├── neural_networks.txt
│   ├── transformers.txt
│   ├── llm_overview.txt
│   ├── embeddings.txt
│   ├── vector_databases.txt
│   └── rag_overview.txt
│
├── src/
│   ├── __init__.py
│   ├── loader.py
│   ├── chunking.py
│   ├── embedder.py
│   ├── weaviate_store.py
│   └── retriever.py
│
├── tests/
│
├── docker-compose.yml
├── main.py
├── search_demo.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12+ 
- Docker Desktop
- Git

### 1. Clone the repository

```bash
git clone https://github.com/alavaran/RAGe.git
cd RAGe
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start Weaviate

Make sure Docker Desktop is running.

```bash
docker compose up -d
```

Check that the container is running:

```bash
docker compose ps
```

Weaviate is available at:

- HTTP API: `http://localhost:8080`
- gRPC: `localhost:50051`

### 5. Index documents

Run the ingestion pipeline:

```bash
python main.py
```

The pipeline loads documents, creates chunks, generates embeddings, and stores the resulting vectors in Weaviate.

**Note:** The current ingestion script recreates the collection before indexing. Existing indexed data in that collection will be deleted when the pipeline runs.

The embedding model is downloaded automatically on its first run.

### 6. Run semantic search

```bash
python search_demo.py
```

Enter a question and the system will retrieve the five most relevant chunks from the knowledge base.

Type `exit` to stop the application.

### 7. Run tests

```bash
python -m pytest -v
```

## Embedding Model

The project uses:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Key characteristics:

- Supports multiple languages, including English and Russian.
- Produces 384-dimensional dense vectors.
- Runs locally using Sentence Transformers.
- Does not require an external embedding API.

Embeddings are generated outside Weaviate and uploaded together with the original text and metadata (Bring Your Own Vectors approach).

## Chunking Configuration

The current chunking strategy uses fixed-size character-based splitting.

| Parameter | Value |
|---|---:|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |

Overlap helps preserve context between neighboring chunks and reduces the chance of losing information at chunk boundaries.

## Roadmap

- [x] Document loading and preprocessing
- [x] Text chunking with overlap
- [x] Embedding generation
- [x] Local Weaviate deployment
- [x] Vector storage and metadata management
- [x] Semantic retrieval
- [ ] Retrieval quality evaluation
- [ ] LLM integration
- [ ] Context-aware answer generation
- [ ] Source attribution in generated answers
- [ ] Fallback for insufficient retrieval context
- [ ] Complete end-to-end RAG pipeline

## Learning Goals

This project is also an opportunity to explore:

- Vector embeddings and semantic similarity
- Vector databases and approximate nearest neighbor search
- Retrieval strategies and ranking
- Prompt engineering and context grounding
- Reliability and hallucination reduction in LLM applications

## Author

**[alavaran](https://github.com/alavaran)**

GitHub: https://github.com/alavaran/RAGe
