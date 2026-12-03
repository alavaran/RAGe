# RAGe — Retrieval-Augmented Generation System

A learning project implementing an end-to-end Retrieval-Augmented Generation (RAG) pipeline using Python, Sentence Transformers, Weaviate, and an OpenAI-compatible LLM API.

The system loads documents, splits them into chunks, generates embeddings, stores vectors in Weaviate, retrieves relevant context, and generates answers grounded in the retrieved documents.

When the knowledge base does not contain sufficient information, the system returns a fallback instead of generating an unsupported answer.

## Features

- Document loading and text preprocessing
- Configurable text chunking with overlap
- Local multilingual text embeddings
- Vector storage and semantic search with Weaviate
- Retrieval of top-K relevant chunks
- Distance-based relevance filtering
- LLM answer generation using retrieved context
- Source attribution with document names and chunk IDs
- Fallback for insufficient retrieval results
- CLI demos for indexing, semantic search, and question answering

## Architecture

```text
Knowledge Base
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
Weaviate Vector Database
      |
      v
User Question
      |
      v
Query Embedding
      |
      v
Semantic Retrieval
      |
      v
Relevance Filtering
      |
      v
Retrieved Context
      |
      v
LLM Generation
      |
      v
Answer + Sources
```

## Tech Stack

- Python
- Sentence Transformers
- `paraphrase-multilingual-MiniLM-L12-v2`
- Weaviate
- Docker Compose
- OpenAI-compatible LLM API
- Pydantic / logging / pytest (where used in the project)

## Project Structure

```text
RAGe/
├── knowledge_base/       # Source text documents
├── src/
│   ├── loader.py         # Document loading and cleaning
│   ├── chunking.py       # Text chunking
│   ├── embedder.py       # Embedding generation
│   ├── weaviate_store.py # Vector database operations
│   ├── retriever.py      # Semantic retrieval
│   ├── llm_client.py     # LLM API client
│   ├── prompts.py        # RAG prompts
│   └── rag_pipeline.py   # End-to-end RAG pipeline
├── tests/                # Tests and evaluation questions
├── docs/                 # Evaluation notes
├── docker-compose.yml
├── requirements.txt
├── main.py               # Document indexing
├── search_demo.py        # Semantic search demo
└── rag_demo.py           # RAG question-answering demo
```

## Requirements

- Python 3.10+
- Docker Desktop with Docker Compose
- An API key for an OpenAI-compatible LLM provider

## Installation

Clone the repository:

```bash
git clone https://github.com/alavaran/RAGe.git
cd RAGe
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables:

```bash
copy .env.example .env
```

Fill in the values required by the LLM client in `.env`.

Do not commit `.env` or expose API keys.

## 1. Start Weaviate

Start the local vector database:

```bash
docker compose up -d
```

Check the container:

```bash
docker compose ps
```

Weaviate HTTP API is available at:

```text
http://localhost:8080
```

To stop Weaviate:

```bash
docker compose down
```

To stop Weaviate and remove its persistent data volume:

```bash
docker compose down -v
```

**Warning:** Removing the volume deletes the stored vector database data.

## 2. Prepare the Knowledge Base

Place plain-text `.txt` documents into:

```text
knowledge_base/
```

The loader reads documents from this directory and prepares their text for indexing.

You can add your own documents, provided they are in a supported text format.

## 3. Index Documents

Run:

```bash
python main.py
```

The indexing pipeline:

1. Loads documents from `knowledge_base/`.
2. Cleans and preprocesses text.
3. Splits documents into overlapping chunks.
4. Generates embeddings for each chunk.
5. Creates or resets the Weaviate collection.
6. Stores chunks, metadata, and vectors in Weaviate.
7. Reports the number of indexed chunks.

**Important:** The current indexing script recreates the collection when `reset=True` is used. Running it again can replace the existing collection contents.

## 4. Run Semantic Search

Run:

```bash
python search_demo.py
```

Enter a question to retrieve the most semantically relevant chunks from Weaviate.

The search output includes:

- Source document
- Chunk ID
- Vector distance
- Retrieved text

Type `exit` to stop.

## 5. Ask Questions with RAG

Run:

```bash
python rag_demo.py
```

The demo compares an answer generated without retrieval against an answer generated using retrieved knowledge-base context.

The RAG pipeline:

1. Converts the question into an embedding.
2. Retrieves the top-K chunks from Weaviate.
3. Filters chunks using a relevance-distance threshold.
4. Builds a context from the selected chunks.
5. Sends the question and context to the LLM.
6. Returns the generated answer and its sources.
7. Returns a fallback when sufficient context is unavailable.

## Demo Questions

The following questions can be used to demonstrate the system.

| Question | Expected knowledge source |
|---|---|
| What is an embedding and how does it represent text? | `embeddings.txt` |
| How does RAG work? | `rag_overview.txt` |
| What is a vector database and why is it used in RAG? | `vector_databases.txt`, `rag_overview.txt` |
| What is cosine similarity? | `embeddings.txt` |
| What is the difference between machine learning and deep learning? | `machine_learning.txt`, `neural_networks.txt` |
| What is the capital of Mars? | No sufficient source expected |

## Understanding Sources

Each source is displayed in the following format:

```text
[source_name#chunk_id]
```

For example:

```text
[embeddings.txt#1]
```

This means that the answer used chunk `1` from `embeddings.txt`.

The demo also displays retrieval information:

- **Distance** — vector distance between the question and a retrieved chunk. Lower values indicate closer vectors.
- **Retrieved count** — number of chunks returned by vector search.
- **Used count** — number of chunks that passed the relevance filter and were included in the LLM context.
- **Sources** — documents and chunk IDs used to construct the answer.

Vector distance is not a probability or a direct measure of factual correctness.

## Handling Insufficient Context

The pipeline uses a distance-based relevance threshold.

If no retrieved chunks pass the threshold, the system returns a fallback message:

```text
В базе знаний не найдено достаточно
релевантной информации для ответа.
```

In this case, no sources are returned and the LLM is not asked to generate an answer from an empty context.

The threshold is a heuristic. Semantically similar chunks do not necessarily contain enough information to answer a question.

## Current Retrieval Configuration

| Parameter | Value |
|---|---:|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Top-K | 5 |
| Maximum distance | 0.65 |
| Embedding model | paraphrase-multilingual-MiniLM-L12-v2 |

These values are initial experimental settings, not universally optimal parameters.

## Testing

Run the test suite:

```bash
python -m pytest -v
```

Retrieval evaluation questions and qualitative observations are documented in `docs/retrieval_evaluation.md`.

## Limitations

- Retrieval quality depends on the coverage and quality of the knowledge base.
- Distance-based filtering cannot guarantee that a chunk contains the answer.
- The current system does not use a dedicated reranker.
- The relevance threshold is heuristic and requires further evaluation.
- The pipeline is designed as a learning project rather than a production-ready service.

## Future Improvements

- Retrieval metrics such as Recall@K, Precision@K and MRR
- Reranking retrieved chunks
- Better document parsing and chunking strategies
- LLM-based context relevance evaluation
- FastAPI endpoint for question answering
- Automated evaluation of answer faithfulness and relevance

## License

This project is intended for educational and portfolio purposes.
