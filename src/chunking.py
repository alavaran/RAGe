
import logging
from pathlib import Path


logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Original document text.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters.

    Returns:
        List of text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if not text or not text.strip():
        return []

    chunks = []

    step = chunk_size - chunk_overlap

    for start in range(0, len(text), step):
        end = start + chunk_size

        chunk = text[start:end]

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

    return chunks


def chunk_documents(
    documents: list[dict[str, str]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    """
    Split documents into chunks and attach metadata.

    Each chunk contains:
        - document_id
        - source_name
        - chunk_id
        - content
    """
    all_chunks = []

    for document in documents:
        source_name = document["source"]
        content = document["content"]

        document_id = Path(source_name).stem

        text_chunks = chunk_text(
            text=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_id, chunk_content in enumerate(text_chunks):
            chunk_data = {
                "document_id": document_id,
                "source_name": source_name,
                "chunk_id": chunk_id,
                "content": chunk_content,
            }

            all_chunks.append(chunk_data)

        logger.info(
            "Document %s split into %d chunks",
            source_name,
            len(text_chunks),
        )

    logger.info(
        "Chunking completed. Total chunks: %d",
        len(all_chunks),
    )

    return all_chunks
