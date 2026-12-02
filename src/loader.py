
from pathlib import Path
import logging


logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Clean document text:
    - normalize line endings
    - remove extra spaces
    - remove empty lines
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []

    for line in text.split("\n"):
        line = " ".join(line.split())

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def load_documents(
    knowledge_base_path: str | Path = "knowledge_base",
) -> list[dict[str, str]]:
    """
    Load and clean all TXT documents from the knowledge base.

    Returns:
        A list of dictionaries containing:
        - source: original file name
        - content: cleaned document text
    """
    knowledge_base_path = Path(knowledge_base_path)

    if not knowledge_base_path.exists():
        logger.error(
            "Knowledge base directory does not exist: %s",
            knowledge_base_path,
        )
        return []

    if not knowledge_base_path.is_dir():
        logger.error(
            "Knowledge base path is not a directory: %s",
            knowledge_base_path,
        )
        return []

    documents = []

    for file_path in sorted(knowledge_base_path.glob("*.txt")):
        try:
            raw_text = file_path.read_text(encoding="utf-8")
            content = clean_text(raw_text)

            if not content:
                logger.warning(
                    "Skipping empty document: %s",
                    file_path.name,
                )
                continue

            documents.append(
                {
                    "source": file_path.name,
                    "content": content,
                }
            )

            logger.info(
                "Loaded document: %s (%d characters)",
                file_path.name,
                len(content),
            )

        except (OSError, UnicodeError) as error:
            logger.error(
                "Failed to read document %s: %s",
                file_path.name,
                error,
            )
            continue

    logger.info(
        "Document loading completed. Loaded: %d",
        len(documents),
    )

    return documents
