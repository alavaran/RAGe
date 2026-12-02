
import logging

from src.embedder import Embedder
from src.weaviate_store import WeaviateStore

logger = logging.getLogger(__name__)


class Retriever:

    def __init__(self, embedder: Embedder, store: WeaviateStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        logger.info("Searching for: %s", query)

        # Преобразуем пользовательский вопрос в embedding
        query_embedding = self.embedder.encode([query])[0]

        # Ищем наиболее близкие векторы в Weaviate
        results = self.store.search(
            query_vector=query_embedding,
            limit=top_k,
        )

        logger.info("Retrieved %d chunks", len(results))

        return results
