
import logging

from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


class Embedder:
    MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self):
        logger.info("Loading embedding model: %s", self.MODEL_NAME)

        self.model = SentenceTransformer(self.MODEL_NAME)

        self.dimension = self.model.get_sentence_embedding_dimension()

        logger.info(
            "Embedding model loaded. Dimension: %s",
            self.dimension,
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        """
        Convert texts into normalized embedding vectors.
        """
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()
