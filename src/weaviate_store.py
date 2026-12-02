
import logging
from uuid import uuid5, NAMESPACE_URL

import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery

logger = logging.getLogger(__name__)


class WeaviateStore:

    COLLECTION_NAME = "KnowledgeChunk"

    def __init__(self):
        self.client = weaviate.connect_to_local()

        if not self.client.is_ready():
            self.client.close()
            raise ConnectionError("Weaviate is not ready")

        logger.info("Connected to Weaviate successfully")

    def create_collection(self, reset: bool = False):
        """
        Create collection.
        If reset=True, delete the existing collection first.
        """
        exists = self.client.collections.exists(
            self.COLLECTION_NAME
        )

        if exists and reset:
            logger.warning("Deleting existing collection")
            self.client.collections.delete(
                self.COLLECTION_NAME
            )
            exists = False

        if exists:
            logger.info("Collection already exists")
            return

        self.client.collections.create(
            name=self.COLLECTION_NAME,
            vector_config=Configure.Vectors.self_provided(),
            properties=[
                Property(
                    name="document_id",
                    data_type=DataType.TEXT,
                ),
                Property(
                    name="source_name",
                    data_type=DataType.TEXT,
                ),
                Property(
                    name="chunk_id",
                    data_type=DataType.INT,
                ),
                Property(
                    name="text",
                    data_type=DataType.TEXT,
                ),
            ],
        )

        logger.info("Collection created: %s", self.COLLECTION_NAME)

    def insert_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ):
        """
        Insert chunks and their precomputed embeddings.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        collection = self.client.collections.get(
            self.COLLECTION_NAME
        )

        for chunk, embedding in zip(chunks, embeddings):
            object_id = uuid5(
                NAMESPACE_URL,
                f"{chunk['document_id']}:{chunk['chunk_id']}",
            )

            collection.data.insert(
                uuid=object_id,
                properties={
                    "document_id": chunk["document_id"],
                    "source_name": chunk["source_name"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["content"],
                },
                vector=embedding,
            )

        logger.info(
            "Successfully inserted %d chunks",
            len(chunks),
        )

    def get_count(self) -> int:
        """
        Return number of stored objects.
        """
        collection = self.client.collections.get(
            self.COLLECTION_NAME
        )

        result = collection.aggregate.over_all(
            total_count=True
        )

        return result.total_count

    def close(self):
        self.client.close()
        logger.info("Weaviate connection closed")


    def search(self, query_vector: list[float], limit: int = 5) -> list[dict]:
        collection = self.client.collections.get(self.COLLECTION_NAME)

        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=limit,
            return_metadata=MetadataQuery(distance=True),
            return_properties=[
                "document_id",
                "source_name",
                "chunk_id",
                "text",
            ],
        )

        results = []

        for obj in response.objects:
            results.append({
                "document_id": obj.properties["document_id"],
                "source_name": obj.properties["source_name"],
                "chunk_id": obj.properties["chunk_id"],
                "text": obj.properties["text"],
                "distance": obj.metadata.distance,
            })

        return results


    def get_sample(self, limit: int = 3):
        collection = self.client.collections.get(
            self.COLLECTION_NAME
        )

        result = collection.query.fetch_objects(
            limit=limit
        )

        return [
            obj.properties
            for obj in result.objects
        ]
    