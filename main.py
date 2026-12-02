
import logging

from src.loader import load_documents
from src.chunking import chunk_documents
from src.embedder import Embedder
from src.weaviate_store import WeaviateStore


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def main():
    store = None

    try:
        # Step 1: Load documents
        documents = load_documents()

        if not documents:
            print("No documents found. Exiting.")
            return

        print(f"\nDocuments loaded: {len(documents)}")

        # Step 2: Chunk documents
        chunks = chunk_documents(
            documents=documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        print(f"Total chunks: {len(chunks)}")

        if not chunks:
            print("No chunks generated. Exiting.")
            return

        # Step 3: Generate embeddings
        embedder = Embedder()

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        embeddings = embedder.encode(texts)

        print(f"Embeddings generated: {len(embeddings)}")
        print(f"Vector dimension: {embedder.dimension}")

        # Step 4: Connect to Weaviate
        store = WeaviateStore()

        # Step 5: Create/reset collection
        store.create_collection(reset=True)

        # Step 6: Upload chunks and embeddings
        store.insert_chunks(
            chunks=chunks,
            embeddings=embeddings,
        )

        # Step 7: Verify database
        stored_count = store.get_count()

        print("\n========== WEAVIATE RESULTS ==========")
        print(f"Documents: {len(documents)}")
        print(f"Chunks generated: {len(chunks)}")
        print(f"Embeddings generated: {len(embeddings)}")
        print(f"Objects in Weaviate: {stored_count}")

        if stored_count == len(chunks):
            print("\nSUCCESS: All chunks stored successfully!")
        else:
            print("\nWARNING: Stored count does not match chunk count!")

        print("\n========== STORED OBJECTS ==========")

        for obj in store.get_sample():
            print(f"\nSource: {obj['source_name']}")
            print(f"Document ID: {obj['document_id']}")
            print(f"Chunk ID: {obj['chunk_id']}")
            print(f"Text: {obj['text'][:150]}...")

    except Exception:
        logging.exception("RAG ingestion pipeline failed")
        raise

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
