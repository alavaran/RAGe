
import logging

from src.embedder import Embedder
from src.weaviate_store import WeaviateStore
from src.retriever import Retriever


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def main():
    store = None

    try:
        print("Loading embedding model...")
        embedder = Embedder()

        print("Connecting to Weaviate...")
        store = WeaviateStore()

        retriever = Retriever(
            embedder=embedder,
            store=store,
        )

        print("\n========== SEMANTIC SEARCH ==========")
        print("Enter 'exit' to quit.")

        while True:
            query = input("\nEnter your question: ").strip()

            if query.lower() == "exit":
                break

            try:
                results = retriever.retrieve(
                    query=query,
                    top_k=5,
                )

                print("\n========== SEARCH RESULTS ==========")

                if not results:
                    print("No results found.")
                    continue

                for index, result in enumerate(results, start=1):
                    print(f"\n--- Result {index} ---")
                    print(f"Source: {result['source_name']}")
                    print(f"Chunk ID: {result['chunk_id']}")
                    print(f"Distance: {result['distance']:.4f}")
                    print(f"Text: {result['text'][:500]}")

            except ValueError as error:
                print(f"Invalid query: {error}")

    except Exception:
        logging.exception("Search pipeline failed")
        raise

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
