
import logging

from src.embedder import Embedder
from src.weaviate_store import WeaviateStore
from src.retriever import Retriever
from src.llm_client import LLMClient
from src.rag_pipeline import RAGPipeline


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

        llm_client = LLMClient()

        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=llm_client,
            top_k=5,
            max_distance=0.65,
        )

        print("\n========== RAG DEMO ==========")
        print("Enter a question or type 'exit'.")

        while True:
            question = input(
                "\nYour question: "
            ).strip()

            if question.lower() == "exit":
                break

            if not question:
                print("Please enter a question.")
                continue

            try:
                print("\nGenerating answer WITHOUT retrieval...")
                baseline_answer = (
                    pipeline.answer_without_retrieval(
                        question
                    )
                )

                print("\n========== WITHOUT RETRIEVAL ==========")
                print(baseline_answer)

                print("\nGenerating RAG answer...")
                result = pipeline.answer(question)

                print("\n========== WITH RAG ==========")
                print(result["answer"])

                print("\n========== SOURCES ==========")

                if result["sources"]:
                    for source in result["sources"]:
                        print(
                            f"- {source['source_id']} "
                            f"(distance: "
                            f"{source['distance']:.4f})"
                        )
                else:
                    print("No relevant sources found.")

                print(
                    "\nRetrieved chunks: "
                    f"{result['retrieved_count']}"
                )
                print(
                    "Chunks used: "
                    f"{result['used_count']}"
                )

            except Exception:
                logging.exception(
                    "Failed to process question"
                )
                print(
                    "An error occurred. "
                    "Check the logs above."
                )

    except Exception:
        logging.exception("RAG demo failed")
        raise

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
