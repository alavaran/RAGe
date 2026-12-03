
import logging

from src.retriever import Retriever
from src.llm_client import LLMClient
from src.prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm_client: LLMClient,
        top_k: int = 5,
        max_distance: float = 0.65,
    ):
        self.retriever = retriever
        self.llm_client = llm_client
        self.top_k = top_k
        self.max_distance = max_distance

    def _build_context(
        self,
        chunks: list[dict],
    ) -> tuple[str, list[dict]]:
        context_parts = []
        sources = []

        for chunk in chunks:
            source_name = chunk["source_name"]
            chunk_id = chunk["chunk_id"]
            distance = chunk["distance"]

            source_id = f"{source_name}#{chunk_id}"

            context_parts.append(
                f"[SOURCE: {source_id}]\n"
                f"{chunk['text']}"
            )

            sources.append({
                "source_id": source_id,
                "source_name": source_name,
                "chunk_id": chunk_id,
                "distance": distance,
            })

        context = "\n\n---\n\n".join(context_parts)

        return context, sources

    def answer(self, question: str) -> dict:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        question = question.strip()

        logger.info("Starting RAG pipeline")

        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=self.top_k,
        )

        relevant_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk["distance"] <= self.max_distance
        ]

        if not relevant_chunks:
            logger.info(
                "No chunks passed relevance threshold"
            )

            return {
                "answer": (
                    "В базе знаний не найдено достаточно "
                    "релевантной информации для ответа."
                ),
                "sources": [],
                "retrieved_count": len(retrieved_chunks),
                "used_count": 0,
            }

        context, sources = self._build_context(
            relevant_chunks
        )

        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )

        answer = self.llm_client.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        logger.info(
            "RAG answer generated using %d chunks",
            len(relevant_chunks),
        )

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(retrieved_chunks),
            "used_count": len(relevant_chunks),
        }

    def answer_without_retrieval(
        self,
        question: str,
    ) -> str:
        """
        Generates a baseline answer without retrieved
        knowledge base context.
        """

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        return self.llm_client.generate(
            system_prompt=(
                "You are a helpful assistant. "
                "Answer the user's question using your "
                "general knowledge. Be clear and factual."
            ),
            user_prompt=question.strip(),
        )
