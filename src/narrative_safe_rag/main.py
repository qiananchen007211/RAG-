"""Unified entrypoint for the narrative-safe RAG pipeline."""

from __future__ import annotations

from .application.cli import NarrativeCLI
from .application.rag_agent import RAGAgent
from .config import Settings
from .generation.generator import GenerationResult


def create_pipeline(settings: Settings | None = None) -> RAGAgent:
    """Create the RAG pipeline."""
    return RAGAgent(settings or Settings())


def process_query(
    query: str,
    user_level: int,
    rag_agent: RAGAgent,
) -> GenerationResult:
    """Process a user query with the RAG pipeline."""
    return rag_agent.process(query, user_level)


def main() -> None:
    """Start the CLI."""
    NarrativeCLI().run()


if __name__ == "__main__":
    main()
