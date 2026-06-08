
"""Neutral package entry for the narrative-safe RAG framework."""

from .config import Settings
from .main import create_pipeline, process_query
from .application.rag_agent import RAGAgent

__all__ = [
    "Settings",
    "RAGAgent",
    "create_pipeline",
    "process_query",
]
