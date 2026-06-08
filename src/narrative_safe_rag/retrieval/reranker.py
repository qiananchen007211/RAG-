"""SemanticReranker 交叉编码器。"""

from __future__ import annotations

from ..config import Settings
from ..infrastructure.llm_services import load_reranker
from .retriever import RetrievedChunk


class SemanticReranker:
    """语义重排序器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.reranker = load_reranker(self.settings.reranker_model_name)

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """对检索结果进行重排序。"""
        if not chunks:
            return []
        pairs = [[query, chunk.text] for chunk in chunks]
        scores = self.reranker.compute_score(pairs)
        if not isinstance(scores, list):
            scores = [float(scores)]
        for chunk, score in zip(chunks, scores):
            chunk.cross_score = float(score)
            chunk.score = float(score)
        return chunks
