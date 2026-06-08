"""RAG actor for routing, retrieval, graph lookup, and draft generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..diagnostics import debug_log as _debug
from ..config import Settings
from ..generation.generator import GenerationResult, SpoilerFreeGenerator
from ..generation.router import LLMRouter, QueryPlan, RoutedQuery
from ..retrieval.reranker import SemanticReranker
from ..retrieval.evidence import EvidenceWeightEstimator, WeightedEvidence
from ..retrieval.retriever import HybridRetriever, RetrievedChunk
from ..retrieval.verifier import GraphVerifier


def _sigmoid_normalize(values: list[float]) -> list[float]:
    normalized = []
    for x in values:
        try:
            normalized.append(1.0 / (1.0 + math.exp(-x)))
        except OverflowError:
            normalized.append(0.0 if x < 0 else 1.0)
    return normalized


@dataclass(slots=True)
class RAGContext:
    """Candidate knowledge package produced by the RAG actor."""

    query: str
    user_level: int
    routed_query: RoutedQuery
    query_plan: QueryPlan
    search_target: str
    retrieved_chunks: list[RetrievedChunk]
    graph_data: dict[str, Any]
    graph_facts: list[str]
    weighted_evidences: list[WeightedEvidence]
    progress_upper_bound: int | None = None


class RAGAgent:
    """RAG actor responsible for candidate evidence and draft answers."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.router = LLMRouter(self.settings)
        self.retriever = HybridRetriever(self.settings)
        self.reranker = SemanticReranker(self.settings)
        self.verifier = GraphVerifier(self.settings)
        self.generator = SpoilerFreeGenerator(self.settings)
        self.evidence_weight_estimator = EvidenceWeightEstimator()

    def close(self) -> None:
        self.verifier.close()

    def process(
        self,
        query: str,
        user_level: int,
        query_plan: QueryPlan | None = None,
    ) -> GenerationResult:
        """Run routing, retrieval, graph lookup, evidence weighting, and generation."""
        rag_context = self.retrieve_context(query, user_level, query_plan=query_plan)
        return self.generate_answer(rag_context)

    def retrieve_context(
        self,
        query: str,
        user_level: int,
        query_plan: QueryPlan | None = None,
    ) -> RAGContext:
        """Route, retrieve, rerank, and query graph data."""
        routed = self.router.route(query)
        if query_plan is None:
            query_plan = self.router.plan_query(query, routed)

        fusion_search_target = f"{routed.keyword_query} {routed.hypothetical_answer}"
        if not fusion_search_target.strip():
            fusion_search_target = query

        retrieved = self.retriever.retrieve(fusion_search_target, user_level, routed)
        reranked = self.reranker.rerank(fusion_search_target, retrieved)

        cross_scores = [chunk.cross_score for chunk in reranked]
        normalized_cross_scores = _sigmoid_normalize(cross_scores)
        for chunk, normalized_cross in zip(reranked, normalized_cross_scores):
            chunk.final_score = self._blend_final_score(chunk, normalized_cross)

        reranked.sort(key=lambda chunk: chunk.final_score, reverse=True)
        top_chunks = [
            chunk
            for chunk in reranked[: query_plan.context_budget]
            if chunk.final_score > query_plan.relevance_keep_threshold
        ]

        graph_info = self.verifier.verify(routed.entities, user_level)
        graph_facts = self._format_graph_facts(graph_info)
        weighted_evidences = self._build_weighted_evidences(
            top_chunks,
            graph_info,
            routed,
            query_plan,
            user_level,
        )
        top_chunks = self._order_chunks_by_evidence_weight(top_chunks, weighted_evidences)

        return RAGContext(
            query=query,
            user_level=user_level,
            routed_query=routed,
            query_plan=query_plan,
            search_target=fusion_search_target,
            retrieved_chunks=top_chunks,
            graph_data=graph_info,
            graph_facts=graph_facts,
            weighted_evidences=weighted_evidences,
            progress_upper_bound=self.retriever.progress_upper_bound,
        )

    def generate_answer(self, rag_context: RAGContext) -> GenerationResult:
        """Generate an answer from the retrieved context."""
        answer = self.generator.generate(
            rag_context.query,
            rag_context.retrieved_chunks,
            rag_context.graph_data,
            rag_context.user_level,
            rag_context.query_plan,
            weighted_evidences=rag_context.weighted_evidences,
        )
        return GenerationResult(
            answer=answer,
            retrieved_chunks=rag_context.retrieved_chunks,
            graph_data=rag_context.graph_data,
            graph_facts=rag_context.graph_facts,
            weighted_evidences=rag_context.weighted_evidences,
        )

    def _blend_final_score(self, chunk: RetrievedChunk, normalized_cross: float) -> float:
        if not chunk.entity_signal_available:
            return normalized_cross
        return 0.7 * normalized_cross + 0.3 * chunk.entity_score

    def _build_weighted_evidences(
        self,
        chunks: list[RetrievedChunk],
        graph_info: dict[str, Any],
        routed_query: RoutedQuery,
        query_plan: QueryPlan,
        user_level: int,
    ) -> list[WeightedEvidence]:
        evidences = EvidenceWeightEstimator.from_vector_chunks(chunks)
        evidences.extend(EvidenceWeightEstimator.from_graph_data(graph_info))
        return self.evidence_weight_estimator.estimate(
            evidences,
            routed_query,
            query_plan,
            user_level,
        )

    @staticmethod
    def _order_chunks_by_evidence_weight(
        chunks: list[RetrievedChunk],
        weighted_evidences: list[WeightedEvidence],
    ) -> list[RetrievedChunk]:
        weight_by_chunk_id = {
            str(evidence.metadata.get("chunk_id")): evidence.weight
            for evidence in weighted_evidences
            if evidence.source_type == "vector" and evidence.metadata.get("chunk_id")
        }
        return sorted(
            chunks,
            key=lambda chunk: weight_by_chunk_id.get(chunk.chunk_id, 0.0),
            reverse=True,
        )

    @staticmethod
    def _format_graph_facts(graph_info: dict[str, Any]) -> list[str]:
        graph_facts: list[str] = []
        for entity, relations in graph_info.items():
            for relation in relations:
                end_str = "至今" if relation["end"] == 999 else str(relation["end"])
                graph_facts.append(
                    f"[第{relation['start']}-{end_str}章] "
                    f"{entity} {relation['rel']} {relation['target']} ({relation['desc']})"
                )
        return graph_facts
