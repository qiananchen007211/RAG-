"""Unified weighted evidence representation for hybrid RAG."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..domain.common import check_spoiler_markers
from ..generation.router import QueryPlan, RoutedQuery
from .retriever import RetrievedChunk


@dataclass(slots=True)
class WeightedEvidence:
    """A vector chunk or graph fact with a normalized importance weight."""

    evidence_id: str
    source_type: str
    text: str
    weight: float = 0.0
    raw_score: float = 0.0
    relevance_score: float = 0.0
    entity_score: float = 0.0
    graph_score: float = 0.0
    temporal_score: float = 0.0
    spoiler_risk: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class EvidenceWeightEstimator:
    """Rule-based first-stage estimator for K+N hybrid evidence weights.

    This class is intentionally small and replaceable. A learned model can
    later implement the same estimate() contract.
    """

    def __init__(
        self,
        relevance_weight: float = 0.45,
        entity_weight: float = 0.20,
        graph_weight: float = 0.15,
        temporal_weight: float = 0.15,
        spoiler_penalty: float = 0.60,
    ) -> None:
        self.relevance_weight = relevance_weight
        self.entity_weight = entity_weight
        self.graph_weight = graph_weight
        self.temporal_weight = temporal_weight
        self.spoiler_penalty = spoiler_penalty

    def estimate(
        self,
        evidences: list[WeightedEvidence],
        routed_query: RoutedQuery,
        query_plan: QueryPlan,
        user_level: int,
    ) -> list[WeightedEvidence]:
        del query_plan
        query_entities = set(routed_query.entities or [])
        for evidence in evidences:
            evidence.entity_score = self._entity_overlap(evidence.text, query_entities)
            evidence.spoiler_risk = self._spoiler_risk(evidence.text, user_level)
            evidence.temporal_score = self._temporal_score(evidence, user_level)
            evidence.raw_score = (
                self.relevance_weight * evidence.relevance_score
                + self.entity_weight * evidence.entity_score
                + self.graph_weight * evidence.graph_score
                + self.temporal_weight * evidence.temporal_score
                - self.spoiler_penalty * evidence.spoiler_risk
            )

        weights = self._softmax([item.raw_score for item in evidences])
        for evidence, weight in zip(evidences, weights):
            evidence.weight = weight
        return sorted(evidences, key=lambda item: item.weight, reverse=True)

    @staticmethod
    def from_vector_chunks(chunks: list[RetrievedChunk]) -> list[WeightedEvidence]:
        evidences: list[WeightedEvidence] = []
        for chunk in chunks:
            evidences.append(
                WeightedEvidence(
                    evidence_id=chunk.chunk_id,
                    source_type="vector",
                    text=f"[{chunk.chapter_title}] {chunk.text}",
                    relevance_score=max(0.0, min(1.0, chunk.final_score)),
                    entity_score=max(0.0, min(1.0, chunk.entity_score)),
                    graph_score=0.0,
                    temporal_score=1.0,
                    metadata={
                        "chunk_id": chunk.chunk_id,
                        "chapter_title": chunk.chapter_title,
                        "permission_level": chunk.permission_level,
                        "story_time_order": chunk.story_time_order,
                        "cross_score": chunk.cross_score,
                        "final_score": chunk.final_score,
                    },
                )
            )
        return evidences

    @staticmethod
    def from_graph_data(graph_data: dict[str, Any]) -> list[WeightedEvidence]:
        evidences: list[WeightedEvidence] = []
        for entity, relations in graph_data.items():
            for index, relation in enumerate(relations):
                start = relation.get("start", 0)
                end = relation.get("end", 999)
                end_text = "present" if end == 999 else str(end)
                text = (
                    f"{entity} {relation.get('rel', '')} {relation.get('target', '')}: "
                    f"{relation.get('desc', '')}"
                ).strip()
                evidences.append(
                    WeightedEvidence(
                        evidence_id=f"graph:{entity}:{index}:{relation.get('target', '')}",
                        source_type="graph",
                        text=f"[progress {start}-{end_text}] {text}",
                        relevance_score=0.65,
                        graph_score=1.0,
                        temporal_score=1.0,
                        metadata={
                            "entity": entity,
                            "relation": relation.get("rel", ""),
                            "target": relation.get("target", ""),
                            "start": start,
                            "end": end,
                            "description": relation.get("desc", ""),
                        },
                    )
                )
        return evidences

    @staticmethod
    def _entity_overlap(text: str, query_entities: set[str]) -> float:
        if not query_entities:
            return 0.0
        hits = sum(1 for entity in query_entities if entity and entity in text)
        return hits / len(query_entities)

    @staticmethod
    def _spoiler_risk(text: str, user_level: int) -> float:
        return 1.0 if check_spoiler_markers(text, user_level) else 0.0

    @staticmethod
    def _temporal_score(evidence: WeightedEvidence, user_level: int) -> float:
        start = evidence.metadata.get("start", evidence.metadata.get("permission_level", 0))
        try:
            start_value = int(start)
        except (TypeError, ValueError):
            return 0.5
        if start_value <= user_level:
            return 1.0
        return 0.0

    @staticmethod
    def _softmax(values: list[float]) -> list[float]:
        if not values:
            return []
        max_value = max(values)
        exp_values = [math.exp(value - max_value) for value in values]
        total = sum(exp_values)
        if total <= 0:
            return [1.0 / len(values) for _ in values]
        return [value / total for value in exp_values]


def format_weighted_evidences(
    evidences: list[WeightedEvidence],
    limit: int = 8,
    max_chars: int = 260,
) -> str:
    """Render weighted evidence for an LLM prompt."""
    lines: list[str] = []
    for evidence in evidences[:limit]:
        compact = re.sub(r"\s+", " ", evidence.text).strip()
        if len(compact) > max_chars:
            compact = compact[: max_chars - 3] + "..."
        lines.append(
            f"[{evidence.weight:.3f} | {evidence.source_type} | "
            f"risk={evidence.spoiler_risk:.1f}] {compact}"
        )
    return "\n".join(lines) if lines else "无"
