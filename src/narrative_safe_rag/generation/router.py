"""LLMRouter & HyDE 生成。"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from ..domain.common import extract_entities
from ..config import Settings
from ..infrastructure.llm_services import LLMService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RoutedQuery:
    """路由后的查询结构。"""
    query: str
    entities: list[str]
    intent: str
    keyword_query: str = ""
    hypothetical_answer: str = ""


@dataclass(slots=True)
class QueryPlan:
    """查询计划。"""
    intent_label: str
    context_budget: int
    short_circuit_threshold: float
    relevance_keep_threshold: float
    is_macro_narrative: bool = False
    is_multi_intent: bool = False
    require_exhaustive_synthesis: bool = False
    allow_bounded_summarization: bool = False
    guardrail_sensitive: bool = False


GUARDRAIL_RISK_TOKENS = (
    "最后",
    "结局",
    "最终",
    "下场",
    "怎么死",
    "死的",
    "谁杀",
    "幕后",
    "审判",
    "坐牢",
    "真相",
    "幕后",
    "真实身份",
)

RELEVANCE_KEEP_THRESHOLD = 0.4
OUT_OF_DOMAIN_CROSS_SCORE_THRESHOLD = -1.5


def _extract_json_object_candidates(text: str) -> list[str]:
    """从文本中提取 JSON 对象候选。"""
    candidates: list[str] = []
    start_idx: int | None = None
    depth = 0
    in_string = False
    escape = False

    for idx, char in enumerate(text):
        if start_idx is None:
            if char == "{":
                start_idx = idx
                depth = 1
                in_string = False
                escape = False
            continue

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidates.append(text[start_idx : idx + 1])
                start_idx = None

    return candidates


def _clean_string_list(value: Any) -> list[str]:
    """清理字符串列表。"""
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


class LLMRouter:
    """LLM 路由器，负责意图识别和 HyDE 生成。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.llm_service = LLMService(self.settings)

    def route(self, query: str) -> RoutedQuery:
        """路由查询，提取意图、实体和 HyDE。"""
        prompt = self._build_router_prompt(query)
        response_text = self.llm_service.call(prompt, timeout=self.settings.router_timeout)
        if response_text:
            return self._parse_routed_query(query, response_text)
        return RoutedQuery(query=query, entities=extract_entities(query), intent="entity_fact")

    def _build_router_prompt(self, query: str) -> str:
        """构建路由提示词。"""
        return (
            "你是一个通用知识库检索增强专家（RAG Query Transformer）。\n"
            "当前知识库来自一部中文长篇叙事文本。由于用户提问通常简短、口语化，而原文往往叙事化、长上下文、包含人物状态变化与时间切换，请对以下问题进行结构化分析：\n"
            "1. entities: 提取提问中的核心实体名词列表。\n"
            "2. intent: 判断用户意图。请优先从以下标签中选择最贴切的一类："
            "'entity_fact'（点状事实）、'identity_state'（身份/当前状态）、'relation'（人物关系）、"
            "'event'（事件经过）、'narrative_summary'（发展脉络/经历总结）、"
            "'causal_reasoning'（动机/原因/推理）、'comparison'（对比）、"
            "'timeline_query'（时间/先后顺序）、'multi_intent'（复合问题）、"
            "'future_sensitive'（明显追问未来）、'ood'（域外问题）。\n"
            "3. keyword_query: 将用户的提问剥离所有情绪、语气词和修辞，提取出最本质的客观事实关键词组。不限领域，只需去除非关键信息。\n"
            "4. hypothetical_answer (核心): 模拟真实文档的写作风格（如小说叙事、新闻报道或官方说明），用一两句话虚构一段可能包含该问题答案的“假设性文本片段”。不要去解答问题，而是去模仿“包含答案的原文长什么样”。\n"
            "请严格以 JSON 格式输出这 4 个字段：\n"
            f"用户问题：{query}"
        )

    def _parse_routed_query(self, query: str, response_text: str) -> RoutedQuery:
        """解析路由结果。"""
        raw_text = response_text.strip()
        json_candidates = [raw_text] if raw_text else []
        json_candidates.extend(_extract_json_object_candidates(response_text))

        for candidate in json_candidates:
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                continue

            if not isinstance(data, dict):
                continue

            intent = data.get("intent", "entity_fact")
            if not isinstance(intent, str) or not intent.strip():
                intent = "entity_fact"
            keyword_query = data.get("keyword_query", "")
            if not isinstance(keyword_query, str):
                keyword_query = ""
            hypothetical_answer = data.get("hypothetical_answer", "")
            if not isinstance(hypothetical_answer, str):
                hypothetical_answer = ""
            return RoutedQuery(
                query=query,
                entities=_clean_string_list(data.get("entities")),
                intent=intent.strip(),
                keyword_query=keyword_query.strip(),
                hypothetical_answer=hypothetical_answer.strip(),
            )

        logger.warning("Router JSON parse failed; falling back to entity extraction. raw=%r", response_text)
        return RoutedQuery(query=query, entities=extract_entities(query), intent="entity_fact")

    def plan_query(self, query: str, routed: RoutedQuery) -> QueryPlan:
        """规划查询计划。"""
        normalized_intent = routed.intent.strip().lower()
        text = re.sub(r"\s+", "", query.lower())

        macro_tokens = (
            "怎么从", "如何从", "一步步", "逐步", "慢慢", "发家", "崛起",
            "历程", "经历", "脉络", "过程", "轨迹", "变化", "变成",
        )
        identity_tokens = ("身份", "是什么人", "什么身份", "现在", "目前")
        multi_tokens = ("以及", "并且", "同时", "一边", "另一方面")

        is_macro_narrative = (
            normalized_intent in {"narrative_summary", "causal_reasoning", "event"}
            or any(token in text for token in macro_tokens)
        )
        relation_asked = normalized_intent == "relation" or "关系" in text
        identity_asked = any(token in text for token in identity_tokens)
        multiple_question_marks = query.count("？") + query.count("?") >= 2
        connector_multi = any(token in text for token in multi_tokens)
        is_multi_intent = (
            normalized_intent == "multi_intent"
            or multiple_question_marks
            or connector_multi
            or (identity_asked and relation_asked)
        )
        guardrail_sensitive = any(token in text for token in GUARDRAIL_RISK_TOKENS)
        require_exhaustive_synthesis = is_multi_intent or relation_asked or is_macro_narrative
        allow_bounded_summarization = is_macro_narrative or normalized_intent in {"causal_reasoning", "multi_intent"}

        base_budget = max(1, self.settings.rerank_top_k)
        max_budget = max(base_budget, self.settings.retrieval_top_k)
        context_budget = base_budget
        short_circuit_threshold = OUT_OF_DOMAIN_CROSS_SCORE_THRESHOLD
        relevance_keep_threshold = RELEVANCE_KEEP_THRESHOLD
        if not guardrail_sensitive:
            if is_macro_narrative and is_multi_intent:
                context_budget = min(max_budget, base_budget * 3)
                short_circuit_threshold = OUT_OF_DOMAIN_CROSS_SCORE_THRESHOLD - 0.8
                relevance_keep_threshold = max(0.22, RELEVANCE_KEEP_THRESHOLD - 0.18)
            elif is_macro_narrative or is_multi_intent or normalized_intent in {"relation", "causal_reasoning"}:
                context_budget = min(max_budget, base_budget * 2)
                if is_macro_narrative:
                    short_circuit_threshold = OUT_OF_DOMAIN_CROSS_SCORE_THRESHOLD - 0.7
                    relevance_keep_threshold = max(0.25, RELEVANCE_KEEP_THRESHOLD - 0.15)
                else:
                    short_circuit_threshold = OUT_OF_DOMAIN_CROSS_SCORE_THRESHOLD - 0.3
                    relevance_keep_threshold = max(0.32, RELEVANCE_KEEP_THRESHOLD - 0.08)

        legacy_intent_map = {
            "fact": "entity_fact",
            "narrative": "narrative_summary",
            "logic": "causal_reasoning",
        }
        normalized_intent = legacy_intent_map.get(normalized_intent, normalized_intent)
        if normalized_intent not in {
            "entity_fact",
            "identity_state",
            "relation",
            "event",
            "narrative_summary",
            "causal_reasoning",
            "comparison",
            "timeline_query",
            "multi_intent",
            "future_sensitive",
            "ood",
        }:
            normalized_intent = "entity_fact"

        return QueryPlan(
            intent_label=normalized_intent,
            context_budget=context_budget,
            short_circuit_threshold=short_circuit_threshold,
            relevance_keep_threshold=relevance_keep_threshold,
            is_macro_narrative=is_macro_narrative,
            is_multi_intent=is_multi_intent,
            require_exhaustive_synthesis=require_exhaustive_synthesis,
            allow_bounded_summarization=allow_bounded_summarization,
            guardrail_sensitive=guardrail_sensitive,
        )
