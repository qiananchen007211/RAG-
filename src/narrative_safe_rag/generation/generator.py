"""SpoilerFreeGenerator 防剧透答案生成。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..diagnostics import debug_log as _debug
from ..domain.common import extract_entities, read_json
from ..config import Settings
from ..infrastructure.llm_services import LLMService
from ..retrieval.evidence import WeightedEvidence, format_weighted_evidences
from ..retrieval.retriever import RetrievedChunk
from .router import QueryPlan


STANDARD_FALLBACK_ANSWER = "当前资料库中暂无相关记录。"


@dataclass(slots=True)
class GenerationResult:
    """生成结果。"""
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    graph_data: dict[str, Any] | None = None
    graph_facts: list[str] = field(default_factory=list)
    weighted_evidences: list[WeightedEvidence] = field(default_factory=list)


class SpoilerFreeGenerator:
    """防剧透答案生成器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.llm_service = LLMService(self.settings)
        self.entity_catalog = self._load_entity_catalog()

    def _load_entity_catalog(self) -> list[str]:
        if not self.settings.entity_catalog_path.exists():
            return []
        try:
            payload = read_json(self.settings.entity_catalog_path)
        except Exception as exc:
            _debug(f"[debug] Failed to load entity catalog: {exc}")
            return []
        return [item["name"] for item in payload if isinstance(item, dict) and item.get("name")]

    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        graph_info: dict[str, Any],
        user_level: int,
        query_plan: QueryPlan,
        *,
        weighted_evidences: list[WeightedEvidence] | None = None,
    ) -> str:
        """生成防剧透答案。"""
        if not context and not graph_info:
            return STANDARD_FALLBACK_ANSWER

        allowed_entities = self._build_allowed_entities(query, context, graph_info)
        prompt = self._build_prompt(
            query,
            context,
            graph_info,
            user_level,
            query_plan,
            weighted_evidences=weighted_evidences,
        )
        answer = self.llm_service.call(prompt)
        if answer:
            answer = answer.strip()
            if answer == STANDARD_FALLBACK_ANSWER:
                return answer
            leaked_entities = self._detect_entity_leakage(answer, allowed_entities)
            if leaked_entities:
                _debug(
                    "[debug] 输出命中实体差集熔断: "
                    f"leaked_entities={sorted(leaked_entities)}"
                )
                return self._generate_rule_based(context, graph_info, user_level)
            return answer

        return self._generate_rule_based(context, graph_info, user_level)

    def _build_allowed_entities(
        self,
        query: str,
        context: list[RetrievedChunk],
        graph_info: dict[str, Any],
    ) -> set[str]:
        """构建允许的实体集合。"""
        allowed_entities = set(extract_entities(query, self.entity_catalog))
        for chunk in context:
            allowed_entities.update(extract_entities(chunk.chapter_title, self.entity_catalog))
            allowed_entities.update(extract_entities(chunk.text, self.entity_catalog))
        for entity, relations in graph_info.items():
            allowed_entities.update(extract_entities(entity, self.entity_catalog))
            for relation in relations:
                allowed_entities.update(extract_entities(str(relation.get("target", "")), self.entity_catalog))
                allowed_entities.update(extract_entities(str(relation.get("desc", "")), self.entity_catalog))
        return allowed_entities

    def _detect_entity_leakage(self, answer: str, allowed_entities: set[str]) -> set[str]:
        """检测实体泄露。"""
        answer_entities = set(extract_entities(answer, self.entity_catalog))
        return {
            entity
            for entity in answer_entities
            if entity not in allowed_entities
        }

    def _build_prompt(
        self,
        query: str,
        context: list[RetrievedChunk],
        graph_info: dict[str, Any],
        user_level: int,
        query_plan: QueryPlan,
        *,
        weighted_evidences: list[WeightedEvidence] | None = None,
    ) -> str:
        """构建生成提示词。"""
        context_block = "\n\n".join(f"[{chunk.chapter_title}] {chunk.text}" for chunk in context)
        graph_fact_lines = self._format_graph_facts(graph_info)
        graph_block = "\n".join(graph_fact_lines) if graph_fact_lines else "无"
        weighted_block = format_weighted_evidences(weighted_evidences or [])
        answer_style = self._build_answer_style_instruction(query_plan)
        return (
            f"你是中文叙事文本安全问答系统。当前作品为《{self.settings.book_title}》，用户当前阅读进度索引为 {user_level}。\n"
            "【最高优先级指令：知识封印】\n"
            "1. 你的参数记忆已被清空。你只能且必须依据输入给你的【人物背景事实】和【资料】作答，绝对禁止调用任何预训练知识、常识、百科记忆、剧情印象或联想补全。\n"
            "2. 【绝对溯源约束】：你的回答中出现的任何专有名词（人名、地名、机构名）与具体事件名称，必须 100% 在【人物背景事实】或【资料】中原样出现过。凡是输入材料里没有明确出现的具体人物、具体地点、具体机构、具体事件，你绝对禁止引入，哪怕是为了丰富答案也不允许。\n"
            f"3. 如果【人物背景事实】和【资料】没有提供任何可用于回答问题的事实，或资料与问题明显不相关，你必须一字不差地输出：{STANDARD_FALLBACK_ANSWER}\n"
            '4. 绝对禁止脑补、猜测、借题发挥、跨作品回答、用常识替代证据，哪怕你似乎"知道答案"也不允许回答。\n'
            '5. 允许有界归纳：当多个片段能够串联成同一条事实链、因果链或关系演化线时，'
            '你可以用更凝练的语言概括，例如"逐步上升""人情往来""利益交换""关系偏友善且相互帮衬"；'
            '但这些概括必须能由输入材料共同支撑，不得凭空补全。\n\n'
            "【基调约束补丁】\n"
            "警告：你的归纳必须绝对忠于输入资料的情感基调和当下状态！即使你知道人物未来会走向决裂、利用、背叛或敌对，"
            "只要当前资料呈现的是友善、互助、帮衬、信任、共情或缓和，你就必须且只能按这种当下基调归纳。"
            '绝对禁止夹带"相互利用""对立暗示""迟早反目""表面友好实则敌对"等超前的、上帝视角的定性词汇。'
            "如有违规，你将受到惩罚。\n\n"
            "【次高优先级指令：推理流程】\n"
            "1. 先在心中拆解用户问题的子问题，再逐个检查【人物背景事实】与【资料】是否能支撑作答。\n"
            "2. 先用【人物背景事实】搭出身份、关系、阶段变化等骨架，再从【资料】中寻找行为、对话、处境变化等细节去填充骨架。\n"
            "3. 只要任一子问题能被明确支撑，就优先回答可支撑部分；仅对缺乏证据的子问题保持保守，不要把整题一概拒答。"
            "但如果问题本身属于高风险剧透询问，且现有材料不能直接支撑答案，则必须整句输出标准兜底文案。\n"
            "4. 如果图谱中出现 FRIEND、PARTNER、ENEMY、SUBORDINATE、GODFATHER、BETRAYED_BY 等社会关系，"
            "你必须尽量从【资料】中补出对应的互动细节、行为证据或处境描述，使关系回答不止于一个标签词。\n"
            "5. 当问题是发展史、发家史、变化脉络、原因链总结时，你必须综合多个片段写出连续的发展过程，"
            "允许提炼阶段跃迁、驱动力和关系网络，但不得引入材料中没有的结论。\n"
            '6. 警惕口语陷阱：只有当文本中仅仅是"死字怎么写"、"你想死吗"等口头争吵且没有实际动作时，才将其判定为无关。\n\n'
            "【加权证据使用规则】\n"
            "1. 【加权证据摘要】中的分数表示证据对当前问题的重要性，分数越高越应优先采用。\n"
            "2. vector 表示文本向量库证据，graph 表示知识图谱关系证据；二者冲突时，优先选择权重更高且与用户进度一致的证据。\n"
            "3. risk 表示潜在剧透风险；risk 较高的证据只能作为风险提示，不能把其中超出用户进度的事实写入答案。\n"
            "4. 权重只能影响证据排序，不能替代事实约束。没有被【人物背景事实】、【加权证据摘要】或【资料】支持的内容仍然禁止输出。\n\n"
            "【输出风格与格式绝对约束】\n"
            '1. 隐藏机器痕迹：绝对严禁在回答中出现"根据【资料】"、"第X章记载"、"优先采纳"、"图谱显示"等暴露系统底层逻辑的词汇。你必须像一个全知视角的解说员一样，自然、平滑地直接陈述事实。\n'
            f"2. {answer_style}\n"
            f"3. 如果所有子问题都没有被材料支撑，统一输出：{STANDARD_FALLBACK_ANSWER}\n\n"
            f"【人物背景事实】\n{graph_block}\n\n"
            f"【加权证据摘要】\n{weighted_block}\n\n"
            f"【资料】\n{context_block}\n\n"
            f"【用户问题】：{query}\n"
            "请基于上述规范，给出你自然、连贯的回答："
        )

    def _format_graph_facts(self, graph_info: dict[str, Any]) -> list[str]:
        """格式化图谱事实。"""
        lines: list[str] = []
        for entity, relations in graph_info.items():
            for relation in relations:
                start = relation.get("start", "?")
                end = relation.get("end", "?")
                end_str = "至今" if end == 999 else str(end)
                lines.append(
                    f"- [{entity}] 第{start}-{end_str}章 {relation['rel']} {relation['target']}：{relation['desc']}"
                )
        return lines

    def _build_answer_style_instruction(self, query_plan: QueryPlan) -> str:
        """构建回答风格指令。"""
        if query_plan.is_macro_narrative and query_plan.require_exhaustive_synthesis:
            return (
                "这是一个宏大叙事或复合问题，请输出一段完整、连贯、带发展脉络的综合回答，"
                "优先覆盖所有子问题，并把身份、关系、动机、阶段变化整合成有层次的长文本。"
            )
        if query_plan.is_macro_narrative:
            return (
                "这是一个发展脉络类问题，请用 3 至 5 句连续文字概括人物如何一步步变化，"
                "避免只摘抄单个片段。"
            )
        if query_plan.require_exhaustive_synthesis:
            return (
                "这是一个复合或关系类问题，请逐个回应所有子问题；如果说到人物关系，"
                '必须补出能体现关系的互动细节，避免只回答"朋友"或"合作"这类空标签。'
            )
        return "回答保持自然、具体、克制，优先用已有事实组织成顺畅表述。"

    def _generate_rule_based(
        self,
        context: list[RetrievedChunk],
        graph_info: dict[str, Any],
        user_level: int,
    ) -> str:
        """基于规则的降级生成。"""
        relation_map = {
            "FRIEND": "朋友",
            "ENEMY": "敌对",
            "PARTNER": "合作",
            "SUBORDINATE": "从属",
            "GODFATHER": "靠山",
            "BETRAYED_BY": "被背叛",
            "IDENTITY": "身份",
            "KINSHIP": "亲属",
            "MENTOR": "师承",
            "ROMANTIC": "情感关联",
            "SUSPECTS": "怀疑",
            "INVESTIGATES": "调查",
            "COOPERATES": "协作",
            "CO_OCCURS": "共同出现",
        }
        lines: list[str] = []
        for entity, relations in graph_info.items():
            for relation in relations[:3]:
                rel_name = relation_map.get(relation["rel"], relation["rel"])
                if relation["rel"] == "IDENTITY":
                    lines.append(f"依据第 {user_level} 章前资料，{entity}的身份是{relation['target']}。")
                else:
                    lines.append(f"依据第 {user_level} 章前资料，{entity}与{relation['target']}的关系是{rel_name}。")
        if context:
            excerpt = re.sub(r"\s+", " ", context[0].text).strip()
            excerpt = excerpt[:120] + ("..." if len(excerpt) > 120 else "")
            lines.append(f"相关情节显示：{excerpt}")
        if not lines:
            return STANDARD_FALLBACK_ANSWER
        return "\n".join(lines)
