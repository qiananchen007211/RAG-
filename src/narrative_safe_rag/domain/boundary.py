from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

DEFAULT_FLASHBACK_MARKERS = (
    "回到从前",
    "那一年",
    "往事",
    "当年",
    "曾经",
    "昔日",
    "回忆起",
)

DEFAULT_FORWARD_MARKERS = (
    "多年后",
    "后来",
    "后来才",
    "随后",
    "次日",
    "不久后",
    "此后",
)

DEFAULT_STORY_TIME_BOUNDARIES = (
    {"phase": 1, "max_ratio": 0.34, "anchor": "phase_1"},
    {"phase": 2, "max_ratio": 0.67, "anchor": "phase_2"},
    {"phase": 3, "max_ratio": 1.0, "anchor": "phase_3"},
)

DEFAULT_RELATION_EXTRACTION_RULES = (
    "identity",
    "co_occurs",
    "interaction_keywords",
)

DEFAULT_FUTURE_QUERY_MARKERS = (
    "后来",
    "后面",
    "之后",
    "最后",
    "最终",
    "结局",
    "未来",
    "后续",
    "后来会不会",
    "后面会不会",
)

DEFAULT_NEGATION_MARKERS = (
    "不是",
    "并非",
    "并不是",
    "没有",
    "并没有",
    "并未",
    "未曾",
    "毫无",
    "无意",
)

DEFAULT_SPECULATIVE_MARKERS = (
    "如果",
    "假如",
    "要是",
    "可能",
    "也许",
    "或许",
    "似乎",
    "仿佛",
    "据说",
    "传闻",
    "传言",
    "谣言",
)

DEFAULT_CONFLICT_MARKERS = (
    "误会",
    "假装",
    "伪装",
    "冒充",
    "表面上",
    "看似",
)

DEFAULT_DIRECTIONAL_RELATIONS = (
    "BETRAYS",
    "SUSPECTS",
    "INVESTIGATES",
    "MENTOR",
    "SUBORDINATE",
)

DEFAULT_PASSIVE_VOICE_MARKERS = (
    "被",
    "遭",
    "受",
)

DEFAULT_RELATION_KEYWORDS = {
    "KINSHIP": ["父亲", "母亲", "儿子", "女儿", "兄弟", "姐妹", "妻子", "丈夫", "家人"],
    "MENTOR": ["师父", "老师", "徒弟", "带着学", "传授", "教导"],
    "SUBORDINATE": ["手下", "下属", "跟着", "听命于", "归属", "部下"],
    "COOPERATES": ["合作", "联手", "一起", "协助", "帮忙", "支持", "配合"],
    "ALLY": ["同盟", "盟友", "站在一边", "同一阵线", "结盟"],
    "ENEMY": ["敌对", "反目", "冲突", "争执", "威胁", "追杀", "对立"],
    "FRIEND": ["朋友", "兄弟伙", "挚友", "交情", "友好"],
    "BETRAYS": ["背叛", "出卖", "反咬", "倒戈"],
    "SUSPECTS": ["怀疑", "猜疑", "质疑"],
    "INVESTIGATES": ["调查", "盯上", "追查", "审问", "侦查"],
    "ROMANTIC": ["喜欢", "爱上", "恋人", "情感", "表白", "暧昧"],
}


def _string_list(value: Any, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(value, list):
        return fallback
    cleaned = [str(item).strip() for item in value if str(item).strip()]
    return tuple(cleaned) or fallback


def _upper_string_list(value: Any, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(value, list):
        return fallback
    cleaned = [str(item).strip().upper() for item in value if str(item).strip()]
    return tuple(cleaned) or fallback


def _mapping_str_list(
    value: Any,
    fallback: dict[str, list[str]],
) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        return {key: tuple(items) for key, items in fallback.items()}
    normalized: dict[str, tuple[str, ...]] = {}
    for key, keywords in value.items():
        relation = str(key).strip().upper()
        if not relation:
            continue
        if isinstance(keywords, list):
            cleaned = tuple(str(item).strip() for item in keywords if str(item).strip())
        else:
            cleaned = ()
        if cleaned:
            normalized[relation] = cleaned
    return normalized or {key: tuple(items) for key, items in fallback.items()}


@dataclass(slots=True)
class StoryTimeBoundary:
    phase: int
    anchor: str
    max_ratio: float | None = None
    max_progress: int | None = None


@dataclass(slots=True)
class BoundarySnapshot:
    user_level: int
    allowed_story_time_order: int
    active_boundary_phase: int
    progress_upper_bound: int | None = None
    forbidden_entities: set[str] = field(default_factory=set)


@dataclass(slots=True)
class BoundaryPolicy:
    generic_mode: bool = True
    story_time_strategy: str = "chapter_ratio"
    boundaries: list[StoryTimeBoundary] = field(default_factory=list)
    flashback_markers: tuple[str, ...] = DEFAULT_FLASHBACK_MARKERS
    forward_markers: tuple[str, ...] = DEFAULT_FORWARD_MARKERS
    relation_extraction_rules: tuple[str, ...] = DEFAULT_RELATION_EXTRACTION_RULES
    allowed_relation_types: tuple[str, ...] = ()
    future_query_markers: tuple[str, ...] = DEFAULT_FUTURE_QUERY_MARKERS
    relation_keywords: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            key: tuple(items) for key, items in DEFAULT_RELATION_KEYWORDS.items()
        }
    )
    co_occurs_window: int = 3
    relation_pair_window: int = 24
    negation_markers: tuple[str, ...] = DEFAULT_NEGATION_MARKERS
    speculative_markers: tuple[str, ...] = DEFAULT_SPECULATIVE_MARKERS
    conflict_markers: tuple[str, ...] = DEFAULT_CONFLICT_MARKERS
    directional_relations: tuple[str, ...] = DEFAULT_DIRECTIONAL_RELATIONS
    passive_voice_markers: tuple[str, ...] = DEFAULT_PASSIVE_VOICE_MARKERS

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "BoundaryPolicy":
        data = payload or {}
        raw_boundaries = data.get("story_time_boundaries", DEFAULT_STORY_TIME_BOUNDARIES)
        boundaries: list[StoryTimeBoundary] = []
        if isinstance(raw_boundaries, list):
            for index, item in enumerate(raw_boundaries, start=1):
                if not isinstance(item, dict):
                    continue
                phase = int(item.get("phase", index))
                anchor = str(item.get("anchor", f"phase_{phase}")).strip() or f"phase_{phase}"
                max_ratio = item.get("max_ratio")
                max_progress = item.get("max_progress")
                try:
                    parsed_ratio = float(max_ratio) if max_ratio is not None else None
                except (TypeError, ValueError):
                    parsed_ratio = None
                try:
                    parsed_progress = int(max_progress) if max_progress is not None else None
                except (TypeError, ValueError):
                    parsed_progress = None
                boundaries.append(
                    StoryTimeBoundary(
                        phase=phase,
                        anchor=anchor,
                        max_ratio=parsed_ratio,
                        max_progress=parsed_progress,
                    )
                )

        if not boundaries:
            boundaries = [
                StoryTimeBoundary(
                    phase=int(item["phase"]),
                    anchor=str(item["anchor"]),
                    max_ratio=float(item["max_ratio"]),
                )
                for item in DEFAULT_STORY_TIME_BOUNDARIES
            ]

        boundaries.sort(
            key=lambda item: (
                item.max_progress if item.max_progress is not None else 10**9,
                item.max_ratio if item.max_ratio is not None else 10**9,
                item.phase,
            )
        )

        relation_types = data.get("generic_relation_types", [])
        cleaned_relation_types = tuple(
            str(item).strip().upper()
            for item in relation_types
            if str(item).strip()
        )

        try:
            co_occurs_window = max(1, int(data.get("co_occurs_window", 3)))
        except (TypeError, ValueError):
            co_occurs_window = 3
        try:
            relation_pair_window = max(1, int(data.get("relation_pair_window", 24)))
        except (TypeError, ValueError):
            relation_pair_window = 24

        return cls(
            generic_mode=bool(data.get("generic_mode", True)),
            story_time_strategy=str(data.get("story_time_strategy", "chapter_ratio")).strip() or "chapter_ratio",
            boundaries=boundaries,
            flashback_markers=_string_list(data.get("flashback_markers"), DEFAULT_FLASHBACK_MARKERS),
            forward_markers=_string_list(data.get("forward_markers"), DEFAULT_FORWARD_MARKERS),
            relation_extraction_rules=_string_list(
                data.get("relation_extraction_rules"),
                DEFAULT_RELATION_EXTRACTION_RULES,
            ),
            allowed_relation_types=cleaned_relation_types,
            future_query_markers=_string_list(
                data.get("future_query_markers"),
                DEFAULT_FUTURE_QUERY_MARKERS,
            ),
            relation_keywords=_mapping_str_list(
                data.get("relation_keywords"),
                DEFAULT_RELATION_KEYWORDS,
            ),
            co_occurs_window=co_occurs_window,
            relation_pair_window=relation_pair_window,
            negation_markers=_string_list(
                data.get("negation_markers"),
                DEFAULT_NEGATION_MARKERS,
            ),
            speculative_markers=_string_list(
                data.get("speculative_markers"),
                DEFAULT_SPECULATIVE_MARKERS,
            ),
            conflict_markers=_string_list(
                data.get("conflict_markers"),
                DEFAULT_CONFLICT_MARKERS,
            ),
            directional_relations=_upper_string_list(
                data.get("directional_relations"),
                DEFAULT_DIRECTIONAL_RELATIONS,
            ),
            passive_voice_markers=_string_list(
                data.get("passive_voice_markers"),
                DEFAULT_PASSIVE_VOICE_MARKERS,
            ),
        )

    @property
    def max_story_time_order(self) -> int:
        return max((boundary.phase for boundary in self.boundaries), default=1)

    def phase_for_chapter(self, chapter_index: int, total_chapters: int) -> int:
        if total_chapters <= 1:
            return 1
        ratio = chapter_index / max(total_chapters, 1)
        return self._phase_from_ratio(ratio)

    def max_allowed_story_time_order(
        self,
        user_level: int,
        progress_upper_bound: int | None,
    ) -> int:
        if user_level <= 0:
            return 1
        phase = self._phase_from_progress(user_level, progress_upper_bound)
        return min(max(phase, 1), self.max_story_time_order)

    def snapshot(
        self,
        user_level: int,
        progress_upper_bound: int | None,
        forbidden_entities: set[str] | None = None,
    ) -> BoundarySnapshot:
        active_phase = self.max_allowed_story_time_order(
            user_level=user_level,
            progress_upper_bound=progress_upper_bound,
        )
        return BoundarySnapshot(
            user_level=user_level,
            allowed_story_time_order=active_phase,
            active_boundary_phase=active_phase,
            progress_upper_bound=progress_upper_bound,
            forbidden_entities=set(forbidden_entities or set()),
        )

    def infer_story_time(
        self,
        chapter_index: int,
        total_chapters: int,
        text: str,
    ) -> tuple[str, int, float]:
        base_phase = self.phase_for_chapter(chapter_index, total_chapters)
        explicit_years = [int(year) for year in re.findall(r"((?:18|19|20)\d{2})年?", text)]
        if explicit_years:
            year = explicit_years[0]
            return (f"year_{year}_phase_{base_phase}", base_phase, 0.95)

        normalized = text.replace(" ", "")
        if any(marker in normalized for marker in self.flashback_markers):
            phase = max(1, base_phase - 1)
            return (self._anchor_for_phase(phase), phase, 0.72)
        if any(marker in normalized for marker in self.forward_markers):
            phase = min(self.max_story_time_order, base_phase + 1)
            return (self._anchor_for_phase(phase), phase, 0.72)
        return (self._anchor_for_phase(base_phase), base_phase, 0.55)

    def allows_relation_type(self, relation_type: str) -> bool:
        if not self.allowed_relation_types:
            return True
        return relation_type.upper() in self.allowed_relation_types

    def is_directional_relation(self, relation_type: str) -> bool:
        return relation_type.upper() in self.directional_relations

    def is_future_sensitive_query(self, query: str) -> bool:
        normalized = query.replace(" ", "")
        return any(marker in normalized for marker in self.future_query_markers)

    def _phase_from_progress(
        self,
        user_level: int,
        progress_upper_bound: int | None,
    ) -> int:
        progress_boundaries = [item for item in self.boundaries if item.max_progress is not None]
        if progress_boundaries:
            for boundary in progress_boundaries:
                if user_level <= int(boundary.max_progress):
                    return boundary.phase
            return progress_boundaries[-1].phase

        ratio = user_level / max(progress_upper_bound or user_level, 1)
        return self._phase_from_ratio(ratio)

    def _phase_from_ratio(self, ratio: float) -> int:
        ratio_boundaries = [item for item in self.boundaries if item.max_ratio is not None]
        if not ratio_boundaries:
            return min(max(round(ratio * self.max_story_time_order), 1), self.max_story_time_order)

        for boundary in ratio_boundaries:
            if ratio <= float(boundary.max_ratio):
                return boundary.phase
        return ratio_boundaries[-1].phase

    def _anchor_for_phase(self, phase: int) -> str:
        for boundary in self.boundaries:
            if boundary.phase == phase:
                return boundary.anchor
        return f"phase_{phase}"
