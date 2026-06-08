"""GraphVerifier 图谱时序校验。"""

from __future__ import annotations

from typing import Any

from ..domain.common import check_spoiler_markers
from ..config import Settings
from ..infrastructure.neo4j_client import Neo4jClient


class GraphVerifier:
    """图谱验证器，负责查询和验证图谱关系。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.neo4j_client = Neo4jClient(self.settings)

    def close(self) -> None:
        """关闭数据库连接。"""
        self.neo4j_client.close()

    def verify(self, entities: list[str], user_level: int) -> dict[str, Any]:
        """验证实体关系。"""
        if not entities:
            return {}
        result: dict[str, Any] = {}
        for entity in entities:
            query = (
                "MATCH (p:Entity {book_id: $book_id, name: $n})-[r]->(t:Entity {book_id: $book_id}) "
                "WHERE r.book_id = $book_id AND r.start_chapter <= $lvl "
                "RETURN t.name as target, type(r) as rel, r.description as desc, "
                "r.start_chapter as start, r.end_chapter as end "
                "ORDER BY r.start_chapter DESC"
            )
            records = self.neo4j_client.run_query(
                query,
                book_id=self.settings.book_id,
                n=entity,
                lvl=user_level,
            )
            result[entity] = self._resolve_conflicts(records, user_level)
        return result

    def _resolve_conflicts(self, relations: list[dict[str, Any]], user_level: int) -> list[dict[str, Any]]:
        """解决关系冲突。"""
        filtered = [
            relation
            for relation in relations
            if not self._is_spoiler_graph_fact(relation, user_level)
            and not self._is_unreliable_relation(relation, user_level)
        ]
        if not filtered:
            return []

        active_relations = [
            relation for relation in filtered if self._is_active_at_level(relation, user_level)
        ]
        if active_relations:
            return self._dedupe_latest_relations(active_relations)[:5]

        historical_relations = [
            relation for relation in filtered if self._chapter_value(relation, "start") <= user_level
        ]
        return self._dedupe_latest_relations(historical_relations)[:5]

    def _dedupe_latest_relations(self, relations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """去重并保留最新关系。"""
        ordered = sorted(
            relations,
            key=lambda item: (
                self._chapter_value(item, "start"),
                self._chapter_value(item, "end"),
            ),
            reverse=True,
        )
        selected: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for relation in ordered:
            pair = (str(relation.get("rel", "")), str(relation.get("target", "")))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            selected.append(relation)
        return selected

    def _is_active_at_level(self, relation: dict[str, Any], user_level: int) -> bool:
        """检查关系在指定章节是否活跃。"""
        start = self._chapter_value(relation, "start")
        end = self._chapter_value(relation, "end")
        return start <= user_level <= end

    def _chapter_value(self, relation: dict[str, Any], key: str) -> int:
        """获取章节值。"""
        default = 999 if key == "end" else 0
        value = relation.get(key, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _is_spoiler_graph_fact(self, relation: dict[str, Any], user_level: int) -> bool:
        """检查是否为剧透事实。"""
        text = f"{relation.get('target', '')} {relation.get('desc', '')}"
        return bool(check_spoiler_markers(text, user_level))

    def _is_unreliable_relation(self, relation: dict[str, Any], user_level: int) -> bool:
        """检查是否为不可靠关系。"""
        del user_level
        if relation.get("rel") in {"CO_OCCURS", "RELATED_TO"}:
            return False
        return False
