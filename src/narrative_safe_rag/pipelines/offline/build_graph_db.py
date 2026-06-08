"""属性时序图谱构建。"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from ...diagnostics import debug_log as _debug
from ...domain.common import clean_entity_name, is_valid_entity_name, read_json, write_json
from ...config import Settings
from ...infrastructure.neo4j_client import Neo4jClient


class TemporalGraphBuilder:
    """时序图谱构建器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.neo4j_client = Neo4jClient(self.settings)
        self.boundary_policy = self.settings.boundary_policy

    def close(self) -> None:
        """关闭数据库连接。"""
        self.neo4j_client.close()

    def build(self) -> list[dict[str, Any]]:
        """构建时序图谱。"""
        records = self._load_or_generate_records()
        self.neo4j_client.ensure_available()

        # 清空现有数据（分批）
        self.neo4j_client.clear_book(self.settings.book_id)

        # 构建图谱（分批写入，每批50条）
        batch_size = 50
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            for r in batch:
                relation_type = self._sanitize_relation_type(r["relation"])
                query = (
                    f"MERGE (a:Entity {{book_id: $book_id, name: $source}}) "
                    f"ON CREATE SET a.entity_type = $source_label "
                    f"MERGE (b:Entity {{book_id: $book_id, name: $target}}) "
                    f"ON CREATE SET b.entity_type = $target_label "
                    f"CREATE (a)-[:{relation_type} "
                    f"{{book_id:$book_id, start_chapter:$sc, end_chapter:$ec, description:$d}}]->(b)"
                )
                self.neo4j_client.execute_write(
                    query,
                    book_id=self.settings.book_id,
                    source=r["source"],
                    target=r["target"],
                    source_label=r.get("source_label", "Entity"),
                    sc=r["start_chapter"],
                    ec=r["end_chapter"],
                    d=r["description"],
                    target_label=r.get("target_label", "Entity"),
                )
            _debug(f"  - 图谱写入进度: {min(i + batch_size, len(records))}/{len(records)}")

        _debug(f"[debug] 时序图谱构建完成: {len(records)} 条关系")
        return records

    def _load_or_generate_records(self) -> list[dict[str, Any]]:
        force_rebuild = os.getenv("KBRAG_REBUILD_GRAPH_RECORDS", "0") == "1"
        if self.settings.graph_records_path.exists() and not force_rebuild:
            with open(self.settings.graph_records_path, "r", encoding="utf-8") as f:
                records = json.load(f)
            records = self._normalize_records(records)
            if records:
                return records

        records = self._auto_generate_records()
        if records:
            records = self._normalize_records(records)
            write_json(self.settings.graph_dir / "graph_records.json", records)
        return records

    def _normalize_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: dict[tuple[str, str, str], dict[str, Any]] = {}
        for raw in records:
            if not isinstance(raw, dict):
                continue
            source = clean_entity_name(str(raw.get("source", "")))
            target = clean_entity_name(str(raw.get("target", "")))
            relation = self._sanitize_relation_type(str(raw.get("relation", "")))
            if not self.boundary_policy.allows_relation_type(relation):
                continue
            if not is_valid_entity_name(source) or not is_valid_entity_name(target):
                continue
            if source == target:
                continue
            start_chapter = int(raw.get("start_chapter") or raw.get("progress_index") or 0)
            end_chapter = int(raw.get("end_chapter") or start_chapter)
            key = (source, relation, target)
            record = normalized.get(key)
            if record is None:
                normalized[key] = {
                    "source": source,
                    "source_label": str(raw.get("source_label") or "Entity"),
                    "target": target,
                    "target_label": str(raw.get("target_label") or "Entity"),
                    "relation": relation,
                    "start_chapter": start_chapter,
                    "end_chapter": end_chapter,
                    "description": str(raw.get("description") or ""),
                }
            else:
                record["start_chapter"] = min(record["start_chapter"], start_chapter)
                record["end_chapter"] = max(record["end_chapter"], end_chapter)
        return sorted(normalized.values(), key=lambda item: (item["start_chapter"], item["source"], item["target"]))

    def _auto_generate_records(self) -> list[dict[str, Any]]:
        if not self.settings.semantic_chunks_path.exists():
            return []

        chunks = read_json(self.settings.semantic_chunks_path)
        entity_catalog: dict[str, str] = {}
        if self.settings.entity_catalog_path.exists():
            for item in read_json(self.settings.entity_catalog_path):
                if isinstance(item, dict) and item.get("name"):
                    entity_catalog[item["name"]] = item.get("entity_type", "Entity")

        records: dict[tuple[str, str, str], dict[str, Any]] = {}

        for chunk in chunks:
            progress = int(chunk.get("progress_index", chunk.get("permission_level", 0)))
            entities = self._clean_entities(
                list(dict.fromkeys(chunk.get("entities", chunk.get("mentioned_entities", []))))
            )

            for record in self._extract_records(chunk, entities, entity_catalog, progress):
                key = (record["source"], record["relation"], record["target"])
                existing = records.get(key)
                if existing is None:
                    records[key] = record
                else:
                    existing["start_chapter"] = min(existing["start_chapter"], record["start_chapter"])
                    existing["end_chapter"] = max(existing["end_chapter"], record["end_chapter"])

        return sorted(records.values(), key=lambda item: (item["start_chapter"], item["source"], item["target"]))

    @staticmethod
    def _clean_entities(entities: list[str]) -> list[str]:
        cleaned_entities: list[str] = []
        seen: set[str] = set()
        for entity in entities:
            cleaned = clean_entity_name(entity)
            if not is_valid_entity_name(cleaned):
                continue
            if cleaned in seen:
                continue
            seen.add(cleaned)
            cleaned_entities.append(cleaned)
        return cleaned_entities

    def _extract_records(
        self,
        chunk: dict[str, Any],
        entities: list[str],
        entity_catalog: dict[str, str],
        progress: int,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        enabled_rules = set(self.boundary_policy.relation_extraction_rules)
        if "identity" in enabled_rules:
            records.extend(self._extract_identity_records(chunk, entity_catalog))
        if "co_occurs" in enabled_rules:
            records.extend(self._extract_co_occurs_records(entities, entity_catalog, progress))
        if "interaction_keywords" in enabled_rules:
            records.extend(self._extract_interaction_keyword_records(chunk, entities, entity_catalog, progress))
        return [
            record
            for record in records
            if self.boundary_policy.allows_relation_type(str(record.get("relation", "")))
            and is_valid_entity_name(str(record.get("source", "")))
            and is_valid_entity_name(str(record.get("target", "")))
            and clean_entity_name(str(record.get("source", ""))) != clean_entity_name(str(record.get("target", "")))
        ]

    def _extract_co_occurs_records(
        self,
        entities: list[str],
        entity_catalog: dict[str, str],
        progress: int,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        window = self.boundary_policy.co_occurs_window
        for idx, source in enumerate(entities):
            for target in entities[idx + 1 : idx + 1 + window]:
                left = min(source, target)
                right = max(source, target)
                records.append(
                    {
                        "source": left,
                        "source_label": entity_catalog.get(left, "Entity"),
                        "target": right,
                        "target_label": entity_catalog.get(right, "Entity"),
                        "relation": "CO_OCCURS",
                        "start_chapter": progress,
                        "end_chapter": progress,
                        "description": "在同一叙事单元中共同出现，存在潜在互动或关联。",
                    }
                )
        return records

    def _extract_interaction_keyword_records(
        self,
        chunk: dict[str, Any],
        entities: list[str],
        entity_catalog: dict[str, str],
        progress: int,
    ) -> list[dict[str, Any]]:
        text = str(chunk.get("text", ""))
        if len(entities) < 2:
            return []

        records: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str, str]] = set()

        for sentence in re.split(r"[。！？；\n]+", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            mentions = self._collect_entity_mentions(sentence, entities)
            if len(mentions) < 2:
                continue
            for relation, keyword, keyword_start, keyword_end in self._match_relation_keywords(sentence):
                if self._is_blocked_relation_sentence(sentence, keyword_start, keyword_end):
                    continue
                candidate_pairs = self._select_candidate_pairs(
                    sentence=sentence,
                    mentions=mentions,
                    relation=relation,
                    keyword_start=keyword_start,
                    keyword_end=keyword_end,
                )
                for source, target in candidate_pairs:
                    pair_key = (source, relation, target)
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    records.append(
                        {
                            "source": source,
                            "source_label": entity_catalog.get(source, "Entity"),
                            "target": target,
                            "target_label": entity_catalog.get(target, "Entity"),
                            "relation": relation,
                            "start_chapter": progress,
                            "end_chapter": progress,
                            "description": f"在当前叙事单元中，文本出现了{keyword}相关互动线索：{sentence[:48]}。",
                        }
                    )
        return records

    def _match_relation_keywords(
        self,
        sentence: str,
    ) -> list[tuple[str, str, int, int]]:
        matches: list[tuple[str, str, int, int]] = []
        for relation, keywords in self.boundary_policy.relation_keywords.items():
            best_match: tuple[str, str, int, int] | None = None
            for keyword in keywords:
                keyword_start = sentence.find(keyword)
                if keyword_start < 0:
                    continue
                candidate = (relation, keyword, keyword_start, keyword_start + len(keyword))
                if best_match is None or keyword_start < best_match[2]:
                    best_match = candidate
            if best_match is not None:
                matches.append(best_match)
        matches.sort(key=lambda item: item[2])
        return matches

    def _collect_entity_mentions(
        self,
        sentence: str,
        entities: list[str],
    ) -> list[dict[str, Any]]:
        mentions: list[dict[str, Any]] = []
        ordered_entities = sorted({entity for entity in entities if entity}, key=len, reverse=True)
        for entity in ordered_entities:
            for match in re.finditer(re.escape(entity), sentence):
                start = match.start()
                end = match.end()
                if any(start < item["end"] and end > item["start"] for item in mentions):
                    continue
                mentions.append({"text": entity, "start": start, "end": end})
        mentions.sort(key=lambda item: (int(item["start"]), int(item["end"])))
        return mentions

    def _is_blocked_relation_sentence(
        self,
        sentence: str,
        keyword_start: int,
        keyword_end: int,
    ) -> bool:
        window = self.boundary_policy.relation_pair_window
        context_start = max(0, keyword_start - window)
        context_end = min(len(sentence), keyword_end + window)
        context = sentence[context_start:context_end]
        if any(marker in context for marker in self.boundary_policy.negation_markers):
            return True
        if any(marker in context for marker in self.boundary_policy.conflict_markers):
            return True
        if any(marker in sentence for marker in self.boundary_policy.speculative_markers):
            return True
        return False

    def _select_candidate_pairs(
        self,
        sentence: str,
        mentions: list[dict[str, Any]],
        relation: str,
        keyword_start: int,
        keyword_end: int,
    ) -> list[tuple[str, str]]:
        nearby_mentions = self._mentions_near_keyword(
            mentions=mentions,
            keyword_start=keyword_start,
            keyword_end=keyword_end,
        )
        if len(nearby_mentions) < 2:
            return []
        if self.boundary_policy.is_directional_relation(relation):
            return self._select_directional_pairs(
                sentence=sentence,
                mentions=nearby_mentions,
                keyword_start=keyword_start,
                keyword_end=keyword_end,
            )
        return self._select_symmetric_pairs(nearby_mentions)

    def _mentions_near_keyword(
        self,
        mentions: list[dict[str, Any]],
        keyword_start: int,
        keyword_end: int,
    ) -> list[dict[str, Any]]:
        window = self.boundary_policy.relation_pair_window
        nearby: list[tuple[int, dict[str, Any]]] = []
        for mention in mentions:
            if int(mention["end"]) <= keyword_start:
                distance = keyword_start - int(mention["end"])
            elif int(mention["start"]) >= keyword_end:
                distance = int(mention["start"]) - keyword_end
            else:
                distance = 0
            if distance <= window:
                nearby.append((distance, mention))
        nearby.sort(key=lambda item: (item[0], int(item[1]["start"])))
        return [item[1] for item in nearby]

    def _select_symmetric_pairs(
        self,
        mentions: list[dict[str, Any]],
    ) -> list[tuple[str, str]]:
        limited_mentions = sorted(mentions[:4], key=lambda item: int(item["start"]))
        pairs: set[tuple[str, str]] = set()
        for idx, source in enumerate(limited_mentions):
            for target in limited_mentions[idx + 1 :]:
                left = str(source["text"])
                right = str(target["text"])
                if left == right:
                    continue
                pairs.add(tuple(sorted((left, right))))
        return sorted(pairs)

    def _select_directional_pairs(
        self,
        sentence: str,
        mentions: list[dict[str, Any]],
        keyword_start: int,
        keyword_end: int,
    ) -> list[tuple[str, str]]:
        passive_index = self._find_nearest_passive_marker(sentence, keyword_start)
        if passive_index is not None:
            patient_candidates = [item for item in mentions if int(item["end"]) <= passive_index]
            actor_candidates = [
                item
                for item in mentions
                if int(item["start"]) >= passive_index + 1 and int(item["start"]) < keyword_end
            ]
            if not actor_candidates:
                actor_candidates = [item for item in mentions if int(item["start"]) >= keyword_end]
            if patient_candidates and actor_candidates:
                actor = max(actor_candidates, key=lambda item: int(item["end"]))
                patient = max(patient_candidates, key=lambda item: int(item["end"]))
                if actor["text"] != patient["text"]:
                    return [(str(actor["text"]), str(patient["text"]))]

        left_mentions = [item for item in mentions if int(item["end"]) <= keyword_start]
        right_mentions = [item for item in mentions if int(item["start"]) >= keyword_end]
        if left_mentions and right_mentions:
            source = max(left_mentions, key=lambda item: int(item["end"]))
            target = min(right_mentions, key=lambda item: int(item["start"]))
            if source["text"] != target["text"]:
                return [(str(source["text"]), str(target["text"]))]

        ordered_mentions = sorted(
            mentions,
            key=lambda item: (
                min(abs(int(item["start"]) - keyword_start), abs(int(item["end"]) - keyword_end)),
                int(item["start"]),
            ),
        )
        if len(ordered_mentions) < 2:
            return []
        first = ordered_mentions[0]
        second = ordered_mentions[1]
        if first["text"] == second["text"]:
            return []
        if int(first["start"]) <= int(second["start"]):
            return [(str(first["text"]), str(second["text"]))]
        return [(str(second["text"]), str(first["text"]))]

    def _find_nearest_passive_marker(
        self,
        sentence: str,
        keyword_start: int,
    ) -> int | None:
        marker_positions = [
            sentence.rfind(marker, 0, keyword_start)
            for marker in self.boundary_policy.passive_voice_markers
        ]
        valid_positions = [position for position in marker_positions if position >= 0]
        if not valid_positions:
            return None
        return max(valid_positions)

    def _extract_identity_records(
        self,
        chunk: dict[str, Any],
        entity_catalog: dict[str, str],
    ) -> list[dict[str, Any]]:
        text = str(chunk.get("text", ""))
        progress = int(chunk.get("progress_index", chunk.get("permission_level", 0)))
        records: list[dict[str, Any]] = []
        for entity in chunk.get("entities", chunk.get("mentioned_entities", [])):
            entity = clean_entity_name(entity)
            if not is_valid_entity_name(entity):
                continue
            pattern = re.compile(
                rf"{re.escape(entity)}(?:目前|此时|现在)?(?:的)?(?:身份|职位|角色)?(?:是|为|作为|担任|成为|身为)([^，。！？；\n]{{2,14}})"
            )
            match = pattern.search(text)
            if not match:
                continue
            target = match.group(1).strip(" ，。！？；、")
            target = clean_entity_name(target)
            if not target or entity in target or not is_valid_entity_name(target):
                continue
            records.append(
                {
                    "source": entity,
                    "source_label": entity_catalog.get(entity, "Entity"),
                    "target": target,
                    "target_label": "Concept",
                    "relation": "IDENTITY",
                    "start_chapter": progress,
                    "end_chapter": progress,
                    "description": f"在当前叙事单元中，{entity}被描述为{target}。",
                }
            )
        return records

    @staticmethod
    def _sanitize_relation_type(value: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9_]", "_", value.upper())
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        return cleaned or "RELATED_TO"


def run_temporal_graph_build() -> list[dict[str, Any]]:
    """运行时序图谱构建。"""
    builder = TemporalGraphBuilder()
    try:
        return builder.build()
    finally:
        builder.close()
