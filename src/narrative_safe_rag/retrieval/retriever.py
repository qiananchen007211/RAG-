"""HybridRetriever 混合检索与时间线硬过滤。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..diagnostics import debug_log as _debug
from ..domain.common import extract_entities, read_json
from ..config import Settings
from ..infrastructure.chroma_client import ChromaClient
from ..infrastructure.llm_services import load_sentence_transformer


@dataclass(slots=True)
class RetrievedChunk:
    """检索到的文本块。"""
    chunk_id: str
    text: str
    permission_level: int
    chapter_title: str
    story_time_order: int = 1
    story_time_anchor: str = "phase_1"
    score: float = 0.0
    cross_score: float = 0.0
    entity_score: float = 0.0
    entity_signal_available: bool = False
    final_score: float = 0.0


class HybridRetriever:
    """混合检索器，结合向量检索和实体匹配。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.encoder = load_sentence_transformer(self.settings.embedding_model_name)
        self.chroma_client = ChromaClient(self.settings)
        self.entity_catalog = self._load_entity_catalog()
        self.progress_upper_bound = self._load_progress_upper_bound()
        # 显式触发集合状态检查，确保首次运行时能感知空库并执行回灌。
        _ = self.chroma_client.collection
        if self.chroma_client.should_bootstrap:
            self._load_chunks()

    def _load_entity_catalog(self) -> list[str]:
        if self.settings.entity_catalog_path.exists():
            try:
                payload = read_json(self.settings.entity_catalog_path)
                return [item["name"] for item in payload if isinstance(item, dict) and item.get("name")]
            except Exception as exc:
                _debug(f"[debug] Failed to load entity catalog: {exc}")
                return []
        return []

    def _load_chunks(self) -> None:
        """从 JSON 文件加载文本块到向量库。"""
        if not self.settings.semantic_chunks_path.exists():
            _debug("[debug] 未找到 semantic chunks，跳过 Chroma bootstrap")
            return
        chunks = read_json(self.settings.semantic_chunks_path)
        if not chunks:
            return
        documents = [item["text"] for item in chunks]
        metadatas = []
        for item in chunks:
            meta = {
                "book_id": item.get("book_id", self.settings.book_id),
                "chunk_id": item["chunk_id"],
                "permission_level": int(item.get("permission_level", item.get("progress_index", 0))),
                "progress_index": int(item.get("progress_index", item.get("permission_level", 0))),
                "visible_from_progress": int(item.get("visible_from_progress", item.get("progress_index", item.get("permission_level", 0)))),
                "visible_to_progress": int(item.get("visible_to_progress", item.get("progress_index", item.get("permission_level", 0)))),
                "chapter_title": item["chapter_title"],
                "entities": ",".join(item.get("entities", item.get("mentioned_entities", []))),
                "story_time_anchor": item.get("story_time_anchor", f"phase_{item.get('timeline', 1)}"),
                "story_time_order": int(item.get("story_time_order", item.get("timeline", 1))),
                "timeline": int(item.get("story_time_order", item.get("timeline", 1))),
                "prev_chunk_id": item.get("prev_chunk_id") or "",
                "next_chunk_id": item.get("next_chunk_id") or "",
            }
            metadatas.append(meta)
        ids = [item["chunk_id"] for item in chunks]
        embeddings = self.encoder.encode(documents, normalize_embeddings=True).tolist()
        batch_size = 5000
        for i in range(0, len(ids), batch_size):
            self.chroma_client.add(
                ids=ids[i:i+batch_size],
                embeddings=embeddings[i:i+batch_size],
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size]
            )

    def _load_progress_upper_bound(self) -> int | None:
        if self.settings.semantic_chunks_path.exists():
            try:
                chunks = read_json(self.settings.semantic_chunks_path)
                levels = [
                    int(item.get("progress_index", item.get("permission_level", 0)))
                    for item in chunks
                    if isinstance(item, dict)
                ]
                levels = [level for level in levels if level > 0]
                if levels:
                    return max(levels)
            except Exception as exc:
                _debug(f"[debug] Failed to infer max progress from chunks: {exc}")
                return None
        try:
            chapter_estimate = int(
                self.settings.book_manifest_path.exists()
                and read_json(self.settings.book_manifest_path).get("chapter_count_estimate", 0)
                or 0
            )
        except Exception as exc:
            _debug(f"[debug] Failed to infer max progress from manifest: {exc}")
            chapter_estimate = 0
        return chapter_estimate or None

    def _allowed_story_time_order(self, user_level: int) -> int:
        """基于通用边界策略映射允许的叙事阶段。"""
        return self.settings.boundary_policy.max_allowed_story_time_order(
            user_level=user_level,
            progress_upper_bound=self.progress_upper_bound,
        )

    def retrieve(self, query: str, user_level: int, routed_query: Any) -> list[RetrievedChunk]:
        """检索相关文本块。"""
        query_emb = self.encoder.encode([query], normalize_embeddings=True)[0].tolist()
        results = self.chroma_client.query(
            query_embeddings=[query_emb],
            n_results=max(self.settings.retrieval_top_k, self.settings.rerank_top_k),
            where={
                "$and": [
                    {"book_id": {"$eq": self.settings.book_id}},
                    {"visible_from_progress": {"$lte": user_level}},
                    {"story_time_order": {"$lte": self._allowed_story_time_order(user_level)}},
                ]
            },
        )

        retrieved: list[RetrievedChunk] = []
        query_entities = routed_query.entities or extract_entities(query, self.entity_catalog)
        query_entity_set = set(query_entities)
        entity_signal_available = bool(query_entity_set)
        if not entity_signal_available:
            _debug("[debug] Query 未识别到词典实体，启用语义优先降级模式")

        if results["ids"]:
            for i in range(len(results["ids"][0])):
                chunk_text = results["documents"][0][i]
                if entity_signal_available:
                    hits = sum(1 for ent in query_entity_set if ent in chunk_text)
                    entity_score = hits / len(query_entity_set)
                else:
                    entity_score = 0.0
                retrieved.append(
                    RetrievedChunk(
                        chunk_id=results["ids"][0][i],
                        text=chunk_text,
                        permission_level=int(
                            results["metadatas"][0][i].get(
                                "permission_level",
                                results["metadatas"][0][i].get("progress_index", 0),
                            )
                        ),
                        chapter_title=results["metadatas"][0][i]["chapter_title"],
                        story_time_order=int(results["metadatas"][0][i].get("story_time_order", 1)),
                        story_time_anchor=str(results["metadatas"][0][i].get("story_time_anchor", "phase_1")),
                        score=float(results["distances"][0][i]),
                        entity_score=float(entity_score),
                        entity_signal_available=entity_signal_available,
                    )
                )
        return retrieved
