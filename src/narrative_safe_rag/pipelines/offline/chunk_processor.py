"""动态语义分块与时间线推断。"""

from __future__ import annotations

from ...diagnostics import debug_log as _debug
from ...domain.common import (
    ChunkRecord,
    build_entity_catalog,
    cosine_similarity,
    extract_entities,
    read_text,
    split_into_chapters,
    split_into_paragraphs,
    write_json,
)
from ...config import Settings
from ...infrastructure.llm_services import load_sentence_transformer


class SemanticChunkProcessor:
    """语义分块处理器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.encoder = load_sentence_transformer(self.settings.embedding_model_name)

    def process(self) -> list[ChunkRecord]:
        """处理全文，生成语义分块。"""
        if not self.settings.raw_text_path.exists():
            raise FileNotFoundError(
                f"未找到原始语料文件：{self.settings.raw_text_path}。"
                "请将小说文本放入对应书籍工作区的 raw/content.txt，"
                "或为默认书籍保留兼容路径。"
            )
        _debug(f"[debug] 开始读取全量语料: {self.settings.raw_text_path}")
        text = read_text(self.settings.raw_text_path)
        chapters = split_into_chapters(
            text,
            self.settings.book_config_payload.get("chapter_patterns"),
        )
        _debug(f"[debug] 识别到章节数: {len(chapters)}，开始本地语义分块...")
        chunks: list[ChunkRecord] = []
        total_chapters = max(len(chapters), 1)

        for chapter_index, chapter_title, chapter_text in chapters:
            _debug(f"[debug] 正在处理: {chapter_title}...")
            paragraphs = split_into_paragraphs(chapter_text)
            if not paragraphs:
                continue

            # 本地向量计算
            paragraph_vectors = self.encoder.encode(paragraphs, normalize_embeddings=True)

            current_parts = [paragraphs[0]]
            for index in range(1, len(paragraphs)):
                similarity = cosine_similarity(paragraph_vectors[index - 1], paragraph_vectors[index])
                candidate_text = "\n".join(current_parts + [paragraphs[index]])

                if (
                    similarity > self.settings.semantic_threshold
                    and len(candidate_text) <= self.settings.max_chunk_chars
                ):
                    current_parts.append(paragraphs[index])
                else:
                    chunks.append(
                        self._build_chunk(
                            chapter_title,
                            chapter_index,
                            current_parts,
                            len(chunks) + 1,
                            total_chapters,
                        )
                    )
                    current_parts = [paragraphs[index]]

            if current_parts:
                chunks.append(
                    self._build_chunk(
                        chapter_title,
                        chapter_index,
                        current_parts,
                        len(chunks) + 1,
                        total_chapters,
                    )
                )

        # 设置前后链接
        for i in range(len(chunks)):
            chunks[i].prev_chunk_id = chunks[i - 1].chunk_id if i > 0 else None
            chunks[i].next_chunk_id = chunks[i + 1].chunk_id if i < len(chunks) - 1 else None

        write_json(self.settings.semantic_chunks_path, [chunk.to_dict() for chunk in chunks])
        write_json(self.settings.entity_catalog_path, build_entity_catalog(chunks))
        _debug(f"[debug] 全量处理完成，共生成 {len(chunks)} 个语义 Chunk")
        return chunks

    def _build_chunk(
        self,
        chapter_title: str,
        chapter_index: int,
        parts: list[str],
        chunk_index: int,
        total_chapters: int,
    ) -> ChunkRecord:
        """构建文本块。"""
        text = "\n".join(parts).strip()
        story_time_anchor, story_time_order, temporal_confidence = self._infer_story_time(
            chapter_index,
            total_chapters,
            text,
        )
        entities = extract_entities(text)
        return ChunkRecord(
            book_id=self.settings.book_id,
            chunk_id=f"chunk-{chunk_index:04d}",
            chapter_title=chapter_title,
            chapter_index=int(chapter_index),
            progress_index=int(chapter_index),
            visible_from_progress=int(chapter_index),
            visible_to_progress=int(chapter_index),
            text=text,
            entities=entities,
            paragraph_count=len(parts),
            char_count=len(text),
            story_time_anchor=story_time_anchor,
            story_time_order=story_time_order,
            temporal_confidence=temporal_confidence,
            scene_tags=self._infer_scene_tags(text, entities),
        )

    def _infer_story_time(
        self,
        chapter_index: int,
        total_chapters: int,
        text: str,
    ) -> tuple[str, int, float]:
        """推断通用叙事时间锚点。"""
        return self.settings.boundary_policy.infer_story_time(
            chapter_index=chapter_index,
            total_chapters=total_chapters,
            text=text,
        )

    @staticmethod
    def _infer_scene_tags(text: str, entities: list[str]) -> list[str]:
        tags: list[str] = []
        if "“" in text or '"' in text:
            tags.append("dialogue")
        if len(entities) >= 2:
            tags.append("multi_entity")
        if any(token in text for token in ("打", "杀", "追", "逃", "冲", "抓")):
            tags.append("action")
        if any(token in text for token in ("想", "觉得", "怀疑", "认为", "回忆")):
            tags.append("inner_state")
        return tags or ["narrative"]


def run_semantic_chunking() -> list[ChunkRecord]:
    """运行语义分块处理。"""
    return SemanticChunkProcessor().process()
