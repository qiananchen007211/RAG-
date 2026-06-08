"""向量化入库。"""

from __future__ import annotations

import os

from ...diagnostics import debug_log as _debug
from ...domain.common import read_json
from ...config import Settings
from ...infrastructure.chroma_client import ChromaClient
from ...infrastructure.llm_services import load_sentence_transformer


class VectorDBBuilder:
    """向量库构建器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.encoder = load_sentence_transformer(self.settings.embedding_model_name)
        self.chroma_client = ChromaClient(self.settings)

    def build(self) -> int:
        """构建向量库。"""
        chunks = read_json(self.settings.semantic_chunks_path)

        # 删除旧集合
        self.chroma_client.delete_collection()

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

        _debug(f"[debug] 正在为 {len(documents)} 个 Chunk 生成本地向量并入库...")
        embeddings = self.encoder.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=os.getenv("KBRAG_VERBOSE", "0") == "1",
        ).tolist()

        # 分批写入 ChromaDB，防止超过 5461 的批次限制
        batch_size = 5000
        for i in range(0, len(ids), batch_size):
            self.chroma_client.add(
                ids=ids[i:i+batch_size],
                embeddings=embeddings[i:i+batch_size],
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size]
            )
            _debug(f"  - 向量入库进度: {min(i+batch_size, len(ids))}/{len(ids)}")

        return len(ids)


def run_vector_db_build() -> int:
    """运行向量库构建。"""
    return VectorDBBuilder().build()
