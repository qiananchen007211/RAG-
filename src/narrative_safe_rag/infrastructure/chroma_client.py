"""ChromaDB 向量库交互客户端。"""

from __future__ import annotations

import logging
import shutil
from typing import Any

import chromadb

logger = logging.getLogger(__name__)


class ChromaClient:
    """ChromaDB 向量库客户端封装。"""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._client = None
        self._collection = None
        self._should_bootstrap = False

    @property
    def client(self):
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            self._init_collection()
        return self._collection

    @property
    def should_bootstrap(self) -> bool:
        return self._should_bootstrap

    def _init_collection(self) -> None:
        """初始化或获取集合。HNSW 索引损坏时删除整个 DB 目录重建。"""
        try:
            candidate = self.client.get_collection(self.settings.chroma_collection_name)
            cnt = candidate.count()
            self._collection = candidate
            if cnt == 0:
                self._should_bootstrap = True
        except Exception as exc:
            # HNSW 索引损坏，删除整个目录并重建
            logger.warning("ChromaDB collection unavailable; deleting and rebuilding. error=%s", exc)
            self._client = None
            db_path = self.settings.chroma_dir
            if db_path.exists():
                shutil.rmtree(db_path, ignore_errors=True)
            self._client = chromadb.PersistentClient(path=str(db_path))
            self._collection = self._client.get_or_create_collection(self.settings.chroma_collection_name)
            self._should_bootstrap = True

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """查询向量库。"""
        return self.collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
        )

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """添加文档到向量库。"""
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def delete_collection(self) -> None:
        """删除集合。"""
        try:
            self.client.delete_collection(name=self.settings.chroma_collection_name)
        except Exception as exc:
            logger.debug("Chroma collection delete skipped: %s", exc)
