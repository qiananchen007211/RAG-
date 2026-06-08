"""Neo4j 时序属性图谱交互客户端。"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Neo4j 图数据库客户端封装。"""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._driver = None
        self._available: bool | None = None  # None = not checked yet

    @property
    def driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
        return self._driver

    def _check_available(self, strict: bool = False) -> bool:
        """检查 Neo4j 是否可达。"""
        if self._available is not None:
            if strict and not self._available:
                raise RuntimeError("Neo4j 当前不可用，请先启动服务并检查连接配置。")
            return self._available
        try:
            self.driver.verify_connectivity()
            self._available = True
        except Exception as e:
            logger.warning("Neo4j 不可用 (%s)，图谱查询将返回空结果。", e)
            self._available = False
            self.close()
            if strict:
                raise RuntimeError(f"Neo4j 不可用，请先启动服务并检查配置：{e}") from e
        return self._available

    def ensure_available(self) -> None:
        """确保 Neo4j 可用，不可用时直接抛错。"""
        self._check_available(strict=True)

    def close(self) -> None:
        """关闭数据库连接。"""
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def run_query(self, query: str, **parameters) -> list[dict[str, Any]]:
        """执行 Cypher 查询并返回结果。Neo4j 不可用时返回空列表。"""
        if not self._check_available():
            return []
        try:
            with self.driver.session() as session:
                result = session.run(query, **parameters)
                return [dict(record) for record in result]
        except Exception as e:
            logger.warning("Neo4j 查询失败: %s", e)
            return []

    def execute_write(self, query: str, **parameters) -> None:
        """执行写入操作。"""
        if not self._check_available():
            return
        with self.driver.session() as session:
            session.run(query, **parameters)

    def clear_book(self, book_id: str) -> None:
        """Delete graph data scoped to one book_id."""
        if not self._check_available():
            return
        try:
            with self.driver.session() as session:
                while True:
                    result = session.run(
                        "MATCH (n {book_id: $book_id}) "
                        "WITH n LIMIT 500 DETACH DELETE n RETURN count(*) as deleted",
                        book_id=book_id,
                    )
                    deleted = result.single()["deleted"]
                    if deleted == 0:
                        break
        except Exception as e:
            logger.warning("Neo4j book scoped clear failed: %s", e)

    def clear_all(self) -> None:
        """清空所有数据（分批删除，避免内存溢出）。"""
        if not self._check_available():
            return
        try:
            with self.driver.session() as session:
                while True:
                    result = session.run("MATCH (n) WITH n LIMIT 500 DETACH DELETE n RETURN count(*) as deleted")
                    deleted = result.single()["deleted"]
                    if deleted == 0:
                        break
        except Exception as e:
            logger.warning("Neo4j 清空数据失败: %s", e)
