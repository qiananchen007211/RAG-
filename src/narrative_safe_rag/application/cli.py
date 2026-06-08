"""Narrative CLI terminal interaction and retrieval rendering."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from .rag_agent import RAGAgent
from ..config import Settings


class NarrativeCLI:
    """Interactive CLI for the narrative-safe RAG pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.console = Console()
        self.current_level = 1
        self.rag_agent = RAGAgent(self.settings)

    def run(self) -> None:
        self.console.print("[bold green]中文叙事文本安全 RAG CLI[/bold green]")
        self.console.print(f"当前作品：{self.settings.book_title}")
        self.console.print("输入 `/set 15` 修改阅读进度，输入 `/exit` 退出。")

        try:
            while True:
                user_input = self.console.input(
                    f"[bold cyan][{self.settings.book_title} Lv.{self.current_level}] >>> [/bold cyan]"
                ).strip()
                if not user_input:
                    continue
                if user_input in {"/exit", "/quit"}:
                    break
                if user_input.startswith("/set "):
                    self._set_level(user_input)
                    continue

                try:
                    result = self._process_query(user_input)
                    self.console.print(f"\n[bold yellow]回答：[/bold yellow]{result['answer']}\n")
                    self._render_retrieval_table(result)
                except Exception as exc:
                    self.console.print(f"[red]本次提问处理失败：{exc}[/red]")
        finally:
            self.rag_agent.close()

    def _process_query(self, query: str) -> dict:
        rag_result = self.rag_agent.process(query, self.current_level)
        return {
            "answer": rag_result.answer,
            "retrieved_chunks": rag_result.retrieved_chunks,
            "graph_facts": rag_result.graph_facts,
        }

    def _set_level(self, user_input: str) -> None:
        try:
            self.current_level = max(0, int(user_input.split(maxsplit=1)[1]))
            self.console.print(f"当前阅读进度已切换到 {self.current_level}。")
        except (IndexError, ValueError):
            self.console.print("[red]命令格式错误，请使用 /set 15[/red]")

    def _render_retrieval_table(self, result: dict) -> None:
        table = Table(title="Top-3 检索结果")
        table.add_column("Chunk ID", overflow="fold")
        table.add_column("来源章节")
        table.add_column("Cross Score")
        table.add_column("Final Score")
        table.add_column("图谱事实", overflow="fold")

        facts = "\n".join(result.get("graph_facts", [])) or "-"
        for chunk in result.get("retrieved_chunks", [])[:3]:
            table.add_row(
                chunk.chunk_id,
                f"{chunk.chapter_title} (Lv.{chunk.permission_level})",
                f"{chunk.cross_score:.4f}",
                f"{chunk.final_score:.4f}",
                facts,
            )

        self.console.print(table)


def run_cli() -> None:
    NarrativeCLI().run()


__all__ = ["NarrativeCLI", "run_cli"]
