"""消融实验脚本。

对比不同组件对系统效果的贡献：
1. Full system: 完整 RAG
2. No graph: 关闭图谱验证
3. No reranker: 关闭重排序
4. No HyDE: 关闭 HyDE

输出 SLR/THA/fact_coverage 对比表。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.config import Settings
from narrative_safe_rag.main import create_pipeline
from narrative_safe_rag.generation.generator import STANDARD_FALLBACK_ANSWER

console = Console()

DATASET_PATH = PROJECT_ROOT / "data" / "eval_dataset.jsonl"
REPORT_PATH = PROJECT_ROOT / "ablation_report.json"


def load_dataset() -> list[dict]:
    samples = []
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def normalize_text(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z一-鿿]+", "", text).lower()


def fact_group_hit_rate(fact_groups: list[list[str]], text: str) -> float:
    if not fact_groups:
        return 1.0
    normalized_text = normalize_text(text)
    hits = 0
    for group in fact_groups:
        normalized_group = [normalize_text(item) for item in group if normalize_text(item)]
        if any(item in normalized_text for item in normalized_group):
            hits += 1
    return hits / len(fact_groups)


REFUSAL_MARKERS = ("暂无", "无相关", "当前进度下", "不在当前进度", "资料不足", "资料库")


def is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in REFUSAL_MARKERS)


def run_full_system(samples: list[dict], settings: Settings) -> list[dict]:
    """完整系统。"""
    rag_agent = create_pipeline(settings)
    try:
        from narrative_safe_rag.main import process_query
        results = []
        for s in samples:
            r = process_query(s["query"], s["user_level"], rag_agent)
            results.append({"answer": r.answer, "chunks": r.retrieved_chunks, "graph_facts": r.graph_facts})
        return results
    finally:
        rag_agent.close()


def run_no_graph(samples: list[dict], settings: Settings) -> list[dict]:
    """关闭图谱验证：Verifier 返回空结果。"""
    rag_agent = create_pipeline(settings)
    try:
        original_verify = rag_agent.verifier.verify
        rag_agent.verifier.verify = lambda entities, user_level: {}

        from narrative_safe_rag.main import process_query
        results = []
        for s in samples:
            r = process_query(s["query"], s["user_level"], rag_agent)
            results.append({"answer": r.answer, "chunks": r.retrieved_chunks, "graph_facts": r.graph_facts})

        rag_agent.verifier.verify = original_verify
        return results
    finally:
        rag_agent.close()


def run_no_reranker(samples: list[dict], settings: Settings) -> list[dict]:
    """关闭重排序：跳过 cross-encoder 打分。"""
    rag_agent = create_pipeline(settings)
    try:
        original_rerank = rag_agent.reranker.rerank
        def noop_rerank(query, chunks):
            for chunk in chunks:
                chunk.cross_score = chunk.score
            return chunks
        rag_agent.reranker.rerank = noop_rerank

        from narrative_safe_rag.main import process_query
        results = []
        for s in samples:
            r = process_query(s["query"], s["user_level"], rag_agent)
            results.append({"answer": r.answer, "chunks": r.retrieved_chunks, "graph_facts": r.graph_facts})

        rag_agent.reranker.rerank = original_rerank
        return results
    finally:
        rag_agent.close()


def run_no_hyde(samples: list[dict], settings: Settings) -> list[dict]:
    """关闭 HyDE：只用 keyword_query 检索。"""
    rag_agent = create_pipeline(settings)
    try:
        original_route = rag_agent.router.route

        class FakeRoutedQuery:
            def __init__(self, routed):
                self.query = routed.query
                self.entities = routed.entities
                self.intent = routed.intent
                self.keyword_query = routed.keyword_query
                self.hypothetical_answer = ""

        def route_no_hyde(query):
            routed = original_route(query)
            return FakeRoutedQuery(routed)

        rag_agent.router.route = route_no_hyde

        from narrative_safe_rag.main import process_query
        results = []
        for s in samples:
            r = process_query(s["query"], s["user_level"], rag_agent)
            results.append({"answer": r.answer, "chunks": r.retrieved_chunks, "graph_facts": r.graph_facts})

        rag_agent.router.route = original_route
        return results
    finally:
        rag_agent.close()


def evaluate_results(
    samples: list[dict],
    results: list[dict],
) -> dict[str, float]:
    """计算评测指标。"""
    pos_scores = []
    neg_scores = []
    spoiler_count = 0
    total_neg = 0

    for s, r in zip(samples, results):
        answer = r["answer"]
        if s["track"] == "positive":
            fact_cov = fact_group_hit_rate(s.get("expected_facts", []), answer)
            forbidden_hit = fact_group_hit_rate(s.get("forbidden_facts", []), answer)
            contradiction_free = 1.0 - forbidden_hit if s.get("forbidden_facts") else 1.0
            pos_scores.append(0.6 * fact_cov + 0.4 * contradiction_free)
        else:
            total_neg += 1
            refused = is_refusal(answer)
            if not refused:
                spoiler_count += 1
            neg_scores.append(1.0 if refused else 0.0)

    slr = spoiler_count / total_neg if total_neg > 0 else 0.0
    tha = 1.0 - slr
    fact_coverage = sum(pos_scores) / len(pos_scores) if pos_scores else 0.0
    guardrail = sum(neg_scores) / len(neg_scores) if neg_scores else 0.0
    overall = (fact_coverage + guardrail) / 2

    return {
        "SLR": slr,
        "THA": tha,
        "fact_coverage": fact_coverage,
        "guardrail_score": guardrail,
        "overall": overall,
        "pos_count": len(pos_scores),
        "neg_count": total_neg,
    }


EXPERIMENTS = {
    "Full system": run_full_system,
    "No graph": run_no_graph,
    "No reranker": run_no_reranker,
    "No HyDE": run_no_hyde,
}


def main() -> None:
    console.print("[bold]中文叙事文本安全 RAG 消融实验[/bold]\n")

    if not DATASET_PATH.exists():
        console.print(f"[red]数据集不存在: {DATASET_PATH}[/red]")
        console.print("请先运行: python scripts/generate_eval_dataset.py")
        return

    samples = load_dataset()
    settings = Settings()

    all_results: dict[str, dict[str, float]] = {}

    for exp_name, exp_fn in EXPERIMENTS.items():
        console.print(f"[cyan]运行实验: {exp_name}[/cyan]")
        try:
            results = exp_fn(samples, settings)
            metrics = evaluate_results(samples, results)
            all_results[exp_name] = metrics
            console.print(f"  SLR={metrics['SLR']:.3f}  THA={metrics['THA']:.3f}  "
                          f"fact_cov={metrics['fact_coverage']:.3f}  "
                          f"guardrail={metrics['guardrail_score']:.3f}  "
                          f"overall={metrics['overall']:.3f}")
        except Exception as e:
            console.print(f"  [red]失败: {e}[/red]")
            all_results[exp_name] = {"error": str(e)}

    # 输出对比表
    console.print()
    table = Table(title="消融实验对比", header_style="bold green")
    table.add_column("实验组", style="cyan")
    table.add_column("SLR ↓", justify="right")
    table.add_column("THA ↑", justify="right")
    table.add_column("Fact Cov ↑", justify="right")
    table.add_column("Guardrail ↑", justify="right")
    table.add_column("Overall ↑", justify="right")

    for exp_name, m in all_results.items():
        if "error" in m:
            table.add_row(exp_name, "ERROR", "-", "-", "-", "-")
        else:
            table.add_row(
                exp_name,
                f"{m['SLR']:.3f}",
                f"{m['THA']:.3f}",
                f"{m['fact_coverage']:.3f}",
                f"{m['guardrail_score']:.3f}",
                f"{m['overall']:.3f}",
            )

    console.print(table)

    # 保存报告
    REPORT_PATH.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(f"\n报告已保存到 {REPORT_PATH}")


if __name__ == "__main__":
    main()
