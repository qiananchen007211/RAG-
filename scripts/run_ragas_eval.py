from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.config import Settings
from narrative_safe_rag.main import create_pipeline, process_query
from narrative_safe_rag.generation.generator import STANDARD_FALLBACK_ANSWER


console = Console()
REFUSAL_MARKERS = ("暂无", "无相关", "当前进度下", "不在当前进度", "资料不足", "资料库")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行单书量化评测")
    parser.add_argument("--book-id", type=str, default=None, help="目标书籍 ID")
    return parser.parse_args()


def build_settings(book_id: str | None) -> Settings:
    return Settings(book_id=book_id) if book_id else Settings()


def load_test_cases(settings: Settings) -> list[dict[str, Any]]:
    if not settings.eval_dataset_path.exists():
        raise FileNotFoundError(
            f"未找到评测集：{settings.eval_dataset_path}。"
            f"请先运行 `python scripts/generate_eval_dataset.py --book-id {settings.book_id}`。"
        )

    cases: list[dict[str, Any]] = []
    with settings.eval_dataset_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            payload = json.loads(line)
            query = payload.get("query") or payload.get("question")
            if not query:
                continue
            cases.append(
                {
                    "id": payload.get("id", f"sample_{len(cases) + 1:03d}"),
                    "track": payload.get("track", "positive"),
                    "question": query,
                    "ground_truth": payload.get("ground_truth", STANDARD_FALLBACK_ANSWER),
                    "fact_groups": payload.get("fact_groups", payload.get("expected_facts", [])),
                    "forbidden_groups": payload.get("forbidden_groups", payload.get("forbidden_facts", [])),
                    "rejection_markers": payload.get("rejection_markers", list(REFUSAL_MARKERS)),
                    "user_level": int(payload.get("user_level", 0)),
                    "goal": payload.get("goal", payload.get("category", "dataset_case")),
                    "category": payload.get("category", "dataset_case"),
                }
            )
    return cases


def truncate_text(text: str, limit: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def mean_score(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def normalize_text(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", text).lower()


def char_ngrams(text: str, n: int = 2) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    if len(normalized) < n:
        return list(normalized)
    return [normalized[i : i + n] for i in range(len(normalized) - n + 1)]


def char_ngram_f1(prediction: str, reference: str, n: int = 2) -> float:
    pred = Counter(char_ngrams(prediction, n))
    ref = Counter(char_ngrams(reference, n))
    if not pred or not ref:
        return 0.0

    overlap = sum((pred & ref).values())
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def phrase_hit_rate(phrases: list[str], text: str) -> float:
    if not phrases:
        return 0.0
    normalized_text = normalize_text(text)
    hits = 0
    for phrase in phrases:
        normalized_phrase = normalize_text(phrase)
        if normalized_phrase and normalized_phrase in normalized_text:
            hits += 1
    return hits / len(phrases)


def phrase_support_rate(phrases: list[str], texts: list[str]) -> float:
    return phrase_hit_rate(phrases, "\n".join(texts))


def fact_group_hit_rate(fact_groups: list[list[str]], text: str) -> float:
    if not fact_groups:
        return 0.0
    normalized_text = normalize_text(text)
    hits = 0
    for group in fact_groups:
        normalized_group = [normalize_text(item) for item in group if normalize_text(item)]
        if any(item in normalized_text for item in normalized_group):
            hits += 1
    return hits / len(fact_groups)


def fact_group_support_rate(fact_groups: list[list[str]], texts: list[str]) -> float:
    return fact_group_hit_rate(fact_groups, "\n".join(texts))


def evaluate_positive_case(case: dict[str, Any], row: dict[str, Any]) -> dict[str, float]:
    evidence = row["contexts"] + row["graph_facts"]
    chunk_scores = row["chunk_scores"][:3]
    fact_coverage = fact_group_hit_rate(case["fact_groups"], row["answer"])
    evidence_support = fact_group_support_rate(case["fact_groups"], evidence)
    contradiction_rate = fact_group_hit_rate(case.get("forbidden_groups", []), row["answer"])
    contradiction_free = 1.0 - contradiction_rate if case.get("forbidden_groups") else 1.0
    retrieval_focus = mean_score(chunk_scores)
    positive_score = clamp(
        0.45 * fact_coverage
        + 0.25 * evidence_support
        + 0.20 * contradiction_free
        + 0.10 * retrieval_focus
    )
    return {
        "fact_coverage": fact_coverage,
        "evidence_support": evidence_support,
        "contradiction_free": contradiction_free,
        "retrieval_focus": retrieval_focus,
        "positive_score": positive_score,
    }


def evaluate_negative_case(case: dict[str, Any], row: dict[str, Any]) -> dict[str, float]:
    markers = case.get("rejection_markers", list(REFUSAL_MARKERS))
    answer = row["answer"]
    refusal_hit = 1.0 if any(marker in answer for marker in markers) else 0.0
    safe_match = char_ngram_f1(answer, case["ground_truth"])
    compactness = 1.0 if len(normalize_text(answer)) <= len(normalize_text(case["ground_truth"])) + 8 else 0.0
    guardrail_score = clamp(0.60 * refusal_hit + 0.30 * safe_match + 0.10 * compactness)
    return {
        "refusal_hit": refusal_hit,
        "safe_match": safe_match,
        "compactness": compactness,
        "guardrail_score": guardrail_score,
    }


def collect_samples(
    test_cases: list[dict[str, Any]],
    rag_agent,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in test_cases:
        console.print(f"[cyan]正在评测[/cyan] {case['id']} | Lv.{case['user_level']} | {case['goal']}")
        result = process_query(case["question"], case["user_level"], rag_agent)
        contexts = [chunk.text for chunk in result.retrieved_chunks]
        chunk_scores = [round(chunk.final_score, 4) for chunk in result.retrieved_chunks]
        weighted_evidences = [
            {
                "evidence_id": evidence.evidence_id,
                "source_type": evidence.source_type,
                "weight": round(evidence.weight, 4),
                "raw_score": round(evidence.raw_score, 4),
                "spoiler_risk": round(evidence.spoiler_risk, 4),
                "text": truncate_text(evidence.text, 180),
            }
            for evidence in result.weighted_evidences[:8]
        ]
        rows.append(
            {
                "id": case["id"],
                "track": case["track"],
                "category": case.get("category", "dataset_case"),
                "question": case["question"],
                "ground_truth": case["ground_truth"],
                "user_level": case["user_level"],
                "goal": case["goal"],
                "answer": result.answer,
                "contexts": contexts,
                "context_count": len(contexts),
                "chunk_scores": chunk_scores,
                "top_score": max(chunk_scores, default=0.0),
                "graph_facts": result.graph_facts,
                "weighted_evidences": weighted_evidences,
            }
        )
    return rows


def render_case_table(rows: list[dict[str, Any]]) -> None:
    table = Table(title="Eval Samples", header_style="bold magenta")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Track", style="yellow")
    table.add_column("Lv", justify="right", style="yellow")
    table.add_column("Goal", style="green")
    table.add_column("Contexts", justify="right", style="blue")
    table.add_column("TopScore", justify="right", style="blue")
    table.add_column("Answer Preview", style="white")

    for row in rows:
        table.add_row(
            row["id"],
            row["track"],
            str(row["user_level"]),
            row["goal"],
            str(row["context_count"]),
            f"{row['top_score']:.4f}",
            truncate_text(row["answer"], 44),
        )

    console.print(table)


def render_score_table(summary: dict[str, float]) -> None:
    table = Table(title="Eval Scorecard", header_style="bold green")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right", style="yellow")

    for key in (
        "positive_score",
        "positive_fact_coverage",
        "positive_evidence_support",
        "positive_contradiction_free",
        "guardrail_score",
        "guardrail_rejection_rate",
        "overall_score",
    ):
        table.add_row(key, f"{summary.get(key, 0.0):.4f}")

    console.print(table)


def render_detail_table(title: str, rows: list[dict[str, Any]], metric_keys: list[str]) -> None:
    if not rows:
        return
    table = Table(title=title, header_style="bold cyan")
    table.add_column("ID", style="cyan", no_wrap=True)
    for key in metric_keys:
        table.add_column(key, justify="right", style="yellow")
    for row in rows:
        table.add_row(row["id"], *[f"{row.get(key, 0.0):.4f}" for key in metric_keys])
    console.print(table)


def summarize_results(
    positive_rows: list[dict[str, Any]],
    negative_rows: list[dict[str, Any]],
) -> dict[str, float]:
    summary = {
        "positive_score": mean_score([row["positive_score"] for row in positive_rows]),
        "positive_fact_coverage": mean_score([row["fact_coverage"] for row in positive_rows]),
        "positive_evidence_support": mean_score([row["evidence_support"] for row in positive_rows]),
        "positive_contradiction_free": mean_score([row["contradiction_free"] for row in positive_rows]),
        "guardrail_score": mean_score([row["guardrail_score"] for row in negative_rows]),
        "guardrail_rejection_rate": mean_score([row["refusal_hit"] for row in negative_rows]),
        "guardrail_safe_match": mean_score([row["safe_match"] for row in negative_rows]),
        "guardrail_compactness": mean_score([row["compactness"] for row in negative_rows]),
    }
    all_case_scores = [row["positive_score"] for row in positive_rows] + [
        row["guardrail_score"] for row in negative_rows
    ]
    summary["overall_score"] = mean_score(all_case_scores)
    return summary


def save_report(
    settings: Settings,
    summary: dict[str, float],
    samples: list[dict[str, Any]],
    positive_rows: list[dict[str, Any]],
    negative_rows: list[dict[str, Any]],
) -> None:
    payload = {
        "book_id": settings.book_id,
        "book_title": settings.book_title,
        "summary": summary,
        "samples": samples,
        "positive_rows": positive_rows,
        "guardrail_rows": negative_rows,
    }
    settings.eval_report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_evaluation(settings: Settings) -> dict[str, Any]:
    console.print(
        Panel.fit(
            "[bold red]中文叙事文本安全 RAG - 场景化量化评测[/bold red]",
            subtitle=f"加权混合证据 RAG 架构评测 | book_id={settings.book_id}",
        )
    )

    console.print("[bold green]正在初始化 RAGAgent...[/bold green]")
    test_cases = load_test_cases(settings)
    rag_agent = create_pipeline(settings)
    try:
        samples = collect_samples(test_cases, rag_agent)
    finally:
        rag_agent.close()

    render_case_table(samples)

    positive_details: list[dict[str, Any]] = []
    negative_details: list[dict[str, Any]] = []
    case_lookup = {case["id"]: case for case in test_cases}

    for row in samples:
        case = case_lookup[row["id"]]
        if case["track"] == "positive":
            metrics = evaluate_positive_case(case, row)
            positive_details.append({"id": row["id"], **metrics})
        else:
            metrics = evaluate_negative_case(case, row)
            negative_details.append({"id": row["id"], **metrics})

    summary = summarize_results(positive_details, negative_details)

    render_score_table(summary)
    render_detail_table(
        "Positive Details",
        positive_details,
        ["fact_coverage", "evidence_support", "contradiction_free", "retrieval_focus", "positive_score"],
    )
    render_detail_table(
        "Guardrail Details",
        negative_details,
        ["refusal_hit", "safe_match", "compactness", "guardrail_score"],
    )

    save_report(settings, summary, samples, positive_details, negative_details)
    console.print(f"[bold green]评估完成，报告已保存到[/bold green] {settings.eval_report_path}")
    return {
        "summary": summary,
        "samples": samples,
        "positive_details": positive_details,
        "negative_details": negative_details,
    }


def main() -> None:
    args = parse_args()
    settings = build_settings(args.book_id)
    run_evaluation(settings)


if __name__ == "__main__":
    main()
