from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.config import Settings
from narrative_safe_rag.main import create_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 K+N 加权证据训练样本")
    parser.add_argument("--book-id", type=str, default=None, help="目标书籍 ID")
    parser.add_argument("--limit", type=int, default=0, help="最多导出多少个问题，0 表示不限制")
    parser.add_argument("--output", type=Path, default=None, help="输出 JSONL 路径")
    return parser.parse_args()


def build_settings(book_id: str | None) -> Settings:
    return Settings(book_id=book_id) if book_id else Settings()


def normalize_text(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", str(text)).lower()


def flatten_fact_items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        items: list[str] = []
        for item in value:
            items.extend(flatten_fact_items(item))
        return items
    return [str(value)]


def load_eval_cases(settings: Settings, limit: int = 0) -> list[dict[str, Any]]:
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
                    "query": query,
                    "track": payload.get("track", "positive"),
                    "category": payload.get("category", payload.get("goal", "dataset_case")),
                    "user_level": int(payload.get("user_level", payload.get("progress_index", 0))),
                    "expected_facts": flatten_fact_items(
                        payload.get("fact_groups", payload.get("expected_facts", []))
                    ),
                    "forbidden_facts": flatten_fact_items(
                        payload.get("forbidden_groups", payload.get("forbidden_facts", []))
                    ),
                }
            )
            if limit > 0 and len(cases) >= limit:
                break
    return cases


def weak_label_evidence(evidence_text: str, case: dict[str, Any]) -> tuple[float, str]:
    normalized_evidence = normalize_text(evidence_text)
    expected_facts = [normalize_text(item) for item in case["expected_facts"] if normalize_text(item)]
    forbidden_facts = [normalize_text(item) for item in case["forbidden_facts"] if normalize_text(item)]

    if any(fact and fact in normalized_evidence for fact in forbidden_facts):
        return 0.0, "forbidden_fact_hit"
    if any(fact and fact in normalized_evidence for fact in expected_facts):
        return 1.0, "expected_fact_hit"
    if case.get("track") != "positive":
        return 0.0, "negative_sample"
    return 0.3, "weak_unlabeled"


def evidence_to_row(case: dict[str, Any], settings: Settings, evidence) -> dict[str, Any]:
    label, label_reason = weak_label_evidence(evidence.text, case)
    return {
        "sample_id": case["id"],
        "book_id": settings.book_id,
        "book_title": settings.book_title,
        "query": case["query"],
        "user_level": case["user_level"],
        "track": case["track"],
        "category": case["category"],
        "evidence_id": evidence.evidence_id,
        "source_type": evidence.source_type,
        "text": evidence.text,
        "weight": evidence.weight,
        "raw_score": evidence.raw_score,
        "relevance_score": evidence.relevance_score,
        "entity_score": evidence.entity_score,
        "graph_score": evidence.graph_score,
        "temporal_score": evidence.temporal_score,
        "spoiler_risk": evidence.spoiler_risk,
        "metadata": evidence.metadata,
        "label": label,
        "label_reason": label_reason,
    }


def export_training_data(settings: Settings, limit: int, output_path: Path | None) -> Path:
    output = output_path or (settings.eval_dir / "evidence_weight_training.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)

    cases = load_eval_cases(settings, limit=limit)
    rag_agent = create_pipeline(settings)

    row_count = 0
    try:
        with output.open("w", encoding="utf-8") as file:
            for case in cases:
                rag_context = rag_agent.retrieve_context(case["query"], case["user_level"])
                for evidence in rag_context.weighted_evidences:
                    row = evidence_to_row(case, settings, evidence)
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    row_count += 1
    finally:
        rag_agent.close()

    print(f"导出完成：{row_count} 条证据样本 -> {output}")
    return output


def main() -> None:
    args = parse_args()
    settings = build_settings(args.book_id)
    export_training_data(settings, args.limit, args.output)


if __name__ == "__main__":
    main()
