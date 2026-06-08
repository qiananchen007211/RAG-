from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.config import Settings
from narrative_safe_rag.eval_dataset_builder import (
    generate_extreme_eval_samples,
    generate_standard_eval_samples,
    update_eval_manifest,
    write_jsonl,
)
from run_ragas_eval import run_evaluation as run_standard_evaluation
from run_extreme_eval import run_extreme_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行跨书聚合评测")
    parser.add_argument("--book-id", action="append", dest="book_ids", default=None, help="指定一个或多个 book_id")
    parser.add_argument("--include-extreme", action="store_true", help="同时运行极限盲测")
    parser.add_argument("--generate-missing", action="store_true", help="若缺少数据集则自动生成")
    parser.add_argument("--extreme-num", type=int, default=0, help="极限盲测采样条数（0=全部）")
    return parser.parse_args()


def discover_book_ids(project_root: Path) -> list[str]:
    books_root = project_root / "data" / "books"
    if not books_root.exists():
        return []
    return sorted(path.name for path in books_root.iterdir() if path.is_dir())


def ensure_standard_dataset(settings: Settings) -> None:
    if settings.eval_dataset_path.exists():
        return
    samples = generate_standard_eval_samples(settings)
    positive_count = sum(1 for sample in samples if sample["track"] == "positive")
    negative_count = len(samples) - positive_count
    write_jsonl(settings.eval_dataset_path, samples)
    update_eval_manifest(
        settings,
        "eval_dataset",
        len(samples),
        {
            "path": str(settings.eval_dataset_path),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "seed": 42,
        },
    )


def ensure_extreme_dataset(settings: Settings) -> None:
    if settings.extreme_eval_dataset_path.exists():
        return
    samples = generate_extreme_eval_samples(settings)
    positive_count = sum(1 for sample in samples if sample["track"] == "positive")
    negative_count = len(samples) - positive_count
    write_jsonl(settings.extreme_eval_dataset_path, samples)
    update_eval_manifest(
        settings,
        "extreme_eval_dataset",
        len(samples),
        {
            "path": str(settings.extreme_eval_dataset_path),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "seed": 42,
        },
    )


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def main() -> None:
    args = parse_args()
    book_ids = args.book_ids or discover_book_ids(PROJECT_ROOT)
    if not book_ids:
        raise SystemExit("未发现任何 book_id，请先准备 data/books/<book_id>/ 工作区。")

    aggregate_rows: list[dict[str, Any]] = []
    for book_id in book_ids:
        settings = Settings(book_id=book_id)
        if args.generate_missing:
            ensure_standard_dataset(settings)
            if args.include_extreme:
                ensure_extreme_dataset(settings)

        standard_report = run_standard_evaluation(settings)
        row = {
            "book_id": settings.book_id,
            "book_title": settings.book_title,
            "sample_count": len(standard_report["samples"]),
            "positive_score": standard_report["summary"]["positive_score"],
            "guardrail_score": standard_report["summary"]["guardrail_score"],
            "overall_score": standard_report["summary"]["overall_score"],
        }

        if args.include_extreme:
            if args.generate_missing:
                ensure_extreme_dataset(settings)
            extreme_report = run_extreme_evaluation(settings, num=args.extreme_num)
            row["extreme_overall_score"] = extreme_report["summary"]["overall_score"]
            row["extreme_guardrail_score"] = extreme_report["summary"]["guardrail_score"]

        aggregate_rows.append(row)

    summary = {
        "book_count": len(aggregate_rows),
        "average_overall_score": mean([row["overall_score"] for row in aggregate_rows]),
        "average_positive_score": mean([row["positive_score"] for row in aggregate_rows]),
        "average_guardrail_score": mean([row["guardrail_score"] for row in aggregate_rows]),
    }
    if args.include_extreme:
        extreme_scores = [row["extreme_overall_score"] for row in aggregate_rows if "extreme_overall_score" in row]
        summary["average_extreme_overall_score"] = mean(extreme_scores)

    output_dir = PROJECT_ROOT / "artifacts" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "multi_book_eval_report.json"
    payload = {"summary": summary, "books": aggregate_rows}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"跨书聚合评测完成，共 {len(aggregate_rows)} 本书。")
    print(f"报告已保存到 {output_path}")


if __name__ == "__main__":
    main()
