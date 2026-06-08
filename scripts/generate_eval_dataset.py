"""自动生成单书评测数据集。"""

from __future__ import annotations

import sys
from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.config import Settings
from narrative_safe_rag.eval_dataset_builder import (
    generate_standard_eval_samples,
    update_eval_manifest,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成单书评测数据集")
    parser.add_argument("--book-id", type=str, default=None, help="目标书籍 ID")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def build_settings(book_id: str | None) -> Settings:
    return Settings(book_id=book_id) if book_id else Settings()


def main() -> None:
    args = parse_args()
    settings = build_settings(args.book_id)

    print(f"生成评测集: book_id={settings.book_id} title={settings.book_title}")
    samples = generate_standard_eval_samples(settings=settings, seed=args.seed)
    positive_count = sum(1 for sample in samples if sample["track"] == "positive")
    negative_count = len(samples) - positive_count

    write_jsonl(settings.eval_dataset_path, samples)
    update_eval_manifest(
        settings=settings,
        dataset_key="eval_dataset",
        sample_count=len(samples),
        extra={
            "path": str(settings.eval_dataset_path),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "seed": args.seed,
        },
    )

    print(f"数据集已保存到 {settings.eval_dataset_path}")
    print(f"总计: {len(samples)} 条 (正向: {positive_count}, 负向: {negative_count})")


if __name__ == "__main__":
    main()
