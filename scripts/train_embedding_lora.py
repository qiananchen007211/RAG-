from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from peft import LoraConfig, TaskType, get_peft_model
from sentence_transformers import InputExample, SentenceTransformer, losses
from sentence_transformers.evaluation import TripletEvaluator
from torch.utils.data import DataLoader


def load_triplets(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if limit > 0:
        rows = rows[:limit]
    return rows


def to_examples(rows: list[dict[str, Any]]) -> list[InputExample]:
    return [
        InputExample(
            texts=[row["anchor"], row["positive"], row["negative"]],
            guid=row["id"],
        )
        for row in rows
    ]


def attach_lora(model: SentenceTransformer, rank: int, alpha: int, dropout: float) -> None:
    transformer = model._first_module()
    transformer.auto_model = get_peft_model(
        transformer.auto_model,
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=["query", "key", "value"],
            bias="none",
        ),
    )
    trainable = sum(param.numel() for param in transformer.auto_model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in transformer.auto_model.parameters())
    print(f"TRAINABLE_PARAMETERS={trainable}")
    print(f"TOTAL_PARAMETERS={total}")
    print(f"TRAINABLE_RATIO={trainable / total:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train spoiler-safe embedding LoRA with triplet data.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/models/bge-small-zh-v1.5"))
    parser.add_argument("--train", type=Path, default=Path("data/lora_embedding/triplets.train.jsonl"))
    parser.add_argument("--dev", type=Path, default=Path("data/lora_embedding/triplets.dev.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/bge-small-zh-v1.5-spoiler-lora"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-dev-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260606)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    train_rows = load_triplets(args.train, args.max_train_samples)
    dev_rows = load_triplets(args.dev, args.max_dev_samples)
    random.shuffle(train_rows)

    model = SentenceTransformer(str(args.model))
    attach_lora(model, rank=args.rank, alpha=args.alpha, dropout=args.dropout)

    train_examples = to_examples(train_rows)
    dev_examples = to_examples(dev_rows)
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    train_loss = losses.TripletLoss(model=model)
    evaluator = TripletEvaluator.from_input_examples(dev_examples, name="kuangbiao-dev") if dev_examples else None

    args.output.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_objectives=[(train_loader, train_loss)],
        evaluator=evaluator,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        optimizer_params={"lr": args.lr},
        output_path=str(args.output),
        show_progress_bar=True,
    )

    adapter_dir = args.output / "lora_adapter"
    first = model._first_module()
    first.auto_model.save_pretrained(adapter_dir)
    (args.output / "training_manifest.json").write_text(
        json.dumps(
            {
                "base_model": str(args.model),
                "train_path": str(args.train),
                "dev_path": str(args.dev),
                "train_count": len(train_rows),
                "dev_count": len(dev_rows),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "rank": args.rank,
                "alpha": args.alpha,
                "dropout": args.dropout,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8-sig",
    )
    print(f"TRAINED_MODEL={args.output}")
    print(f"LORA_ADAPTER={adapter_dir}")


if __name__ == "__main__":
    main()
