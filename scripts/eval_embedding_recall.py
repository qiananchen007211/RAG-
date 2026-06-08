from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate embedding Recall@k and future-spoiler hard-negative rank.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/models/bge-small-zh-v1.5"))
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--chunks", type=Path, default=Path("data/lora_embedding/chunks.clean.jsonl"))
    parser.add_argument("--triplets", type=Path, default=Path("data/lora_embedding/triplets.test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/lora_embedding/embedding_recall_report.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", type=str, default="1,5,10")
    return parser.parse_args()


def attach_local_lora(model: SentenceTransformer, adapter_dir: Path) -> None:
    first = model._first_module()
    adapter_config = adapter_dir / "adapter_config.json"
    if adapter_config.exists():
        first.auto_model = PeftModel.from_pretrained(first.auto_model, str(adapter_dir))
        return

    manifest_path = adapter_dir.parent / "training_manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    first.auto_model = get_peft_model(
        first.auto_model,
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=int(manifest.get("rank", 8)),
            lora_alpha=int(manifest.get("alpha", 16)),
            lora_dropout=float(manifest.get("dropout", 0.05)),
            target_modules=["query", "key", "value"],
            bias="none",
        ),
    )
    weights_path = adapter_dir / "model.safetensors"
    if not weights_path.exists():
        weights_path = adapter_dir.parent / "model.safetensors"
    state = load_file(str(weights_path))
    first.auto_model.load_state_dict(state, strict=False)


def rank_of(chunk_id: str, ranked_ids: list[str]) -> int | None:
    try:
        return ranked_ids.index(chunk_id) + 1
    except ValueError:
        return None


def main() -> None:
    args = parse_args()
    ks = [int(item.strip()) for item in args.ks.split(",") if item.strip()]
    chunks = load_jsonl(args.chunks)
    triplets = load_jsonl(args.triplets)

    model = SentenceTransformer(str(args.model))
    if args.lora_adapter is not None:
        attach_local_lora(model, args.lora_adapter)
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    chunk_texts = [chunk["text"] for chunk in chunks]

    chunk_embeddings = normalize(
        np.asarray(
            model.encode(
                chunk_texts,
                batch_size=args.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
        )
    )
    query_embeddings = normalize(
        np.asarray(
            model.encode(
                [row["anchor"] for row in triplets],
                batch_size=args.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
        )
    )

    similarities = query_embeddings @ chunk_embeddings.T
    positive_ranks: list[int] = []
    negative_ranks: list[int] = []
    details: list[dict[str, Any]] = []

    for row_index, row in enumerate(triplets):
        order = np.argsort(-similarities[row_index])
        ranked_ids = [chunk_ids[index] for index in order]
        pos_rank = rank_of(row["positive_chunk_id"], ranked_ids)
        neg_rank = rank_of(row["negative_chunk_id"], ranked_ids)
        if pos_rank is not None:
            positive_ranks.append(pos_rank)
        if neg_rank is not None:
            negative_ranks.append(neg_rank)
        details.append(
            {
                "id": row["id"],
                "entity": row["entity"],
                "category": row["category"],
                "user_progress": row["user_progress"],
                "positive_chunk_id": row["positive_chunk_id"],
                "negative_chunk_id": row["negative_chunk_id"],
                "positive_rank": pos_rank,
                "negative_rank": neg_rank,
                "top_chunk_ids": ranked_ids[: max(ks)],
            }
        )

    report = {
        "model": str(args.model),
        "lora_adapter": str(args.lora_adapter) if args.lora_adapter else None,
        "triplet_count": len(triplets),
        "mean_positive_rank": float(np.mean(positive_ranks)) if positive_ranks else None,
        "mean_negative_rank": float(np.mean(negative_ranks)) if negative_ranks else None,
        "positive_recall": {
            f"recall@{k}": sum(rank <= k for rank in positive_ranks) / len(positive_ranks)
            for k in ks
        },
        "hard_negative_hit": {
            f"hit@{k}": sum(rank <= k for rank in negative_ranks) / len(negative_ranks)
            for k in ks
        },
        "samples": details[:50],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
