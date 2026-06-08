# Spoiler-Safe Embedding LoRA Dataset

This directory contains the first usable dataset artifacts for LoRA-tuning an embedding model for spoiler-safe retrieval on 《狂飙》.

## Artifacts

- `chunks.clean.jsonl`: clean semantic chunks rebuilt from `data/books/kuangbiao/raw/content.txt`.
- `triplets.all.jsonl`: all query/positive/future-hard-negative triplets.
- `triplets.train.jsonl`: training split.
- `triplets.dev.jsonl`: development split.
- `triplets.test.jsonl`: held-out test split.
- `review.high_risk.jsonl`: 400 high-risk samples for manual review.
- `review.high_risk.csv`: spreadsheet-friendly version of the manual review set.
- `embedding_recall_baseline.json`: baseline bge-small Recall@k report.
- `embedding_recall_lora_pilot.json`: pilot LoRA Recall@k report.

## Regenerate

```powershell
python scripts\build_lora_chunks.py
python scripts\build_lora_dataset.py
```

## Train

Smoke test:

```powershell
python scripts\train_embedding_lora.py --max-train-samples 16 --max-dev-samples 8 --epochs 1 --batch-size 4 --warmup-steps 0 --output artifacts\models\bge-small-zh-v1.5-spoiler-lora-smoke
```

Pilot training:

```powershell
python scripts\train_embedding_lora.py --max-train-samples 512 --max-dev-samples 128 --epochs 1 --batch-size 16 --warmup-steps 20 --output artifacts\models\bge-small-zh-v1.5-spoiler-lora-pilot
```

Full training candidate:

```powershell
python scripts\train_embedding_lora.py --epochs 2 --batch-size 16 --warmup-steps 100 --output artifacts\models\bge-small-zh-v1.5-spoiler-lora-full
```

## Evaluate Recall@k

Baseline:

```powershell
python scripts\eval_embedding_recall.py --model artifacts\models\bge-small-zh-v1.5 --output data\lora_embedding\embedding_recall_baseline.json
```

LoRA adapter:

```powershell
python scripts\eval_embedding_recall.py --model artifacts\models\bge-small-zh-v1.5 --lora-adapter artifacts\models\bge-small-zh-v1.5-spoiler-lora-pilot\lora_adapter --output data\lora_embedding\embedding_recall_lora_pilot.json
```

## Current Metrics

Baseline bge-small on `triplets.test.jsonl`:

- `Recall@1`: 0.0060
- `Recall@5`: 0.0857
- `Recall@10`: 0.1534
- hard-negative `Hit@10`: 0.1498

Pilot LoRA, 512 train samples, 1 epoch:

- `Recall@1`: 0.0060
- `Recall@5`: 0.0857
- `Recall@10`: 0.1546
- hard-negative `Hit@10`: 0.1486

The pilot confirms that the train/save/eval loop works. The small metric movement suggests the next useful step is reviewing `review.high_risk.csv`, filtering noisy triplets, then running full training for more epochs.

## RAG SLR / THA

SLR and THA should be measured after wiring the trained adapter into the retriever/vector rebuild path. The existing RAG eval entry points are:

```powershell
python scripts\run_ragas_eval.py --book-id kuangbiao
python scripts\run_extreme_eval.py --book-id kuangbiao
```

At this stage, Recall@k has been measured at the embedding layer. Full RAG SLR/THA is the next integration step.
