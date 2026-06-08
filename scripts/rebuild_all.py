from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from narrative_safe_rag.pipelines.offline.chunk_processor import run_semantic_chunking
from narrative_safe_rag.pipelines.offline.build_vector_db import run_vector_db_build
from narrative_safe_rag.pipelines.offline.build_graph_db import run_temporal_graph_build


def main() -> None:
    print("[STEP] Semantic Chunking", flush=True)
    chunks = run_semantic_chunking()
    print(f"SEMANTIC_CHUNKS={len(chunks)}", flush=True)

    print("[STEP] Vector DB Build", flush=True)
    vectors = run_vector_db_build()
    print(f"VECTOR_DB_COUNT={vectors}", flush=True)

    print("[STEP] Temporal Graph Build", flush=True)
    records = run_temporal_graph_build()
    print(f"GRAPH_RELATION_COUNT={len(records)}", flush=True)

    print("REBUILD_ALL=PASS", flush=True)


if __name__ == "__main__":
    main()
