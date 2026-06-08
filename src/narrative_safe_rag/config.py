from __future__ import annotations

import json
import logging
import os
import re
import tempfile

# 禁用 Hugging Face Hub 的符号链接以避免 Windows 权限问题
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

from .domain.boundary import (
    BoundaryPolicy,
    DEFAULT_CONFLICT_MARKERS,
    DEFAULT_DIRECTIONAL_RELATIONS,
    DEFAULT_FLASHBACK_MARKERS,
    DEFAULT_FORWARD_MARKERS,
    DEFAULT_FUTURE_QUERY_MARKERS,
    DEFAULT_NEGATION_MARKERS,
    DEFAULT_PASSIVE_VOICE_MARKERS,
    DEFAULT_RELATION_KEYWORDS,
    DEFAULT_RELATION_EXTRACTION_RULES,
    DEFAULT_SPECULATIVE_MARKERS,
    DEFAULT_STORY_TIME_BOUNDARIES,
)

# 加载 .env 文件
load_dotenv()


def _sanitize_collection_name(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9._-]+", "-", value.lower())
    normalized = normalized.strip("-.")
    if not normalized:
        normalized = "book"
    if len(normalized) < 3:
        normalized = f"{normalized}-kb"
    return normalized[:63]


@dataclass(slots=True)
class Settings:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    book_id: str = field(default_factory=lambda: os.getenv("BOOK_ID", "kuangbiao"))
    book_title: str = ""

    books_root: Path = field(init=False)
    book_root: Path = field(init=False)
    raw_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    graph_dir: Path = field(init=False)
    eval_dir: Path = field(init=False)
    config_dir: Path = field(init=False)

    raw_index_path: Path = field(init=False)
    raw_text_path: Path = field(init=False)
    semantic_chunks_path: Path = field(init=False)
    entity_catalog_path: Path = field(init=False)
    graph_records_path: Path = field(init=False)
    book_manifest_path: Path = field(init=False)
    book_config_path: Path = field(init=False)
    chroma_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    eval_results_path: Path = field(init=False)
    eval_dataset_path: Path = field(init=False)
    extreme_eval_dataset_path: Path = field(init=False)
    eval_manifest_path: Path = field(init=False)
    eval_report_path: Path = field(init=False)
    extreme_eval_report_path: Path = field(init=False)
    book_config_payload: dict[str, object] = field(init=False, repr=False)
    boundary_policy: BoundaryPolicy = field(init=False, repr=False)

    semantic_threshold: float = 0.82
    min_chunk_chars: int = 200
    max_chunk_chars: int = 500
    chroma_collection_name: str = field(init=False)
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-base"

    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "12345678"))

    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3:8b"))
    qwen_api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    qwen_model: str = field(default_factory=lambda: os.getenv("QWEN_MODEL", "qwen-plus"))

    router_timeout: int = 60
    generation_timeout: int = 120
    retrieval_top_k: int = 50
    rerank_top_k: int = 5

    def __post_init__(self) -> None:
        self.books_root = self.project_root / "data" / "books"
        self.book_root = self.books_root / self.book_id
        self.raw_dir = self.book_root / "raw"
        self.processed_dir = self.book_root / "processed"
        self.graph_dir = self.book_root / "graph"
        self.eval_dir = self.book_root / "eval"
        self.config_dir = self.book_root / "config"

        self.raw_index_path = self.raw_dir / "index.json"
        self.book_manifest_path = self.config_dir / "book_manifest.json"
        self.book_config_path = self.config_dir / "book_config.json"

        self.raw_text_path = self._resolve_raw_text_path()
        self.semantic_chunks_path = self.processed_dir / "chunks.json"
        self.entity_catalog_path = self.processed_dir / "entity_catalog.json"
        self.graph_records_path = self._resolve_graph_records_path()

        self.chroma_collection_name = _sanitize_collection_name(f"kb-{self.book_id}")
        self.chroma_dir = self._resolve_chroma_dir()
        self.logs_dir = self.project_root / "artifacts" / "logs"
        self.eval_results_path = self.eval_dir / "eval_results.json"
        self.eval_dataset_path = self._resolve_eval_dataset_path()
        self.extreme_eval_dataset_path = self._resolve_extreme_eval_dataset_path()
        self.eval_manifest_path = self.eval_dir / "eval_manifest.json"
        self.eval_report_path = self.eval_dir / "eval_report.json"
        self.extreme_eval_report_path = self.eval_dir / "extreme_eval_report.json"

        self._ensure_directories()
        self.book_title = self._resolve_book_title()
        self._ensure_book_metadata_files()
        self.book_config_payload = self._load_book_config_payload()
        self.boundary_policy = BoundaryPolicy.from_payload(self.book_config_payload)

    def _ensure_directories(self) -> None:
        self.books_root.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_raw_text_path(self) -> Path:
        candidate_paths = [
            self.raw_dir / "content.txt",
            self.raw_dir / "raw.txt",
            self.raw_dir / f"{self.book_id}.txt",
        ]

        for path in candidate_paths:
            if path.exists():
                return path

        legacy_default = self.project_root / "《狂飙》_utf8.txt"
        if self.book_id == "kuangbiao" and legacy_default.exists():
            return legacy_default

        return candidate_paths[0]

    def _resolve_graph_records_path(self) -> Path:
        primary = self.graph_dir / "graph_records.json"
        return primary

    def _resolve_eval_dataset_path(self) -> Path:
        primary = self.eval_dir / "eval_dataset.jsonl"
        if primary.exists():
            return primary

        legacy_default = self.project_root / "data" / "eval_dataset.jsonl"
        if self.book_id == "kuangbiao" and legacy_default.exists():
            return legacy_default

        return primary

    def _resolve_extreme_eval_dataset_path(self) -> Path:
        primary = self.eval_dir / "extreme_eval_dataset.jsonl"
        if primary.exists():
            return primary

        legacy_default = self.project_root / "data" / "extreme_eval_dataset.jsonl"
        if self.book_id == "kuangbiao" and legacy_default.exists():
            return legacy_default

        return primary

    def _resolve_chroma_dir(self) -> Path:
        override = os.getenv("CHROMA_DIR", "").strip()
        if override:
            return Path(override).expanduser() / self.book_id

        default = self.project_root / "artifacts" / "chroma" / self.book_id
        try:
            str(default).encode("ascii")
            return default
        except UnicodeEncodeError:
            return Path(tempfile.gettempdir()) / "narrative_safe_rag_chroma" / self.book_id

    def _resolve_book_title(self) -> str:
        if self.book_manifest_path.exists():
            try:
                payload = json.loads(self.book_manifest_path.read_text(encoding="utf-8"))
                title = str(payload.get("title", "")).strip()
                if title:
                    return title
            except (json.JSONDecodeError, OSError) as exc:
                logger.debug("Failed to read book manifest title from %s: %s", self.book_manifest_path, exc)
        if self.raw_text_path.exists():
            stem = self.raw_text_path.stem.strip()
            if stem:
                return stem
        return self.book_id

    def _ensure_book_metadata_files(self) -> None:
        if not self.book_manifest_path.exists():
            manifest = {
                "book_id": self.book_id,
                "title": self.book_title or self.book_id,
                "language": "zh",
                "raw_text_path": str(self.raw_text_path),
                "supports_generic_mode": True,
            }
            self.book_manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        if not self.book_config_path.exists():
            config = {
                "generic_mode": True,
                "chapter_patterns": [
                    r"(?m)^(序|楔子|尾声|番外|后记)\s*$",
                    r"(?m)^第[一二三四五六七八九十百零\\d]+[章回节幕集卷][^\\n]*$",
                ],
                "generic_relation_types": [
                    "IDENTITY",
                    "KINSHIP",
                    "FRIEND",
                    "ENEMY",
                    "ALLY",
                    "SUBORDINATE",
                    "MENTOR",
                    "ROMANTIC",
                    "SUSPECTS",
                    "INVESTIGATES",
                    "BETRAYS",
                    "COOPERATES",
                    "CO_OCCURS",
                ],
                "story_time_strategy": "chapter_ratio",
                "story_time_boundaries": list(DEFAULT_STORY_TIME_BOUNDARIES),
                "flashback_markers": list(DEFAULT_FLASHBACK_MARKERS),
                "forward_markers": list(DEFAULT_FORWARD_MARKERS),
                "future_query_markers": list(DEFAULT_FUTURE_QUERY_MARKERS),
                "relation_extraction_rules": list(DEFAULT_RELATION_EXTRACTION_RULES),
                "relation_keywords": DEFAULT_RELATION_KEYWORDS,
                "co_occurs_window": 3,
                "relation_pair_window": 24,
                "negation_markers": list(DEFAULT_NEGATION_MARKERS),
                "speculative_markers": list(DEFAULT_SPECULATIVE_MARKERS),
                "conflict_markers": list(DEFAULT_CONFLICT_MARKERS),
                "directional_relations": list(DEFAULT_DIRECTIONAL_RELATIONS),
                "passive_voice_markers": list(DEFAULT_PASSIVE_VOICE_MARKERS),
            }
            self.book_config_path.write_text(
                json.dumps(config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _load_book_config_payload(self) -> dict[str, object]:
        defaults: dict[str, object] = {
            "generic_mode": True,
            "chapter_patterns": [
                r"(?m)^(序|楔子|尾声|番外|后记)\s*$",
                r"(?m)^第[一二三四五六七八九十百零\\d]+[章回节幕集卷][^\\n]*$",
            ],
            "generic_relation_types": [
                "IDENTITY",
                "KINSHIP",
                "FRIEND",
                "ENEMY",
                "ALLY",
                "SUBORDINATE",
                "MENTOR",
                "ROMANTIC",
                "SUSPECTS",
                "INVESTIGATES",
                "BETRAYS",
                "COOPERATES",
                "CO_OCCURS",
            ],
            "story_time_strategy": "chapter_ratio",
            "story_time_boundaries": list(DEFAULT_STORY_TIME_BOUNDARIES),
            "flashback_markers": list(DEFAULT_FLASHBACK_MARKERS),
            "forward_markers": list(DEFAULT_FORWARD_MARKERS),
            "future_query_markers": list(DEFAULT_FUTURE_QUERY_MARKERS),
            "relation_extraction_rules": list(DEFAULT_RELATION_EXTRACTION_RULES),
            "relation_keywords": DEFAULT_RELATION_KEYWORDS,
            "co_occurs_window": 3,
            "relation_pair_window": 24,
            "negation_markers": list(DEFAULT_NEGATION_MARKERS),
            "speculative_markers": list(DEFAULT_SPECULATIVE_MARKERS),
            "conflict_markers": list(DEFAULT_CONFLICT_MARKERS),
            "directional_relations": list(DEFAULT_DIRECTIONAL_RELATIONS),
            "passive_voice_markers": list(DEFAULT_PASSIVE_VOICE_MARKERS),
        }
        if not self.book_config_path.exists():
            return defaults
        try:
            payload = json.loads(self.book_config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return defaults
        if not isinstance(payload, dict):
            return defaults
        merged = dict(defaults)
        merged.update(payload)
        return merged
