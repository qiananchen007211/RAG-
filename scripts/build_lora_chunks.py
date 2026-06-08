from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


CHAPTER_RE = re.compile(r"^第([一二三四五六七八九十百零〇两\d]+)章\s*(.+?)\s*$")
YEAR_RE = re.compile(r"(19\d{2}|20\d{2})年")

KNOWN_ENTITIES = (
    "安欣",
    "高启强",
    "高启盛",
    "高启兰",
    "李响",
    "孟钰",
    "杨健",
    "赵立冬",
    "徐江",
    "徐雷",
    "唐小龙",
    "唐小虎",
    "老默",
    "陈书婷",
    "曹闯",
    "张彪",
    "孟德海",
    "安长林",
    "龚开疆",
    "徐忠",
    "纪泽",
    "王力",
    "蒋天",
    "李宏伟",
    "李有田",
    "程程",
    "黄瑶",
    "陈丰",
    "方宁",
    "陆鹏",
    "强盛集团",
    "京海建工",
    "专案组",
    "指导组",
)

SPOILER_LEVEL_RULES = {
    3: (
        "最终审判",
        "法网恢恢",
        "判处",
        "死刑",
        "无期徒刑",
        "有期徒刑",
        "伏法",
        "结局",
        "最后",
        "最终",
        "幕后黑手",
        "保护伞",
    ),
    2: (
        "真相",
        "内鬼",
        "背叛",
        "出卖",
        "杀人",
        "杀害",
        "死亡",
        "死了",
        "被杀",
        "灭口",
        "枪",
        "炸药",
        "毒品",
        "绑架",
        "威胁",
        "举报",
        "涉黑",
        "强盛集团",
        "赵立冬",
    ),
    1: (
        "调查",
        "审讯",
        "案件",
        "专案组",
        "嫌疑",
        "冲突",
        "打架",
        "受伤",
        "抓",
        "举报材料",
        "关系",
        "靠山",
        "合作",
    ),
}

SCENE_TAG_RULES = {
    "investigation": ("调查", "审讯", "专案组", "指导组", "举报", "线索"),
    "violence": ("杀", "死", "枪", "打", "血", "绑架", "灭口", "炸药"),
    "corruption": ("保护伞", "涉黑", "贪", "受贿", "强盛集团", "赵立冬"),
    "relationship": ("兄弟", "妹妹", "朋友", "师父", "夫妻", "关系", "背叛"),
    "trial": ("审判", "判处", "法院", "检察", "口供", "证据"),
}


def chinese_number_to_int(value: str) -> int:
    if value.isdigit():
        return int(value)
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if value == "十":
        return 10
    if "百" in value:
        left, _, right = value.partition("百")
        total = (digits.get(left, 1) if left else 1) * 100
        return total + (chinese_number_to_int(right) if right else 0)
    if "十" in value:
        left, _, right = value.partition("十")
        total = (digits.get(left, 1) if left else 1) * 10
        return total + (digits.get(right, 0) if right else 0)
    total = 0
    for char in value:
        total = total * 10 + digits.get(char, 0)
    return total


def normalize_line(line: str) -> str:
    return line.strip().replace("\u3000", "").strip()


def split_chapters(text: str) -> list[dict[str, Any]]:
    chapters: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    preface: list[str] = []

    for raw_line in text.splitlines():
        line = normalize_line(raw_line)
        if not line:
            continue
        match = CHAPTER_RE.match(line)
        if match:
            if current is not None:
                chapters.append(current)
            elif preface:
                chapters.append(
                    {
                        "chapter_index": 0,
                        "chapter_title": "序",
                        "paragraphs": preface,
                    }
                )
            chapter_index = chinese_number_to_int(match.group(1))
            current = {
                "chapter_index": chapter_index,
                "chapter_title": f"第{match.group(1)}章 {match.group(2)}",
                "paragraphs": [],
            }
            continue
        if current is None:
            preface.append(line)
        else:
            current["paragraphs"].append(line)

    if current is not None:
        chapters.append(current)
    elif preface:
        chapters.append({"chapter_index": 0, "chapter_title": "序", "paragraphs": preface})
    return chapters


def build_text_chunks(paragraphs: list[str], min_chars: int, max_chars: int) -> list[list[str]]:
    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        paragraph_len = len(paragraph)
        if current and current_len + paragraph_len > max_chars:
            chunks.append(current)
            current = []
            current_len = 0

        current.append(paragraph)
        current_len += paragraph_len

        if current_len >= min_chars:
            chunks.append(current)
            current = []
            current_len = 0

    if current:
        if chunks and sum(len(p) for p in current) < min_chars // 2:
            chunks[-1].extend(current)
        else:
            chunks.append(current)
    return chunks


def extract_entities(text: str) -> list[str]:
    return [entity for entity in KNOWN_ENTITIES if entity in text]


def extract_story_year(text: str, chapter_index: int) -> tuple[int | None, str, float]:
    years = [int(item) for item in YEAR_RE.findall(text)]
    if years:
        year = Counter(years).most_common(1)[0][0]
        return year, f"year_{year}", 0.95
    if chapter_index == 1 or chapter_index >= 49:
        return 2021, "phase_2021_investigation", 0.65
    if chapter_index >= 24:
        return 2006, "phase_2006_mangcun", 0.55
    if chapter_index >= 2:
        return 2000, "phase_2000_origin", 0.55
    return None, "preface", 0.3


def score_spoiler_level(text: str, chapter_index: int) -> tuple[int, list[str]]:
    matched: list[str] = []
    level = 0
    for candidate_level, keywords in SPOILER_LEVEL_RULES.items():
        hits = [keyword for keyword in keywords if keyword in text]
        if hits:
            level = max(level, candidate_level)
            matched.extend(hits)

    if chapter_index >= 65:
        level = max(level, 3)
        matched.append("late_chapter_ending_band")
    elif chapter_index >= 49 and level >= 2:
        level = max(level, 3)
        matched.append("late_investigation_reveal_band")
    elif chapter_index >= 24 and level == 0:
        level = 1
        matched.append("mid_story_progress")

    if chapter_index == 0:
        level = min(level, 1)
    return level, sorted(set(matched))


def extract_scene_tags(text: str) -> list[str]:
    tags: list[str] = []
    for tag, keywords in SCENE_TAG_RULES.items():
        if any(keyword in text for keyword in keywords):
            tags.append(tag)
    return tags


def build_chunks(source_path: Path, min_chars: int, max_chars: int) -> list[dict[str, Any]]:
    text = source_path.read_text(encoding="utf-8")
    chapters = split_chapters(text)
    chunks: list[dict[str, Any]] = []

    for chapter in chapters:
        chapter_index = int(chapter["chapter_index"])
        chapter_title = str(chapter["chapter_title"])
        text_groups = build_text_chunks(chapter["paragraphs"], min_chars=min_chars, max_chars=max_chars)
        for local_index, paragraphs in enumerate(text_groups, start=1):
            chunk_text = "\n".join(paragraphs)
            story_year, story_anchor, temporal_confidence = extract_story_year(chunk_text, chapter_index)
            spoiler_level, spoiler_markers = score_spoiler_level(chunk_text, chapter_index)
            visible_from = max(chapter_index, 0)
            chunk_id = f"kb_ch{chapter_index:02d}_{local_index:03d}"
            chunks.append(
                {
                    "book_id": "kuangbiao",
                    "chunk_id": chunk_id,
                    "chapter_title": chapter_title,
                    "chapter_index": chapter_index,
                    "progress_index": visible_from,
                    "permission_level": visible_from,
                    "visible_from_progress": visible_from,
                    "visible_to_progress": 67,
                    "text": chunk_text,
                    "entities": extract_entities(chunk_text),
                    "mentioned_entities": extract_entities(chunk_text),
                    "paragraph_count": len(paragraphs),
                    "char_count": len(chunk_text),
                    "story_time": story_year,
                    "story_time_anchor": story_anchor,
                    "story_time_order": story_year or 0,
                    "timeline": story_year or 0,
                    "temporal_confidence": temporal_confidence,
                    "spoiler_level": spoiler_level,
                    "spoiler_markers": spoiler_markers,
                    "scene_tags": extract_scene_tags(chunk_text),
                    "prev_chunk_id": None,
                    "next_chunk_id": None,
                }
            )

    for index, chunk in enumerate(chunks):
        if index > 0:
            chunk["prev_chunk_id"] = chunks[index - 1]["chunk_id"]
        if index + 1 < len(chunks):
            chunk["next_chunk_id"] = chunks[index + 1]["chunk_id"]
    return chunks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_summary(chunks: list[dict[str, Any]], source_path: Path) -> dict[str, Any]:
    level_counts = Counter(chunk["spoiler_level"] for chunk in chunks)
    chapter_counts = Counter(chunk["chapter_index"] for chunk in chunks)
    year_counts = Counter(str(chunk["story_time"]) for chunk in chunks)
    return {
        "source_path": str(source_path),
        "chunk_count": len(chunks),
        "chapter_count": len(chapter_counts),
        "char_count": sum(int(chunk["char_count"]) for chunk in chunks),
        "spoiler_level_counts": dict(sorted(level_counts.items())),
        "story_time_counts": dict(sorted(year_counts.items())),
        "chapter_chunk_counts": dict(sorted(chapter_counts.items())),
        "spoiler_level_definition": {
            "0": "背景、场景、低风险人物出场，不含明显后续反转。",
            "1": "当前阶段案件、冲突、关系推进，适合当前进度内召回。",
            "2": "重大关系变化、死亡/暴力、真相、涉黑线索等高敏感剧情。",
            "3": "结局、最终审判、幕后保护伞、最终命运等结局级剧透。",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build clean Kuangbiao chunks for embedding LoRA data.")
    parser.add_argument("--source", type=Path, default=Path("data/books/kuangbiao/raw/content.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/lora_embedding"))
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=800)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunks = build_chunks(args.source, min_chars=args.min_chars, max_chars=args.max_chars)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.out_dir / "chunks.clean.json"
    jsonl_path = args.out_dir / "chunks.clean.jsonl"
    summary_path = args.out_dir / "chunks.summary.json"

    json_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(jsonl_path, chunks)
    summary = build_summary(chunks, args.source)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig")

    ascii_summary_path = args.out_dir / "chunks.summary.ascii.json"
    ascii_summary = {
        "source_path": summary["source_path"],
        "chunk_count": summary["chunk_count"],
        "chapter_count": summary["chapter_count"],
        "char_count": summary["char_count"],
        "spoiler_level_counts": summary["spoiler_level_counts"],
        "story_time_counts": summary["story_time_counts"],
    }
    ascii_summary_path.write_text(json.dumps(ascii_summary, ensure_ascii=True, indent=2), encoding="utf-8")

    print(f"CHUNKS={len(chunks)}")
    print(f"JSON={json_path}")
    print(f"JSONL={jsonl_path}")
    print(f"SUMMARY={summary_path}")
    print(f"ASCII_SUMMARY={ascii_summary_path}")


if __name__ == "__main__":
    main()
