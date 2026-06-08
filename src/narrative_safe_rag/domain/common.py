from __future__ import annotations

import json
import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


GENERIC_FUTURE_MARKERS = (
    "结局",
    "最终",
    "最后",
    "下场",
    "多年后",
    "后来才",
    "临终",
    "死后",
    "真相",
    "幕后黑手",
    "真实身份",
)

CHAPTER_PATTERNS = (
    r"(?m)^(序|楔子|尾声|番外|后记)\s*$",
    r"(?m)^第[一二三四五六七八九十百零\d]+[章回节幕集卷][^\n]*$",
)
CHAPTER_REGEX = re.compile("|".join(f"(?:{pattern})" for pattern in CHAPTER_PATTERNS))

COMMON_SURNAMES = (
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌"
    "马苗凤花方俞任袁柳鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元顾孟平黄和穆萧尹姚邵湛"
    "汪祁毛禹狄米贝明臧计成戴宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡"
    "田樊胡凌霍虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢裴陆荣翁荀羊於惠甄麴"
    "家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯全郗班仰秋仲伊宫宁仇栾暴甘厉戎祖武符刘景詹束龙叶幸司"
    "韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴鬱胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍璩桑桂濮牛"
    "寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东"
    "欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾关红游竺权逯盖益桓公"
)
ORG_SUFFIXES = ("集团", "公司", "学校", "大学", "学院", "公安局", "分局", "派出所", "刑警队", "支队", "专案组", "调查组", "纪委", "法院", "检察院")
PLACE_SUFFIXES = ("国", "省", "市", "县", "区", "镇", "乡", "村", "街", "城", "山", "湖", "海", "河", "岛", "洲")
ADMIN_PLACE_SUFFIXES = ("省", "市", "县", "区", "镇", "乡", "村", "街")
PERSON_CONTEXT_SUFFIX = ("说", "问", "道", "看", "见", "叫", "让", "和", "对", "向", "跟", "被", "把", "从", "给")
STOP_ENTITY_TOKENS = {
    "一个", "两个", "三个", "自己", "他们", "我们", "你们", "她们", "你我", "如果", "因为", "所以",
    "但是", "然而", "于是", "这个", "那个", "这些", "那些", "时候", "事情", "地方", "男人", "女人",
    "少年", "少女", "先生", "小姐", "夫人", "公子", "姑娘", "主人", "敌人", "朋友", "兄弟", "姐姐",
    "责任", "责任感", "单元", "蓝本", "全国", "勾连", "方的", "老牌电", "卷宗", "线索", "案子",
    "问题", "情况", "领导", "干部", "群众", "警方", "组织", "机关", "办公室", "招待所",
    "家乡", "严打", "专案组", "调查组",
    "习惯", "牛毛",
    "上次", "下次", "这次", "那次", "司机", "警察", "民警", "队长", "局长", "主任", "书记",
}
INVALID_ENTITY_PREFIXES = (
    "我", "你", "他", "她", "它", "咱", "俺", "我们", "你们", "他们", "她们", "这是", "那是",
    "如果", "因为", "所以", "但是", "只是", "可能", "也许", "或许",
    "就", "这", "那", "和", "与", "在", "从", "被", "把", "给", "名声", "关于",
    "别", "只要", "后来", "今晚", "倒也", "想", "让", "印", "管", "都", "应", "赖", "解",
    "再次", "重新", "继续", "截取", "翻开", "严重", "直接", "已经", "正在", "开始", "准备",
    "老牌", "当前", "当时", "同时", "突然", "终于", "必须", "不能", "不是", "没有",
    "一个", "一种", "一些", "也是", "还是", "就是", "国", "易", "热爱", "长在", "生在", "小组",
    "目前", "现在", "此时", "第一次", "向",
)
INVALID_ENTITY_SUBSTRINGS = (
    "能不能", "不会", "不能", "可能会", "一定会", "觉得", "知道", "认为", "怀疑", "协助",
    "通知", "谢谢", "关于", "干掉", "管我", "给我", "和我", "和你", "和他", "和她",
    "上来", "吃着", "看着", "听着", "说着", "正在", "全副武装", "倾倒的",
    "被举报", "加入", "比省", "比市",
    "他们", "你去", "给你", "能帮", "答应帮", "听说", "别来", "片刻",
    "继续", "一样", "老家伙", "干净", "谁敢",
    "这二十年", "二十年", "十年", "多年", "后来", "从此", "此前", "之后", "的时候", "的强盛集团",
    "生在", "长在", "热爱", "家乡", "严打",
    "第一次", "人口", "经济", "全省", "目前是", "现在是", "此时是",
)
INVALID_ENTITY_SUFFIXES = (
    "里", "上", "下", "中", "前", "后", "边", "旁", "门", "口", "时", "会", "能", "吗",
    "又", "着", "递", "思", "续", "谁", "了", "不", "样", "伙",
    "感", "元", "本", "连", "的", "电", "宗", "卷", "索", "事", "题", "况",
    "打", "正", "组织",
    "惯", "毛",
)
GENERIC_ENTITY_LEXICON: dict[str, str] = {}

ORG_PATTERN = re.compile(rf"([\u4e00-\u9fffA-Za-z0-9]{{2,16}}(?:{'|'.join(ORG_SUFFIXES)}))")
PLACE_PATTERN = re.compile(rf"([\u4e00-\u9fffA-Za-z0-9]{{2,16}}(?:{'|'.join(PLACE_SUFFIXES)}))")
PERSON_PATTERN = re.compile(
    rf"([{COMMON_SURNAMES}][\u4e00-\u9fff]{{1,2}})(?=(?:{'|'.join(PERSON_CONTEXT_SUFFIX)}|[，。？！；：“”‘’、\s]))"
)
ALIAS_PATTERN = re.compile(r"(老[\u4e00-\u9fff]{1,2}|小[\u4e00-\u9fff]{1,2}|阿[\u4e00-\u9fff]{1,2})")


def check_spoiler_markers(text: str, user_level: int) -> str:
    """检查文本中是否包含明显的未来信息提示词。"""
    del user_level
    compact = normalize_text(text)
    for marker in GENERIC_FUTURE_MARKERS:
        if marker in compact:
            return marker
    return ""


@dataclass(slots=True)
class ChunkRecord:
    book_id: str
    chunk_id: str
    chapter_title: str
    chapter_index: int
    progress_index: int
    visible_from_progress: int
    visible_to_progress: int
    text: str
    entities: list[str] = field(default_factory=list)
    paragraph_count: int = 0
    char_count: int = 0
    story_time_anchor: str = "phase_1"
    story_time_order: int = 1
    temporal_confidence: float = 0.5
    scene_tags: list[str] = field(default_factory=list)
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None

    @property
    def permission_level(self) -> int:
        return self.progress_index

    @property
    def timeline(self) -> int:
        return self.story_time_order

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["permission_level"] = self.progress_index
        payload["timeline"] = self.story_time_order
        payload["mentioned_entities"] = list(self.entities)
        return payload


@dataclass(slots=True)
class RoutedQuery:
    intent: str
    entities: list[str]
    temporal_clues: list[str]


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    permission_level: int
    chapter_title: str
    entities: list[str]
    similarity_score: float
    entity_recall: float
    cross_score: float = 0.0
    final_score: float = 0.0


@dataclass(slots=True)
class PipelineResult:
    answer: str
    routed_query: RoutedQuery
    retrieved_chunks: list[RetrievedChunk]
    graph_facts: list[str]
    timings: dict[str, float]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compile_chapter_regex(patterns: Iterable[str] | None = None) -> re.Pattern[str]:
    usable_patterns = [
        str(pattern).strip().replace(r"\\n", r"\n").replace(r"\\d", r"\d")
        for pattern in (patterns or CHAPTER_PATTERNS)
        if str(pattern).strip()
    ]
    if not usable_patterns:
        usable_patterns = list(CHAPTER_PATTERNS)
    return re.compile("|".join(f"(?:{pattern})" for pattern in usable_patterns))


def split_into_chapters(
    text: str,
    chapter_patterns: Iterable[str] | None = None,
) -> list[tuple[int, str, str]]:
    normalized = normalize_text(text)
    chapter_regex = CHAPTER_REGEX if chapter_patterns is None else compile_chapter_regex(chapter_patterns)
    matches = list(chapter_regex.finditer(normalized))
    if not matches:
        return [(1, "全文", normalized)]

    chapters: list[tuple[int, str, str]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized)
        title = match.group(0).strip()
        body = normalized[start:end].strip()
        chapter_index = index + 1
        chapters.append((chapter_index, title, body))
    return chapters


def split_into_paragraphs(chapter_text: str) -> list[str]:
    raw_parts = re.split(r"\n\s*\n|\n", chapter_text)
    parts = [normalize_text(part) for part in raw_parts if normalize_text(part)]
    if not parts and chapter_text.strip():
        return [normalize_text(chapter_text)]
    return parts


def _sorted_catalog_names(entity_catalog: Any) -> list[str]:
    if not entity_catalog:
        return []
    if isinstance(entity_catalog, dict):
        names = list(entity_catalog.keys())
    else:
        names = [str(item) for item in entity_catalog]
    cleaned_names = {
        clean_entity_name(name)
        for name in names
        if str(name).strip() and is_valid_entity_name(str(name))
    }
    return sorted(cleaned_names, key=len, reverse=True)


def _infer_entity_type(name: str) -> str:
    if any(name.endswith(suffix) for suffix in ORG_SUFFIXES):
        return "Org"
    if any(name.endswith(suffix) for suffix in ADMIN_PLACE_SUFFIXES):
        return "Place"
    if PERSON_PATTERN.search(f"{name}说") or ALIAS_PATTERN.fullmatch(name):
        return "Person"
    if any(name.endswith(suffix) for suffix in PLACE_SUFFIXES):
        return "Place"
    return "Entity"


def _dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def clean_entity_name(value: str) -> str:
    cleaned = str(value).strip(" \t\r\n，。！？；：“”‘’()（）【】《》、,.!?;:\"'")
    for prefix in (
        "目前是",
        "现在是",
        "此时是",
        "也是",
        "就是",
        "还是",
        "属于",
        "来自",
        "一个",
        "一种",
        "一些",
        "向",
        "对",
        "从",
        "把",
        "被",
        "与",
        "和",
        "跟",
    ):
        if cleaned.startswith(prefix) and len(cleaned) > len(prefix) + 1:
            cleaned = cleaned[len(prefix) :]
    for suffix in ("说", "问", "道", "看", "见", "叫", "让"):
        if len(cleaned) in (3, 4) and cleaned.endswith(suffix):
            candidate = cleaned[: -len(suffix)]
            if PERSON_PATTERN.search(f"{candidate}说") or ALIAS_PATTERN.fullmatch(candidate):
                return candidate
    return cleaned


def is_valid_entity_name(value: str) -> bool:
    name = clean_entity_name(value)
    if not name or name in STOP_ENTITY_TOKENS:
        return False
    if len(name) < 2:
        return False
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", name):
        return False
    if any(name.startswith(prefix) for prefix in INVALID_ENTITY_PREFIXES):
        return False
    if any(token in name for token in INVALID_ENTITY_SUBSTRINGS):
        return False
    if any(name.endswith(suffix) for suffix in INVALID_ENTITY_SUFFIXES):
        return False
    if any(char in name for char in "我你他她它咱俺这那"):
        return False
    if re.search(r"[一二三四五六七八九十百千万0-9]+年", name):
        return False

    entity_type = _infer_entity_type(name)
    if entity_type == "Person":
        if ALIAS_PATTERN.fullmatch(name):
            return len(name) <= 3
        return 2 <= len(name) <= 4
    if entity_type == "Org":
        return 2 <= len(name) <= 12 and not any(name.endswith(suffix) for suffix in ("门", "会"))
    if entity_type == "Place":
        return 2 <= len(name) <= 8

    if len(name) > 6:
        return False
    return True


def extract_candidate_entities(text: str) -> list[str]:
    compact = normalize_text(text)
    candidates: list[str] = []
    candidates.extend(match.group(1) for match in ORG_PATTERN.finditer(compact))
    candidates.extend(match.group(1) for match in PLACE_PATTERN.finditer(compact))
    candidates.extend(match.group(1) for match in PERSON_PATTERN.finditer(compact))
    candidates.extend(match.group(1) for match in ALIAS_PATTERN.finditer(compact))

    filtered: list[str] = []
    for item in candidates:
        cleaned = clean_entity_name(item)
        if not is_valid_entity_name(cleaned):
            continue
        filtered.append(cleaned)
    return _dedupe_preserve_order(filtered)


def extract_entities(text: str, entity_catalog: Any | None = None) -> list[str]:
    matches: list[str] = []
    for entity_name in _sorted_catalog_names(entity_catalog):
        if entity_name in text:
            matches.append(entity_name)

    if not matches:
        matches.extend(extract_candidate_entities(text))

    return _dedupe_preserve_order(matches)


def build_entity_catalog(chunks: Iterable[ChunkRecord | dict[str, Any]]) -> list[dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if isinstance(chunk, ChunkRecord):
            entity_names = chunk.entities
            progress = chunk.progress_index
        else:
            entity_names = list(chunk.get("entities") or chunk.get("mentioned_entities") or [])
            progress = int(chunk.get("progress_index") or chunk.get("permission_level") or 0)

        for entity in entity_names:
            entity = clean_entity_name(entity)
            if not is_valid_entity_name(entity):
                continue
            record = catalog.setdefault(
                entity,
                {
                    "name": entity,
                    "entity_type": _infer_entity_type(entity),
                    "aliases": [entity],
                    "first_progress": progress,
                    "last_progress": progress,
                    "mention_count": 0,
                    "confidence": 0.0,
                },
            )
            record["mention_count"] += 1
            record["first_progress"] = min(record["first_progress"], progress)
            record["last_progress"] = max(record["last_progress"], progress)

    for record in catalog.values():
        mention_count = int(record["mention_count"])
        first_progress = int(record["first_progress"])
        last_progress = int(record["last_progress"])
        spread = max(0, last_progress - first_progress)
        confidence = min(1.0, 0.2 + 0.12 * min(mention_count, 5) + 0.03 * min(spread, 10))
        record["confidence"] = round(confidence, 4)

    return sorted(catalog.values(), key=lambda item: (-item["mention_count"], item["name"]))


def infer_intent(query: str) -> str:
    if any(word in query for word in ("关系", "谁和谁", "反目", "结盟", "身份")):
        return "关系变动"
    if any(word in query for word in ("后来", "最后", "结局", "大结局")):
        return "剧情细节"
    return "人物事实"


def extract_temporal_clues(query: str) -> list[str]:
    return [
        token
        for token in ("后来", "最后", "大结局", "最终", "之后", "那时", "当时", "多年后")
        if token in query
    ]


def parse_json_from_text(raw_text: str) -> dict[str, Any]:
    raw_text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw_text)
    if fenced:
        raw_text = fenced.group(1)

    direct = re.search(r"(\{[\s\S]*\})", raw_text)
    if not direct:
        raise ValueError("未能从模型输出中提取 JSON。")

    candidate = direct.group(1)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        candidate = re.sub(r",\s*}", "}", candidate)
        candidate = re.sub(r",\s*]", "]", candidate)
        return json.loads(candidate)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    numerator = float(np.dot(vec_a, vec_b))
    denominator = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denominator == 0:
        return 0.0
    return numerator / denominator


def minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    min_v = min(values)
    max_v = max(values)
    if max_v == min_v:
        return [1.0 for _ in values]
    return [(value - min_v) / (max_v - min_v) for value in values]


def top_entities_from_texts(texts: Iterable[str], top_k: int = 100) -> list[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(extract_candidate_entities(text))
    return [name for name, _ in counter.most_common(top_k)]


@contextmanager
def stage_timer(timings: dict[str, float], name: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    timings[name] = time.perf_counter() - start
