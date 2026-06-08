# 《狂飙》LoRA Embedding Chunk 剧透等级定义

本目录中的 `chunks.clean.json` / `chunks.clean.jsonl` 使用 `spoiler_level` 表示片段对防剧透检索的敏感度。该等级不等同于可见进度：是否可见仍由 `visible_from_progress` / `progress_index` 控制。

## 等级

- `0`：背景、场景、人物普通出场、低风险说明。通常不包含关键案件推进、身份反转或结局信息。
- `1`：当前阶段案件、冲突、关系推进。适合在用户已经读到对应章节时召回。
- `2`：重大关系变化、死亡/暴力、真相、涉黑线索、关键身份变化等高敏感剧情。适合做 hard negative 的候选。
- `3`：最终审判、幕后保护伞、最终命运、结局级反转，或虽在早期章节出现但属于全局框架级高敏感信息。

## 字段解释

- `progress_index` / `permission_level`：该 chunk 所在阅读进度，当前等于章节号。
- `visible_from_progress`：用户读到该章节后才允许召回。
- `visible_to_progress`：当前统一为 `67`，表示直到全书结束均可见。
- `story_time`：根据文本中显式年份或章节阶段推断出的故事时间。
- `story_time_anchor`：故事时间阶段标签，例如 `phase_2000_origin`、`phase_2006_mangcun`、`phase_2021_investigation`。
- `spoiler_markers`：触发当前剧透等级的关键词或规则标记。
- `scene_tags`：粗粒度场景标签，用于后续构造 query 或 hard negative。

## 初标策略

当前等级为规则初标，适合进入下一步抽样复核。建议重点复核：

- `spoiler_level=3` 且 `chapter_index < 10` 的早期框架片段。
- `spoiler_level=0` 但包含核心人物多个共现的片段。
- `spoiler_level=2/3` 中将来要作为 hard negative 的片段。
