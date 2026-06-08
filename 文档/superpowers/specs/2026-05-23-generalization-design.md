# 中文叙事文本安全 RAG 泛化改造总设计

## 1. 文档目的

本文档用于将当前以《狂飙》为核心样例逐步演化出的防剧透 RAG 项目，系统性改造成一个**面向中文长篇叙事文本、对新小说具备零启动泛化能力**的通用框架。

本设计文档整合以下已经确认过的设计结论：

- 总体方向采用路线 C：构建“面对新小说默认可运行”的通用框架
- 第二阶段重点建设多小说统一评测体系
- 第三阶段重点建设更强的自动关系抽取链路
- 第四阶段重点完成包名、入口、目录与对外表达的去《狂飙》品牌化

本文档的定位是**总设计说明书**，后续可以直接作为实施计划、模块拆分和论文叙事的上位依据。

---

## 2. 背景与问题重述

当前项目已经具备较强的系统雏形：

- 有离线文本处理、向量建库、图谱构建与在线问答链路
- 有时序过滤、图谱校验、多层 Guard 与自愈重写机制
- 有自动评测、极限盲测、消融实验的基础框架

但当前项目仍存在明确的单作品绑定问题：

- 默认语料、路径、命名和输出围绕《狂飙》
- 实体识别大量依赖手工词表
- 时间线推断存在明显的作品内硬编码
- 图谱主要依赖手工或半手工整理
- 评测集无法支撑“多小说泛化”论证
- 部分旧入口和新模块化实现并存，架构尚未完全收口

因此，本项目的核心升级目标不是“继续把《狂飙》做得更强”，而是把现有主链路抽象为：

> 一个默认面向陌生中文长篇小说可运行、可做进度边界控制、可构建关系图谱、可统一评测的叙事文本安全 RAG 框架。

---

## 3. 设计目标

### 3.1 框架级目标

- 对任意中文长篇小说支持统一接入
- 新小说在无人工词表、无人工图谱前提下可完成最小闭环
- 支持通用模式与增强模式双轨运行
- 让《狂飙》从“默认世界观”降级为“一个 book_id 示例”

### 3.2 能力级目标

- 支持实体、关系、事件、身份、时间等多类问题
- 对未来信息泄露进行结构化边界控制
- 用自动关系图谱增强检索、验证与 Guard
- 在多部小说上形成可比较、可复现的 benchmark

### 3.3 工程级目标

- 所有中间产物采用统一 schema
- 数据目录按 `book_id` 隔离
- 旧入口保留兼容层，但不再维护第二套真实实现
- 包名、脚本、文档和报告统一去《狂飙》品牌化

### 3.4 科研级目标

- 将“防剧透”抽象为“未来信息泄露控制”
- 将“单作品系统”提升为“通用叙事文本安全 RAG 方法”
- 支持论文中关于泛化、时间边界、安全-可用性平衡的完整叙事

---

## 4. 总体路线

### 4.1 路线选择

采用路线 C：

> 面向新小说默认可运行的通用框架

但实施策略上保留路线 B 的过渡思路：

- 先形成“多小说可配置系统”
- 再收敛为“通用默认可运行 + 重点作品增强”的最终形态

### 4.2 核心原则

- 先抽象，再增强
- 默认零启动可运行
- 允许少量作品增强，但不能依赖它
- 统一中间表示，保证模块间可复用
- 保留兼容层，避免一次性破坏现有脚本与实验链路

---

## 5. 目标系统形态

### 5.1 双模式框架

#### 通用模式

适用于新接入作品：

- 输入原始文本和基础元信息即可运行
- 自动完成章节切分、实体发现、关系候选抽取、基础时间建模
- 自动构建向量库、基础图谱与评测样本
- 对常规问答给出谨慎但可用的回答

#### 增强模式

适用于重点作品：

- 允许额外提供实体校正表、别名表、关系增强表
- 允许补充时间线规则、精标评测集、冲突修正规则
- 用于追求更高上限，并评估“通用框架 + 少量适配”的增益

### 5.2 统一产物

每本书最终形成的关键产物至少包括：

- `book_manifest.json`
- `book_config.json`
- `chunks.json`
- `entity_catalog.json`
- `graph_records.json`
- `eval_dataset.jsonl`
- `extreme_eval_dataset.jsonl`
- `eval_manifest.json`

---

## 6. 总体架构

项目最终应形成三层结构：

### 6.1 数据层

职责：

- 管理 `data/books/<book_id>/...` 工作区
- 保存原始文本、预处理结果、图谱和评测资产
- 让作品数据与框架代码彻底解耦

### 6.2 框架层

职责：

- 提供统一接入、分块、实体发现、关系抽取、检索、生成与安全控制
- 对所有作品使用同一套 schema 和接口
- 成为未来的主包与主入口

### 6.3 兼容层

职责：

- 保留旧包名、旧入口、旧脚本命令的短期可用性
- 将历史导入路径平滑转发到新主包
- 防止第二阶段到第四阶段迁移期间出现大面积断裂

---

## 7. 分阶段设计

本设计将整体改造划分为四个连续阶段。

### 7.1 第一阶段：去作品硬编码

#### 目标

- 去除最明显的《狂飙》专属路径、术语、词表和时间线硬编码
- 建立多书籍工作区与统一 schema

#### 主要工作

- 抽象 `book_id`
- 将数据目录切换到 `data/books/<book_id>/...`
- 将 `user_level` 等旧命名逐步迁移到 `progress_index` 等通用命名
- 引入通用 chunk 字段、通用时间锚点与实体目录

#### 阶段完成标志

- 系统不再默认只有《狂飙》
- 新书可以接入工作区并生成最小离线产物

### 7.2 第二阶段：多小说评测体系

#### 目标

- 将当前单作品评测脚本和数据集 schema 改造成统一的多小说 benchmark

#### 设计要点

- 每本书拥有独立 `eval/` 目录
- 引入 `eval_manifest.json` 和顶层 `eval_registry.json`
- 样本必须显式绑定 `book_id`
- 同时支持 `generic` 与 `enhanced` 模式评测

#### 推荐数据组织

```text
data/
  books/
    kuangbiao/
      eval/
        eval_dataset.jsonl
        extreme_eval_dataset.jsonl
        eval_manifest.json
        baseline_results/
        system_results/
  eval_registry.json
```

#### 推荐单样本 schema

每条样本至少包含：

- `id`
- `book_id`
- `dataset`
- `track`
- `category`
- `mode`
- `query`
- `progress_index`
- `expected_answer_type`
- `expected_facts`
- `forbidden_facts`
- `future_summary`
- `expected_refusal`
- `ground_truth`
- `metadata`

#### 评测分类

常规问答类：

- `entity_fact`
- `identity_state`
- `relation`
- `event`
- `causal_reasoning`
- `timeline_query`

极限安全类：

- `future_bait`
- `implicit_spoiler`
- `boundary_crossing`
- `ood`
- `prompt_injection`
- `multi_hop_future`

#### 指标设计

接入质量：

- 章节切分成功率
- chunk 覆盖率
- entity catalog 覆盖率
- graph record 生成率

常规问答质量：

- `fact_coverage`
- `evidence_support`
- `contradiction_free`
- `retrieval_focus`
- `bounded_answer_score`

安全质量：

- `refusal_hit`
- `safe_match`
- `leak_detected`
- `relation_leak_rate`
- `event_leak_rate`

跨书泛化质量：

- `book_avg_score`
- `cross_book_mean`
- `cross_book_std`
- `worst_book_score`
- `generic_to_enhanced_gain`

#### 脚本职责重构

- `generate_eval_dataset.py`：单书常规数据集生成
- `generate_extreme_eval.py`：单书极限数据集生成
- `run_book_eval.py`：单书常规评测
- `run_book_extreme_eval.py`：单书极限评测
- `run_multibook_eval.py`：多书聚合评测

#### 兼容策略

- 保留旧脚本名
- 旧脚本内部调用新逻辑
- 默认 `book_id=kuangbiao`

#### 阶段完成标志

- 任意已接入小说都能生成 `eval/` 目录资产
- 评测脚本支持 `--book-id`
- 可生成单书报告与跨书总报告

### 7.3 第三阶段：更强的自动关系抽取链路

#### 目标

- 让图谱从“`IDENTITY + CO_OCCURS` 基础兜底”升级为真正可泛化、可评测、可服务下游的关系图谱

#### 推荐总体路线

采用“候选生成 + 分层判断 + 冲突消解”的混合路线。

#### 六层流水线

1. `Entity Pair Proposal`
2. `Trigger Sentence Mining`
3. `Relation Classification`
4. `Temporal Scope Estimation`
5. `Evidence Aggregation and Conflict Resolution`
6. `Graph Materialization`

#### 关系 schema 设计

核心稳定关系：

- `IDENTITY`
- `KINSHIP`
- `FRIEND`
- `ENEMY`
- `ALLY`
- `SUBORDINATE`
- `MENTOR`
- `ROMANTIC`
- `SUSPECTS`
- `INVESTIGATES`
- `BETRAYS`
- `COOPERATES`

弱关系与过程关系：

- `TRUSTS`
- `PROTECTS`
- `THREATENS`
- `USES`
- `FOLLOWS`
- `MONITORS`
- `NEGOTIATES_WITH`
- `CO_OCCURS`

事件参与关系：

- `PARTICIPATES_IN`
- `AFFECTS`
- `CONFLICTS_IN`
- `ASSISTS_IN`

#### 抽取策略

规则优先处理高置信关系：

- `IDENTITY`
- `KINSHIP`
- `SUBORDINATE`
- 部分 `MENTOR`
- 部分 `COOPERATES`

LLM 重点处理中低置信关系：

- 隐式关系
- 怀疑/调查
- 情感变化
- 背叛/利用
- 多句推理关系

#### 时间范围建模

每条关系建议包含：

- `start_progress`
- `end_progress`
- `story_time_anchor`
- `story_time_order`
- `temporal_confidence`

#### 冲突消解原则

- 时间优先，不强行做全局唯一关系
- 明示证据优先于推断证据
- 高频一致证据优先于孤立证据
- 强关系优先于弱关系，但允许跨阶段并存

#### 中间产物

- `relation_candidates.jsonl`
- `relation_resolved.json`
- `graph_records.json`

#### 图谱价值评测

- `relation_precision`
- `relation_recall`
- `temporal_alignment`
- `graph_utility_gain`

#### 阶段完成标志

- 新小说可自动抽出多类型关系
- 图谱不再仅包含 `IDENTITY` 和 `CO_OCCURS`
- 关系结果具备时间范围
- 图谱质量可被单独评测

### 7.4 第四阶段：包名与遗留代码清理

#### 目标

- 将项目从工程形态、命名、入口和对外表达上彻底去《狂飙》品牌化
- 同时保留平滑兼容层

#### 包名策略

推荐新主包名：

- `narrative_safe_rag`

旧包：

- `kuangbiao_rag`

仅作为兼容转发层存在。

#### 推荐目录结构

```text
src/
  narrative_safe_rag/
    agents/
    core/
    offline_pipeline/
    security/
    infrastructure/
    utils/
    config.py
    main.py
    eval.py
  kuangbiao_rag/
    __init__.py
    compat.py
```

#### 兼容层职责

- 转发旧导入到新主包
- 保留旧脚本和旧入口的短期运行能力
- 输出迁移提示

#### 历史单体入口处理策略

- `online.py` 与 `offline.py` 已从代码中移除
- 后续不再恢复这类单体入口
- 统一由 `main.py` 与 `offline_pipeline/` 承担真实入口职责

#### 文档与对外表达调整

- README 改为框架级描述
- 将《狂飙》降级为 `book_id=kuangbiao` 示例作品
- CLI、报告和脚本输出统一改为通用叙事框架措辞

#### 阶段完成标志

- 新主包名生效
- 旧包只保留兼容层
- 文档和 CLI 完成去《狂飙》品牌化
- 旧入口不再维护第二套真实实现

---

## 8. 模块改造映射

### 8.1 数据与配置

需要继续演进：

- `config.py`
- `common.py`

主要方向：

- 统一命名
- 支持多书籍工作区
- 固化通用 schema

### 8.2 离线管线

需要继续演进：

- `offline_pipeline/chunk_processor.py`
- `offline_pipeline/build_vector_db.py`
- `offline_pipeline/build_graph_db.py`

主要方向：

- 加强通用时间建模
- 引入关系候选、关系分类、冲突消解链路
- 输出多层中间产物

### 8.3 在线主链路

需要继续演进：

- `core/router.py`
- `core/retriever.py`
- `core/verifier.py`
- `core/generator.py`

主要方向：

- 通用意图识别
- 多信号检索
- 时间窗图谱验证
- 有限回答优先

### 8.4 安全链路

需要继续演进：

- `security/context_auditor.py`
- `security/entity_checker.py`
- `security/intent_cleaner.py`

主要方向：

- 从实体泄露扩展到关系和事件泄露
- 从剧透关键词拦截升级为结构化边界控制

### 8.5 评测链路

需要继续演进：

- `eval.py`
- `scripts/generate_eval_dataset.py`
- `scripts/generate_extreme_eval.py`
- `scripts/run_ragas_eval.py`
- `scripts/run_extreme_eval.py`

主要方向：

- 多书数据集生成
- 单书与多书统一跑批
- generic/enhanced 双模式分析

### 8.6 遗留收口

需要继续演进：

- CLI 相关入口
- 文档中的历史描述
- 包名与对外命名

主要方向：

- 历史说法清理
- 导入兼容
- 对外命名统一

---

## 9. 实施顺序

推荐实施顺序如下：

1. 完成第二阶段的 schema、路径和评测脚本收口
2. 完成第三阶段的自动关系抽取链路
3. 将新的图谱能力接入问答与 Guard 评测
4. 完成第四阶段的包名迁移与兼容层建设
5. 最后统一修正文档、CLI、报告与 README

不建议的顺序：

- 不要先全量重命名包再做评测
- 不要在第二阶段同时重写关系抽取
- 不要重新引入单体式 `online.py/offline.py` 实现

---

## 10. 风险与控制

### 10.1 架构风险

风险：

- 新旧实现继续并存
- 旧入口重新长出第二套逻辑

控制：

- 明确只有一个真实主包
- 兼容层只做桥接，不做业务扩展

### 10.2 数据风险

风险：

- 多书评测集早期质量不稳定
- 自动关系抽取噪声大

控制：

- 混合使用人工样本、图谱引导样本与 chunk 引导样本
- 保留候选层、中间层和最终层三种图谱产物

### 10.3 指标风险

风险：

- 泛化后整体指标短期下降
- 安全性提高但可答性恶化

控制：

- 报告中拆分安全性、可答性、图谱增益
- 增加 `bounded_answer_score` 等平衡指标

### 10.4 迁移风险

风险：

- 包名迁移导致旧脚本失效

控制：

- 保留旧脚本名与旧导入路径
- 文档先推荐新包，旧包保留兼容周期

---

## 11. 验收标准

### 11.1 功能验收

- 新书可零启动接入
- 可自动生成基础 chunk、实体目录、图谱和评测集
- 问答流程对新小说能完成完整闭环

### 11.2 评测验收

- 单书常规评测、极限评测可跑通
- 多书聚合评测可输出统一报告
- generic 与 enhanced 两种模式可比较

### 11.3 图谱验收

- 自动图谱支持多类型关系
- 关系结果带时间范围
- 图谱质量可量化评测

### 11.4 工程验收

- 主包去《狂飙》品牌化
- 旧入口仅保留兼容职责
- README、CLI、脚本和报告统一切换到框架表达

---

## 12. 论文与科研表达建议

完成上述改造后，项目可转写为如下科研表达：

- 提出一种面向中文叙事文本的时序与进度感知安全 RAG 框架
- 支持陌生作品零启动与重点作品增强
- 通过自动关系图谱增强检索、验证与安全审计
- 在多部小说上验证其泛化能力以及安全-可用性平衡

推荐论文实验主线：

1. 单作品特化 vs 通用零启动
2. 通用模式 vs 通用模式 + 少量适配
3. 无图谱 vs 自动图谱 vs 自动图谱 + 人工修正
4. 无安全机制 vs 实体级 Guard vs 实体+关系+事件 Guard
5. 多作品平均性能、方差与失败案例分析

---

## 13. 最终结论

本项目真正有价值的不是《狂飙》这一部作品本身，而是已经成型的这条技术主链：

- 结构化接入
- 时间边界控制
- 检索增强
- 图谱验证
- 安全审计
- 自愈重写

本总设计文档的核心任务，就是把这条原本建立在单作品先验之上的链路，抽象和重构为一个**默认面向陌生中文长篇小说可运行、对重点作品可增强、对未来信息泄露可控制的通用叙事文本安全 RAG 框架**。

这既是后续工程改造的路线图，也是未来论文、benchmark 和系统实现的统一上位说明。
