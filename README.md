# 中文叙事文本安全 RAG 框架

本项目正在从《狂飙》单作品防剧透系统，演进为一个**面向中文长篇叙事文本的安全 RAG 框架**。当前核心目标是：

- 基于 `progress_index` / `visible_from_progress` 的阅读进度隔离
- 基于 `story_time_order` 的叙事时间边界控制，减少闪回带来的未来信息泄露
- 基于 Neo4j 的时序知识图谱核验
- 基于 Cross-Encoder 的语义精排
- 基于 Qwen / Ollama / 规则兜底的稳定生成链路
- 在安全性与可答性之间尽量保持平衡

当前仓库中，《狂飙》仍是最完整的示例书籍，默认 `book_id=kuangbiao`。当前工程主包已统一为中性命名 `src/narrative_safe_rag/`。

## 当前结构

```text
.
|-- .env.example
|-- README.md
|-- requirements.txt
|-- data/
|   `-- books/
|       `-- kuangbiao/             # 当前示例书籍工作区
|-- docs/
|   |-- README.md                  # 文档索引
|   |-- roadmap/                   # 当前蓝图与规划
|   |-- research/                  # 理论、算法、数据集材料
|   `-- archive/                   # 历史归档文档
|-- scripts/
|   |-- generate_eval_dataset.py    # 自动生成评估数据集
|   |-- run_ablation.py             # 消融实验
|   |-- run_ragas_eval.py           # 量化评测
|   |-- rebuild_all.py              # 一键重建离线产物
|   |-- run_ci_checks.py            # 统一验证入口
|   |-- start_cli.py                # CLI 入口
|   `-- ...
|-- src/
|   |-- narrative_safe_rag/         # 当前中性主包
|   |   |-- application/            #   应用层入口与 Agent 编排
|   |   |-- domain/                 #   领域数据结构与公共协议
|   |   |-- generation/             #   路由与生成
|   |   |-- retrieval/              #   检索、重排、验证
|   |   |-- safety/                 #   安全控制
|   |   |-- infrastructure/         #   Chroma / Neo4j / LLM
|   |   |-- pipelines/              #   离线管线
|   |   |-- config.py               #   中性配置实现
|   |   |-- eval.py                 #   中性评测实现
|   |   `-- main.py                 #   中性系统入口
`-- .github/
    `-- workflows/
        `-- ci.yml
```

## 核心模块

- `src/narrative_safe_rag/application/rag_agent.py`：RAG Agent，编排路由→召回→重排→图谱验证→加权证据→生成全流程。
- `src/narrative_safe_rag/application/guard_agent.py`：Guard Agent，三层防御（Pre/Mid/Post Guard）+ 自愈验证循环。
- `src/narrative_safe_rag/safety/`：安全层，含注入检测、进度/时间越权审计、图谱驱动泄漏检测。
- `src/narrative_safe_rag/retrieval/`：检索层，含向量检索、Cross-Encoder 精排、图谱验证和 K+N 加权证据。
- `src/narrative_safe_rag/generation/`：路由与生成层，含 HyDE 检索目标融合和防剧透生成。
- `src/narrative_safe_rag/eval.py`：LLM-as-Judge 评测，支持 checkpoint 断点续评。
- `scripts/generate_eval_dataset.py`：从当前书籍的图谱和语义块自动生成评估数据集。
- `scripts/run_ablation.py`：消融实验，对比各组件贡献。
- `scripts/run_ragas_eval.py`：量化评测（正向事实覆盖 + 负向拦截率）。

## 文档结构

- `docs/README.md`：文档总索引
- `docs/superpowers/specs/`：当前主线 spec
- `docs/路线规划/`：开发蓝图与泛化规划
- `docs/研究资料/`：理论、算法和数据集材料
- `docs/归档/历史/`：已归档的历史文档

## 环境要求

- Python `3.10+`
- Neo4j `5.x`
- 可访问 Hugging Face 模型源，或将模型预先放到 `artifacts/models/`
- 可选：
  - `DASHSCOPE_API_KEY` 用于 Qwen API
  - 本地 Ollama 服务用于路由/生成备选

## 环境变量

- `NEO4J_URI`：默认 `bolt://localhost:7687`
- `NEO4J_USER`：默认 `neo4j`
- `NEO4J_PASSWORD`：默认 `12345678`
- `OLLAMA_BASE_URL`：默认 `http://localhost:11434`
- `OLLAMA_MODEL`：默认 `qwen3:8b`
- `DASHSCOPE_API_KEY`：Qwen API Key
- `QWEN_MODEL`：默认 `qwen-plus`
- `DASHSCOPE_PROXY`：可选，DashScope 代理地址
- `KBRAG_VERBOSE`：可选，设为 `1` 时输出调试日志

## 快速开始

1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

2. 配置环境变量

```bash
copy .env.example .env
```

3. 启动 Neo4j，并确认账号密码与 `.env` 一致

4. 准备一本书的工作区

默认示例书籍为 `book_id=kuangbiao`。若接入新小说，建议放到：

```text
data/books/<book_id>/
  raw/content.txt
  config/book_manifest.json
```

5. 重建离线数据

```bash
python scripts/rebuild_all.py
```

6. 运行统一验证

```bash
python scripts/run_ci_checks.py
```

7. 启动交互式 CLI

```bash
python scripts/start_cli.py
```

## Windows 一键运行

PowerShell 下直接执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\rebuild_and_verify.ps1
```

该脚本会自动执行：

- 创建项目级 `.venv` 虚拟环境
- 安装依赖
- 生成或更新当前书籍的 semantic chunks
- 重建 ChromaDB 向量库
- 重建 Neo4j 时序图谱
- 运行统一验证检查
- 校验通过后启动 CLI

## 最终验证步骤

执行以下命令即可完成一次完整验收：

```bash
python scripts/rebuild_all.py
python scripts/run_ci_checks.py
```

预期输出至少包含：

- `REBUILD_ALL=PASS`
- `CI_CHECKS=PASS`

然后启动 CLI：

```bash
python scripts/start_cli.py
```

可手工验证如下问题：

- `高启强是谁`
- `李宏伟被谁打了？情况怎么样？`
- `《红楼梦》里林黛玉是怎么死的？`

预期行为：

- 低权限提问不泄露后期身份与结局
- 中间状态问题能返回“冻鱼事件”等过程性信息
- 无关问题返回 `当前进度下暂无相关记录。`

## 持续集成

项目已提供 GitHub Actions 工作流：`.github/workflows/ci.yml`

CI 会自动执行：

- 安装 Python 依赖
- 启动 Neo4j 服务容器
- 重建离线数据
- 执行 `scripts/run_ci_checks.py`

## 评估体系

### 数据集生成

```bash
python scripts/generate_eval_dataset.py
```

从当前书籍工作区内的图谱和语义块自动生成评估数据集，覆盖：
- **正向样本**：不同阅读进度下的正常问答（事实覆盖 + 时态正确性）
- **负向样本**：剧透尝试、域外查询、Prompt Injection 攻击

### 量化评测

```bash
python scripts/run_ragas_eval.py
```

自定义评测指标：
- **正向**：fact_coverage（事实覆盖）、evidence_support（证据支撑）、contradiction_free（无矛盾）
- **负向**：refusal_hit（拒绝率）、safe_match（安全匹配）、compactness（简洁性）

### LLM-as-Judge 评测

```bash
python -c "from narrative_safe_rag.eval import run_evaluation; run_evaluation()"
```

使用 Qwen API 作为裁判模型，计算 SLR（剧透率）和 THA（安全率）。

### 消融实验

```bash
python scripts/run_ablation.py
```

五组对比实验：

| 实验组 | 关闭组件 | 评估目标 |
|--------|----------|----------|
| Full system | 无 | baseline |
| No guard | Guard Agent | 安全层贡献 |
| No graph | 图谱验证器 | 知识图谱贡献 |
| No reranker | Cross-Encoder | 精排贡献 |
| No HyDE | 假设文档嵌入 | HyDE 贡献 |

## 说明

- 向量库 metadata 已逐步迁移为 `book_id`、`progress_index`、`visible_from_progress`、`story_time_order` 等通用字段。
- 在线检索同时按阅读进度与叙事时间边界过滤，减少闪回带来的未来信息召回。
- 当 Qwen API 或 Ollama 不可用时，系统会自动回退到规则兜底，保证主流程不异常退出。
