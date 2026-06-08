# 中文叙事文本安全 RAG 骨架先行重构设计

## 1. 目标

本次重构不直接追求算法增强，而是优先把当前仓库从“单作品系统演化中的代码集合”收口成“可承载后续四阶段演进的通用框架骨架”。

本轮完成后应达到：

- 新主包使用中性命名 `narrative_safe_rag`
- 代码边界按 `application / domain / infrastructure / pipelines / retrieval / safety / generation / workspace` 分层
- 旧包 `kuangbiao_rag` 继续保留，作为兼容层存在
- 主入口脚本优先调用新主包
- 后续第二到第四阶段可以在新骨架内持续迁移，而不必再次大规模改目录

截至当前实现，以上目标已完成，`narrative_safe_rag` 已接管主运行内核，`kuangbiao_rag` 主要保留兼容职责。

## 2. 范围

本轮包含：

- 创建 `src/narrative_safe_rag/` 主包
- 建立分层目录和最小包装模块
- 将当前主链能力通过包装层映射到新主包
- 将主入口脚本逐步切换到新主包
- 更新 README 中最关键的结构说明

本轮不包含：

- 深改检索时间建模
- 深改关系抽取和图谱增强
- 大规模改造评测体系
- 删除旧包 `kuangbiao_rag`

## 3. 设计原则

- 骨架先行，逻辑后迁
- 新包优先，对旧包兼容
- 先改入口，再逐层内迁
- 不引入新依赖
- 保持 Windows / PowerShell 兼容

## 4. 目标结构

```text
src/
  narrative_safe_rag/
    application/
    domain/
    generation/
    infrastructure/
    pipelines/
      offline/
    retrieval/
    safety/
    workspace/
    cli.py
    config.py
    eval.py
    main.py

  kuangbiao_rag/
    ...  # 继续保留为兼容实现
```

## 5. 模块映射

### 5.1 新主包中的顶层入口

- `narrative_safe_rag.config` -> 新主包真实实现
- `narrative_safe_rag.main` -> 新主包真实实现
- `narrative_safe_rag.eval` -> 新主包真实实现
- `narrative_safe_rag.cli` -> 暂时保留 CLI 兼容包装

### 5.2 分层目录映射

- `workspace.settings` -> `Settings`
- `domain.common` -> `common.py`
- `application.rag_agent` -> `agents.rag_agent`
- `generation.router` -> `core.router`
- `generation.generator` -> `core.generator`
- `retrieval.retriever` -> `core.retriever`
- `retrieval.reranker` -> `core.reranker`
- `retrieval.verifier` -> `core.verifier`
- `safety.intent_cleaner` -> `security.intent_cleaner`
- `safety.context_auditor` -> `security.context_auditor`
- `safety.entity_checker` -> `security.entity_checker`
- `infrastructure.chroma_client` -> `infrastructure.chroma_client`
- `infrastructure.neo4j_client` -> `infrastructure.neo4j_client`
- `infrastructure.llm_services` -> `infrastructure.llm_services`
- `pipelines.offline.chunk_processor` -> `offline_pipeline.chunk_processor`
- `pipelines.offline.build_vector_db` -> `offline_pipeline.build_vector_db`
- `pipelines.offline.build_graph_db` -> `offline_pipeline.build_graph_db`

## 6. 入口切换策略

- `scripts/start_cli.py`、`scripts/rebuild_all.py` 等主入口优先改用 `narrative_safe_rag`
- `README` 中的核心包描述优先指向新主包
- 旧 `kuangbiao_rag` 导入路径不主动移除，避免现有脚本或笔记失效

## 7. 阶段边界

### 阶段 1

- 完成中性主包和分层骨架
- 完成主入口切换
- 保持旧包兼容

### 阶段 2

- 将 `config / common / main / offline pipelines` 迁入新包真实实现

### 阶段 3

- 将 `retrieval / generation / safety / agents` 迁入新包真实实现

### 阶段 4

- 完成 `infrastructure / eval / eval_dataset_builder` 迁移
- 将旧包压缩为兼容层
- 更新 README 与工程口径

## 8. 验收标准

- `src/narrative_safe_rag/` 已成为真实主运行包
- 主链脚本能从新主包导入
- `python -m compileall src scripts` 通过
- `GetDiagnostics` 不产生新增错误
- 旧 `kuangbiao_rag` 兼容路径仍可保留
