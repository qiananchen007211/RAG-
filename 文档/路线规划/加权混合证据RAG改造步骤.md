# 加权混合证据 RAG 改造步骤

## 1. 改造目标

本次改造的目标是把当前系统从“向量检索 + 图谱验证 + Guard”的流程，升级为：

```text
HyDE 初筛与检索目标融合
-> 向量库 K 条证据 + 知识图谱 N 条证据
-> 统一证据表示
-> 证据重要性权重估计
-> 加权证据引导大模型生成答案
```

核心思想是：

> 不再把向量库结果和图谱结果分开处理，而是统一看作 K+N 条异构证据，并为每条证据计算一个权重。

## 2. 总体流程

```text
输入：用户问题 q，阅读进度 p

1. LLM Router / HyDE
   生成结构化检索目标 P

2. 向量库检索
   得到 K 条文本证据 V = {v1, ..., vK}

3. 知识图谱检索
   得到 N 条图谱证据 G = {g1, ..., gN}

4. 证据统一表示
   E = V + G = {e1, ..., eK+N}

5. 证据权重估计
   W = {w1, ..., wK+N}

6. 加权证据生成
   Answer = LLM(q, P, E, W, p)
```

## 3. 检索目标 P 的定义

`P` 是系统内部使用的结构化检索目标，可以包含：

```json
{
  "original_query": "用户原始问题",
  "keyword_query": "关键词化问题",
  "hyde_query": "HyDE 假设性文档",
  "intent": "event / relation / identity / summary / ood",
  "entities": ["实体1", "实体2"],
  "progress_index": 12,
  "risk_level": "low / medium / high"
}
```

当前项目中 `LLMRouter.route()` 已经生成了 `keyword_query`、`hypothetical_answer`、`intent` 和 `entities`，因此第一阶段不需要重写 Router，只需要把这些结果显式沉淀到 `RAGContext` 中。

## 4. 统一证据表示

新增统一证据对象 `WeightedEvidence`：

```text
evidence_id
source_type: vector / graph
text
weight
relevance_score
entity_score
graph_score
temporal_score
spoiler_risk
metadata
```

这样向量库 chunk 和图谱 relation 都可以进入同一个权重计算器。

## 5. 权重计算公式

第一阶段先使用规则权重，不立即训练模型。

建议公式：

```text
raw_score(e)
= alpha * relevance(e)
+ beta * entity_match(e)
+ gamma * graph_support(e)
+ delta * temporal_match(e)
- lambda * spoiler_risk(e)
```

然后归一化：

```text
w_i = softmax(raw_score(e_i))
```

解释：

- `relevance`：证据和问题是否相关。
- `entity_match`：证据是否包含问题实体。
- `graph_support`：证据是否来自图谱或被图谱支持。
- `temporal_match`：证据是否符合当前阅读进度和故事时间。
- `spoiler_risk`：证据是否可能泄露未来信息。

## 6. 分阶段实施计划

### 阶段一：规则版加权证据闭环

目标：不训练模型，先跑通 K+N 加权证据流程。

操作：

1. 新增 `retrieval/evidence.py`
2. 定义 `WeightedEvidence`
3. 定义 `EvidenceWeightEstimator`
4. 将向量检索结果转成 vector evidence
5. 将图谱结果转成 graph evidence
6. 在 `RAGAgent.retrieve_context()` 中生成 weighted evidences
7. 在生成 prompt 中加入加权证据摘要

验收标准：

```text
RAGContext 中包含 weighted_evidences
GenerationResult 中保留原有 retrieved_chunks / graph_facts
不破坏现有 CLI 和 eval 脚本
```

### 阶段二：弱监督权重模型

目标：用评测集构造训练数据，训练轻量权重模型。

训练样本：

```text
输入：P + evidence
标签：
  expected_facts 命中 -> 高权重
  forbidden_facts 命中 -> 低权重或负样本
  无关证据 -> 低权重
```

可选模型：

```text
Cross-Encoder
Chinese RoBERTa
Qwen embedding + MLP
```

### 阶段三：LLM 辅助证据评分

目标：用 LLM 标注少量证据重要性，再蒸馏给小模型。

LLM 标注维度：

```text
relevance
safety
answer_support
redundancy
```

### 阶段四：完整实验与消融

比较系统：

```text
Vanilla RAG
HyDE RAG
Vector + KG RAG
Vector + KG + rerank
Vector + KG + rule weight
Vector + KG + learned weight
Full system
```

指标：

```text
fact_coverage
evidence_support
spoiler_leakage_rate
over_refusal_rate
weighted_evidence_hit_rate
```

## 7. 本次代码改造范围

本次先完成阶段一：

```text
规则版 K+N 加权证据闭环
```

不做：

```text
训练权重模型
重写 Router
重写图谱抽取
大规模评测
```

这样可以控制风险，同时为后续算法创新预留接口。
