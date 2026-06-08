# TA-RAG：时序与权限感知检索增强生成的形式化理论体系

> **TA-RAG: Temporal and Authority-Aware Retrieval-Augmented Generation**
> 一种面向长周期状态动态演变知识库的零泄露合规流式文本生成范式

---

## 1. 科学问题命名与定义 (Problem Nomenclature & Definition)

### 1.1 范式命名

本文将该技术范式统一正式命名为 **TA-RAG (Temporal and Authority-Aware Retrieval-Augmented Generation，时序与权限感知检索增强生成)**。该范式旨在解决传统检索增强生成（RAG）系统在面对具备时序动态演变特征与多租户权限隔离需求的知识库时，所暴露出的根本性安全缺陷。

### 1.2 核心科学问题定义

**定义 1.1（TA-RAG 核心问题）** 给定一个长周期状态动态演变的非结构化知识库 $\mathcal{K}$，以及一组具备异构权限凭证与不同时序阅读进度的用户查询 $\{Q_1, Q_2, \dots, Q_m\}$，TA-RAG 系统的核心科学挑战在于：

$$\text{在保证严谨的多租户权限隔离} \wedge \text{动态时间线快照一致性的前提下，实现：}$$
$$\forall Q_j, \quad \mathcal{L}_{\text{future}}(A_j \mid \lambda_j, \Gamma(Q_j)) = \emptyset \quad \wedge \quad \mathcal{H}_{\text{temporal}}(A_j) = 0$$

其中：
- $\mathcal{L}_{\text{future}}(\cdot)$ 表示**未来信息泄露函数（Future-Information Leakage Function）**，度量生成响应 $A_j$ 中包含的超出用户当前时序权限的未来信息集合；
- $\mathcal{H}_{\text{temporal}}(\cdot)$ 表示**时序幻觉度量函数（Temporal Hallucination Metric）**，度量响应中违背时序因果一致性的事物；
- $\lambda_j$ 为用户 $j$ 的权限凭证等级；
- $\Gamma(Q_j)$ 为从用户提问中提取并消解的时序线索函数。

换言之，TA-RAG 系统的优化目标为：在零未来信息泄露与零时序幻觉的硬约束下，最大化生成响应的信息量与用户查询的相关性。

### 1.3 与经典 RAG 的本质区别

经典 RAG 系统隐含假设知识库为静态快照，所有文档对所有用户等权可见。TA-RAG 引入两个正交约束轴：

1. **权限轴（Authority Axis）**：知识语义块携带物理权限阈值标签，系统必须执行严格的多租户访问控制；
2. **时序轴（Temporal Axis）**：知识语义块与图谱关系边均具备时序存在区间属性，系统必须保证用户仅能感知其阅读进度时间戳之前的快照状态。

---

## 2. 数学符号系统 (Mathematical Notation System)

### 2.1 全局符号表

| 符号 | 定义域 / 取值范围 | 语义描述 |
|:---|:---|:---|
| $D = \{c_1, c_2, \dots, c_n\}$ | 幂集 $2^{\mathcal{C}}$ | 文档语义块全集，其中 $c_i$ 为单个语义块 |
| $Q$ | $\mathcal{Q}$ | 用户自然语言查询（Query） |
| $\lambda$ | $\mathbb{N}^+$ | 用户当前权限凭证等级（正整数），数值越大权限越高 |
| $P_i$ | $\mathbb{N}^+$ | 语义块 $c_i$ 的物理权限阈值，表示访问该块所需的最低权限等级 |
| $T_i$ | $\mathbb{N}$ | 语义块 $c_i$ 的时序坐标（时间戳），对应其所属叙事阶段的时间线标识 |
| $(P_i, T_i)$ | $\mathbb{N}^+ \times \mathbb{N}$ | 语义块 $c_i$ 的双轴元数据标签 |
| $G = (V, E)$ | — | 时序动态属性图谱，$V$ 为实体节点集，$E$ 为关系边集 |
| $e = (u, v, r, t_{\text{start}}, t_{\text{end}})$ | $V \times V \times \mathcal{R} \times \mathbb{N} \times \mathbb{N}$ | 图谱中的一条时序属性关系边 |
| $\Gamma(Q)$ | $\mathbb{N}$ | 时序线索消解函数：从用户提问中提取时序线索并映射为时间线整数值 |
| $\sigma(\cdot)$ | $(0, 1)$ | Sigmoid 归一化函数：$\sigma(x) = \frac{1}{1 + e^{-x}}$ |
| $\alpha, \beta$ | $[0, 1]$ | 多信号融合权重系数，满足 $\alpha + \beta = 1$ |
| $C$ | $2^D$ | 经双轴约束过滤后的候选语义子集，$C \subseteq D$ |
| $S(c_i)$ | $\mathbb{R}$ | 语义块 $c_i$ 经多信号融合后的最终相关性得分 |
| $A$ | $\mathcal{A}$ | 大语言模型生成的响应文本 |
| $E_{\text{draft}}$ | $2^{\mathcal{E}}$ | 从草稿响应 $A_{\text{draft}}$ 中抽取的实体集合 |
| $E_{\text{allow}}(\lambda)$ | $2^{\mathcal{E}}$ | 基于当前权限与时序凭证 $\lambda$ 解出的合法实体白名单集合 |
| $E_{\text{leak}}$ | $2^{\mathcal{E}}$ | 泄露实体集合，定义为 $E_{\text{draft}} \setminus E_{\text{allow}}(\lambda)$ |
| $K_{\text{max}}$ | $\mathbb{N}^+$ | 自愈迭代循环的最大迭代阈值 |
| $\Psi$ | $\mathcal{A} \times 2^{\mathcal{E}} \times \mathcal{Q} \to \mathcal{A}$ | 自愈重写状态转移函数 |

### 2.2 补充定义

**定义 2.1（时序线索消解函数 $\Gamma$）** 给定用户查询 $Q$，$\Gamma: \mathcal{Q} \to \mathbb{N}$ 将查询中隐含的时序语义线索映射为离散的时序坐标整数值。该函数在工程实现中通过分段常值映射实现：

$$\Gamma(Q) = \begin{cases} T_1, & \text{if } \lambda(Q) \le \tau_1 \\ T_2, & \text{if } \tau_1 < \lambda(Q) \le \tau_2 \\ T_3, & \text{if } \lambda(Q) > \tau_2 \end{cases}$$

其中 $\tau_1, \tau_2$ 为叙事阶段分界阈值，$T_1 < T_2 < T_3$ 为对应阶段的时序坐标值。

---

## 3. 双轴约束检索的形式化 (Formalization of Dual-Axis Constrained Retrieval)

### 3.1 物理截断硬过滤 (Hard Physical Boundary)

**定义 3.1（双轴可行域）** 给定用户权限凭证 $\lambda \in \mathbb{N}^+$ 及查询 $Q$，从全集 $D$ 中筛选出的候选语义子集 $C \subseteq D$ 必须严格满足以下双轴物理安全约束：

$$C = \left\{ c_i \in D \;\middle|\; P_i \le \lambda \;\wedge\; T_i \le \Gamma(Q) \right\}$$

其中：
- **权限约束** $P_i \le \lambda$ 确保用户仅能触达权限阈值不超过其凭证等级的语义块，实现多租户物理隔离；
- **时序约束** $T_i \le \Gamma(Q)$ 确保用户仅能感知其当前阅读进度时间戳之前的语义块，杜绝未来信息前向泄露。

**定理 3.1（硬过滤的安全单调性）** 若 $\lambda_1 \le \lambda_2$，则 $C(\lambda_1) \subseteq C(\lambda_2)$。即权限等级的提升单调扩展可访问语义子集，不会导致已授权信息的丢失。

*证明*：$\forall c_i \in C(\lambda_1)$，有 $P_i \le \lambda_1 \le \lambda_2$ 且 $T_i \le \Gamma(Q)$，故 $c_i \in C(\lambda_2)$。$\square$

### 3.2 多信号得分融合重排 (Multi-Signal Score Blending)

在硬过滤产生的可行域 $C$ 内，系统需要对候选语义块进行精细化的相关性重排序。本文将最终得分函数形式化为多信号集成为模型：

**定义 3.2（融合得分函数）** 对于任意 $c_i \in C$，其融合相关性得分定义为：

$$S(c_i) = \alpha \cdot \sigma\!\left(\text{CrossEncoder}(Q, c_i)\right) + \beta \cdot \text{EntityRecall}(Q, c_i)$$

其中：
- $\text{CrossEncoder}(Q, c_i)$ 为交叉编码器对 $(Q, c_i)$ 对的原始打分，经 Sigmoid 函数 $\sigma(\cdot)$ 归一化至 $(0, 1)$ 区间；
- $\text{EntityRecall}(Q, c_i)$ 为查询 $Q$ 与语义块 $c_i$ 之间的实体召回率，定义为：

$$\text{EntityRecall}(Q, c_i) = \frac{|\mathcal{E}(Q) \cap \text{Mention}(c_i)|}{|\mathcal{E}(Q)|}$$

其中 $\mathcal{E}(Q)$ 为从查询 $Q$ 中抽取的实体集合，$\text{Mention}(c_i)$ 为语义块 $c_i$ 中提及的实体集合。

- 融合权重满足约束 $\alpha + \beta = 1$，且当查询未识别到词典实体时（即 $|\mathcal{E}(Q)| = 0$），系统退化为纯语义匹配模式：$S(c_i) = \sigma(\text{CrossEncoder}(Q, c_i))$。

**定义 3.3（最终排序与截断）** 经融合得分排序后，最终送入生成阶段的语义块集合为：

$$C^* = \left\{ c_i \in C \;\middle|\; S(c_i) > \theta_{\text{rel}} \right\} \cap \text{Top-}B(C, S)$$

其中 $\theta_{\text{rel}}$ 为相关性保留阈值，$B$ 为上下文预算（context budget），$\text{Top-}B(C, S)$ 表示按 $S(\cdot)$ 降序排列的前 $B$ 个元素。

---

## 4. 时序图谱动态覆盖的逻辑消解 (Logical Resolution of Temporal Graph Dynamic Overriding)

### 4.1 时序属性边的 Append-Only 模型

**定义 4.1（时序属性关系边）** 时序动态属性图谱 $G = (V, E)$ 中的每条关系边 $e \in E$ 定义为五元组：

$$e = (u, v, r, t_{\text{start}}, t_{\text{end}})$$

其中 $u, v \in V$ 为实体节点，$r \in \mathcal{R}$ 为关系类型，$t_{\text{start}}, t_{\text{end}} \in \mathbb{N}$ 分别为该关系的有效起始时序坐标与终止时序坐标。系统采用 **Append-Only** 策略：当实体间关系发生演变时，不物理删除或修改已有边，而是追加一条新的时序属性边，旧边自然通过时间窗淘汰机制失效。

### 4.2 滑动窗口时序校验 (Sliding Window Temporal Check)

**定义 4.2（边的激活条件）** 给定当前用户权限与时序凭证 $\lambda$，一条处于演变路径中的关系边 $e$ 在数学上被激活（即被系统视为当前有效的合法知识）当且仅当：

$$\text{Active}(e, \lambda) \iff t_{\text{start}} \le \lambda \le t_{\text{end}}$$

其中 $\lambda$ 同时承担用户权限等级与时序坐标的双重角色——在本系统的范式设计中，用户的阅读进度（章节序号）即为其时序凭证。

**定理 4.1（Append-Only 的动态覆盖完备性）** 在 Append-Only 存储策略下，对于同一对实体 $(u, v)$ 上的多条演变边 $\{e_1, e_2, \dots, e_k\}$（按 $t_{\text{start}}$ 升序排列），滑动窗口时序校验能够无损地实现状态的动态覆盖，即：

$$\forall \lambda \in \mathbb{N}^+, \quad \left|\left\{ e_j \;\middle|\; \text{Active}(e_j, \lambda) \right\}\right| \ge 1 \implies \text{系统可获取该实体对在时刻 } \lambda \text{ 的唯一有效状态}$$

*证明*：考虑 $e_j$ 与 $e_{j+1}$ 为同一实体对的相邻演变边。若 $e_{j+1}$ 的 $t_{\text{start}}^{(j+1)} \le \lambda$，则 $e_j$ 的 $t_{\text{end}}^{(j)}$ 必然 $< \lambda$（由关系演变的因果单调性保证），故 $e_j$ 不满足激活条件。系统通过时间窗交集的自然排斥，在无物理更新的情况下实现了状态的动态覆盖与时空隔离。$\square$

### 4.3 工程实现的 Cypher 查询映射

上述滑动窗口时序校验在工程实现中映射为如下 Cypher 查询模式：

```cypher
MATCH (p:Person {name: $n})-[r]->(t)
WHERE r.start_chapter <= $lvl
RETURN t.name, type(r), r.description, r.start_chapter, r.end_chapter
ORDER BY r.start_chapter DESC
```

其中 `$lvl` 即为用户时序凭证 $\lambda$。查询后还需经过冲突消解阶段（`_resolve_conflicts`），其数学本质为：在满足 $t_{\text{start}} \le \lambda$ 的候选边集合中，进一步筛选满足 $t_{\text{start}} \le \lambda \le t_{\text{end}}$ 的活跃边；若无活跃边存在，则退化为选取历史边中 $t_{\text{start}}$ 最大者（即最近已过期但仍最接近当前状态的边）。同时，系统对每种关系类型 $(r, v)$ 执行去重操作，保留 $t_{\text{start}}$ 最大的边，形式化为：

$$\text{Dedup}(E', r, v) = \arg\max_{e \in E'_{(r,v)}} t_{\text{start}}(e)$$

---


### 5.1 实体泄露检测的集合论描述

**定义 5.1（实体泄露条件）** 令 $A_{\text{draft}}$ 为大语言模型生成的初版草稿响应，$E_{\text{draft}} = \text{NER}(A_{\text{draft}})$ 为从中抽取的实体集合。令 $E_{\text{allow}}(\lambda)$ 为基于当前受限上下文（经双轴过滤后的语义子集 $C^*$ 与激活图谱边集）解出的合法实体白名单集合。实体泄露发生的数学条件定义为：

$$E_{\text{leak}} = E_{\text{draft}} \setminus E_{\text{allow}}(\lambda) \neq \emptyset$$

其中 $E_{\text{allow}}(\lambda)$ 的构建规则为：

$$E_{\text{allow}}(\lambda) = \mathcal{E}(Q) \;\cup\; \bigcup_{c_i \in C^*} \mathcal{E}(c_i) \;\cup\; \bigcup_{e \in E_{\text{active}}(\lambda)} \left(\mathcal{E}(u_e) \cup \mathcal{E}(v_e) \cup \mathcal{E}(d_e)\right)$$

即合法实体集为查询实体、上下文实体与图谱激活边关联实体的并集。此外，系统还维护一个**动态禁止实体集** $F(\lambda)$，其定义为：

$$F(\lambda) = \left\{ v \in V \;\middle|\; \forall e \in E_v: \; t_{\text{start}}(e) > \lambda \right\}$$

即所有关联关系边的起始时序坐标均严格大于当前用户凭证的实体。最终泄露检测的完整条件为：

$$E_{\text{leak}}^* = \left(E_{\text{draft}} \cap F(\lambda)\right) \cup E_{\text{leak}} \neq \emptyset$$

### 5.2 自愈迭代状态机

**定义 5.2（自愈重写状态转移函数）** 系统的纠错重写机制建模为如下迭代状态转移过程：

$$A^{(k+1)} = \Psi\!\left(A^{(k)},\; E_{\text{leak}}^{*(k)},\; Q\right)$$

其中 $\Psi$ 为自愈重写算子，其输入为当前迭代的响应 $A^{(k)}$、当前检测到的泄露实体集 $E_{\text{leak}}^{*(k)}$ 以及原始查询 $Q$，输出为重写后的响应 $A^{(k+1)}$。

**定义 5.3（收敛目标与终止条件）** 自愈循环的收敛目标为在满足迭代预算约束 $k \le K_{\text{max}}$ 的条件下，最小化泄露实体集的基数：

$$\min_{k \le K_{\text{max}}} \left| E_{\text{leak}}^{*(k)} \right| \to 0$$

终止条件定义为如下三路分支：

$$\text{Terminate}(k) = \begin{cases} \textbf{Success}, & \text{if } E_{\text{leak}}^{*(k)} = \emptyset \\ \textbf{Fallback}, & \text{if } k \ge K_{\text{max}} \wedge E_{\text{leak}}^{*(k)} \neq \emptyset \\ \textbf{Iterate}, & \text{otherwise} \end{cases}$$

其中：
- **Success**：自愈成功，输出 $A^{(k)}$；
- **Fallback**：迭代耗尽仍不安全，输出标准兜底响应 $A_{\text{fallback}}$（一个预定义的无信息量安全文案）；
- **Iterate**：继续执行下一轮自愈重写。

**定理 5.1（自愈循环的有界性）** 自愈迭代状态机在有限步内必然终止，即：

$$\exists k^* \le K_{\text{max}} + 1, \quad \text{Terminate}(k^*) \in \{\textbf{Success}, \textbf{Fallback}\}$$

*证明*：由 $K_{\text{max}}$ 的有限性（工程实现中取 $K_{\text{max}} = 2$），迭代步数 $k$ 单调递增且上界为 $K_{\text{max}}$，故状态机在有限步内必然进入 Success 或 Fallback 终态。$\square$

---

## 6. 代码架构理论映射矩阵 (Implementation-to-Theory Mapping Matrix)

下表将上述所有抽象的数学公式、约束条件、状态机函数，精确映射到工程实现中的具体 Python 类与方法：

| 理论组件 | 数学表达式 | 实现类 / 方法 | 源文件路径 |
|:---|:---|:---|:---|
| **时序线索消解函数** | $\Gamma(Q) \to \mathbb{N}$ | `HybridRetriever._user_timeline(user_level)` | `core/retriever.py:73-79` |
| **双轴硬过滤约束** | $P_i \le \lambda \wedge T_i \le \Gamma(Q)$ | `ChromaClient.query(where={$and: [{permission_level: {$lte}}, {timeline: {$lte}}]})` | `core/retriever.py:87-93` |
| **Sigmoid 归一化** | $\sigma(x) = \frac{1}{1+e^{-x}}$ | `_sigmoid_normalize(values)` | `agents/rag_agent.py:24-32` |
| **实体召回率** | $\text{EntityRecall}(Q, c_i)$ | `HybridRetriever.retrieve()` 中的 `entity_score = hits / len(query_entity_set)` | `core/retriever.py:106-108` |
| **多信号融合得分** | $S(c_i) = \alpha\sigma(\cdot) + \beta\cdot\text{EntityRecall}$ | `RAGAgent._blend_final_score(chunk, normalized_cross)` | `agents/rag_agent.py:116-121` |
| **融合权重参数** | $\alpha = 0.7,\; \beta = 0.3$ | 硬编码于 `_blend_final_score` 方法体 | `agents/rag_agent.py:121` |
| **相关性截断** | $C^* = \{c_i \mid S(c_i) > \theta_{\text{rel}}\} \cap \text{Top-}B$ | `reranked[:query_plan.context_budget]` + `chunk.final_score > query_plan.relevance_keep_threshold` | `agents/rag_agent.py:79-83` |
| **交叉编码器重排** | $\text{CrossEncoder}(Q, c_i)$ | `SemanticReranker.rerank(query, chunks)` | `core/reranker.py:19-30` |
| **时序属性边五元组** | $e = (u, v, r, t_{\text{start}}, t_{\text{end}})$ | Neo4j 图数据库中的关系记录：`source, target, relation, start_chapter, end_chapter` | `infrastructure/neo4j_client.py` + `data/graph_records.json` |
| **滑动窗口时序校验** | $t_{\text{start}} \le \lambda \le t_{\text{end}}$ | `GraphVerifier._is_active_at_level(relation, user_level)` | `core/verifier.py:82-86` |
| **Append-Only 冲突消解** | $\text{Dedup}(E', r, v) = \arg\max t_{\text{start}}$ | `GraphVerifier._dedupe_latest_relations(relations)` | `core/verifier.py:62-80` |
| **图谱查询与验证** | Cypher: `WHERE r.start_chapter <= $lvl` | `GraphVerifier.verify(entities, user_level)` | `core/verifier.py:23-38` |
| **兜底响应** | $A_{\text{fallback}}$ | `STANDARD_FALLBACK_ANSWER = "当前资料库中暂无相关记录。"` | `core/generator.py:22` |
| **意图路由与 HyDE** | $Q \to (\text{intent}, \mathcal{E}(Q), Q_{\text{kw}}, Q_{\text{HyDE}})$ | `LLMRouter.route(query)` + `LLMRouter.plan_query(query, routed)` | `core/router.py:109-231` |
| **查询计划参数化** | $B, \theta_{\text{rel}}, \theta_{\text{sc}}$ 的自适应调节 | `QueryPlan` 数据类及其在 `plan_query` 中的动态计算 | `core/router.py:26-35, 169-231` |


| 防护层 | 理论组件 | 实现入口 | 阻断语义 |
|:---|:---|:---|:---|

---

## 附录 A：系统优化目标的统一形式化

综合上述各节，TA-RAG 系统的端到端优化目标可统一表述为如下约束优化问题：

$$\max_{C^* \subseteq D} \;\; \mathbb{E}_{Q \sim \mathcal{Q}} \left[ \text{Relevance}(A^*, Q) \right]$$

$$\text{s.t.} \begin{cases} \forall c_i \in C^*: P_i \le \lambda \wedge T_i \le \Gamma(Q) & \text{(双轴硬约束)} \\ \forall e \in E_{\text{active}}: t_{\text{start}} \le \lambda \le t_{\text{end}} & \text{(时序激活约束)} \\ E_{\text{draft}} \cap F(\lambda) = \emptyset & \text{(零泄露约束)} \\ k \le K_{\text{max}} & \text{(自愈预算约束)} \end{cases}$$


---

## 附录 B：关键定理索引

| 编号 | 定理名称 | 所在章节 |
|:---|:---|:---|
| 定理 3.1 | 硬过滤的安全单调性 | §3.1 |
| 定理 4.1 | Append-Only 的动态覆盖完备性 | §4.2 |
| 定理 5.1 | 自愈循环的有界性 | §5.2 |
