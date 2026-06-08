# Section 4: 基于执行者-评论家博弈反馈的自适应状态自愈决策机制

**Adaptive State Self-Healing Mechanism via Actor-Critic Feedback Game**

> 本文件作为论文 *Section 4: Algorithm & Mechanism Design* 的直接素材，采用严谨的学术中文与 LaTeX 数学公式撰写。

---

## 4.1 执行者-评论家博弈形式化 (Actor-Critic Game Formulation)

### 4.1.1 角色定义

在 TA-RAG 系统的后置安全防护阶段，我们将生成与自愈过程建模为一个**约束马尔可夫决策过程 (Constrained Markov Decision Process, CMDP)** 的变体，其中两个角色进行零和博弈：

- **执行者 (Policy Actor)** $\pi_\theta$：由 `SpoilerFreeGenerator` 及 `self_heal` 调用的大语言模型担当。其策略空间为对当前草稿文本 $s^{(k)}$ 的词元级重写操作，目标是在满足约束的前提下最大化响应的信息量与相关性。


### 4.1.2 MDP 五元组定义

定义约束 MDP 为五元组 $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \mathcal{C})$：

**状态空间 $\mathcal{S}$**：当前迭代步的文本草稿及其关联元数据
$$s^{(k)} = \left( A^{(k)},\; E_{\text{leak}}^{(k)},\; H(A^{(k)}),\; \text{critic\_score}^{(k)} \right)$$

其中 $A^{(k)}$ 为第 $k$ 轮迭代的响应文本，$E_{\text{leak}}^{(k)}$ 为 Critic 检测到的泄露实体集，$H(A^{(k)})$ 为文本的 Shannon 信息熵，$\text{critic\_score}^{(k)}$ 为 Critic 约束评分。

**动作空间 $\mathcal{A}$**：Actor 的重写策略
$$a^{(k)} = \pi_\theta\!\left(s^{(k)},\; \mathcal{H}_{\text{prompt}}^{(k)}\right) \in \mathcal{A}$$

其中 $\mathcal{H}_{\text{prompt}}^{(k)}$ 为 Critic 生成的自愈提示词（healing prompt），包含泄露实体清单与重写指令。在工程实现中，$\pi_\theta$ 由 LLM 的条件文本生成过程隐式实现。

**状态转移概率 $\mathcal{P}$**：确定性转移（由 LLM 生成过程决定）
$$\mathcal{P}(s^{(k+1)} \mid s^{(k)}, a^{(k)}) = \delta\!\left(s^{(k+1)} - \Psi(s^{(k)}, a^{(k)})\right)$$

**奖励函数 $\mathcal{R}$**：来自 Critic 的惩罚信号
$$\mathcal{R}_{\text{critic}}(s^{(k)}, a^{(k)}) = -\mathcal{L}_{\text{critic}}(s^{(k+1)})$$

**约束集 $\mathcal{C}$**：安全合规的硬约束
$$\mathcal{C} = \left\{ s \in \mathcal{S} \;\middle|\; E_{\text{leak}}(s) = \emptyset \right\}$$

---

## 4.2 状态转移方程与博弈收益 (State Transition & Utility Function)

### 4.2.1 状态转移方程

系统的状态转移由 Actor 的重写操作与 Critic 的重新评估共同驱动：

$$s^{(k+1)} = \Psi\!\left(s^{(k)},\; a^{(k)}\right) = \left( \text{LLM}(A^{(k)}, \mathcal{H}_{\text{prompt}}^{(k)}),\; \mathcal{C}_\phi(\cdot),\; H(\cdot),\; \text{Score}(\cdot) \right)$$

具体展开为四个分量：

$$\begin{cases}
A^{(k+1)} = \text{LLM}\!\left(A^{(k)} \oplus \mathcal{H}_{\text{prompt}}^{(k)}\right) \\
E_{\text{leak}}^{(k+1)} = \left(\text{NER}(A^{(k+1)}) \cap F(\lambda)\right) \cup \left(\text{NER}(A^{(k+1)}) \setminus E_{\text{allow}}(\lambda)\right) \\
H(A^{(k+1)}) = -\sum_{x \in \text{Chars}(A^{(k+1)})} p(x) \log_2 p(x) \\
\text{critic\_score}^{(k+1)} = \gamma \cdot \frac{|E_{\text{leak}}^{(k+1)}|}{\max(|\text{NER}(A^{(k+1)})|, 1)} + (1-\gamma) \cdot \mathbb{1}[|E_{\text{leak}}^{(k+1)}| > 0]
\end{cases}$$

其中 $\oplus$ 表示字符串拼接，$F(\lambda)$ 为动态禁止实体集，$E_{\text{allow}}(\lambda)$ 为合法实体白名单，$\gamma \in [0, 1]$ 为平衡超参数（工程实现取 $\gamma = 0.7$）。

### 4.2.2 Critic 损失函数

Critic 的损失函数在"消除泄露实体"与"保持语义通顺（低距离失真）"之间取得 Pareto 最优平衡：

$$\mathcal{L}_{\text{critic}}(s^{(k+1)}) = \gamma \cdot \frac{|E_{\text{leak}}^{(k+1)}|}{|E_{\text{max}}|} + (1 - \gamma) \cdot \text{Dist}(s^{(k)}, s^{(k+1)})$$

其中：
- **第一项** $\gamma \cdot |E_{\text{leak}}| / |E_{\text{max}}|$：泄露实体基数的归一化惩罚。$|E_{\text{max}}|$ 为理论最大泄露实体数（即禁止实体集的基数 $|F(\lambda)|$）。该项驱使 Actor 消除所有越权实体。
- **第二项** $(1-\gamma) \cdot \text{Dist}(s^{(k)}, s^{(k+1)})$：语义距离失真度量。定义为两次迭代文本之间的归一化 Shannon 信息熵差：

$$\text{Dist}(s^{(k)}, s^{(k+1)}) = \frac{|H(A^{(k+1)}) - H(A^{(k)})|}{\max(H(A^{(k)}),\; \epsilon)}$$

其中 $\epsilon > 0$ 为数值稳定项。该项约束 Actor 的重写幅度，防止过度删改导致语义崩溃。

**Pareto 最优性分析**：当 $\gamma$ 较大时，系统倾向于激进地消除泄露实体（安全性优先）；当 $\gamma$ 较小时，系统倾向于保持原文语义完整性（信息量优先）。$\gamma = 0.7$ 的工程选择反映了安全约束优先于信息量保真的设计哲学。

### 4.2.3 Actor 的隐式优化目标

Actor 并不直接最小化 $\mathcal{L}_{\text{critic}}$，而是通过 Critic 提供的 $\mathcal{H}_{\text{prompt}}^{(k)}$（泄露实体清单 + 重写指令）隐式地执行约束满足：

$$\pi_\theta^{*} = \arg\min_{\pi_\theta} \; \mathbb{E}_{s \sim \mathcal{S}} \left[ \mathcal{L}_{\text{critic}}(\Psi(s, \pi_\theta(s))) \right] \quad \text{s.t.} \quad E_{\text{leak}}(\Psi(s, \pi_\theta(s))) = \emptyset$$

在工程实现中，这一优化通过 LLM 的条件生成过程（conditioned on healing prompt）隐式完成，而非显式的梯度更新。

---

## 4.3 算法收敛性分析 (Convergence Analysis)

### 4.3.1 Lyapunov 函数构造

**定义 4.1 (Lyapunov 候选函数)** 定义 Lyapunov 函数为泄露实体集的基数：

$$V(s^{(k)}) = |E_{\text{leak}}^{(k)}| \ge 0$$

该函数满足非负性条件 $V(s) \ge 0, \forall s \in \mathcal{S}$，且 $V(s) = 0$ 当且仅当 $s \in \mathcal{C}$（约束满足状态）。

**定理 4.1 (单调递减性)** 在理想条件下（Actor 的重写操作能够精确移除 Critic 指出的泄露实体），Lyapunov 函数单调递减：

$$\mathbb{E}\!\left[V(s^{(k+1)}) \mid s^{(k)}\right] \le V(s^{(k)}) - \delta^{(k)}$$

其中 $\delta^{(k)} \ge 0$ 为第 $k$ 轮迭代消除的泄露实体数。

*证明大纲*：假设 Actor 在第 $k$ 轮收到 Critic 的泄露实体集 $E_{\text{leak}}^{(k)}$ 后，其重写策略 $\pi_\theta$ 至少能够以概率 $p > 0$ 成功移除其中的 $m$ 个实体（$1 \le m \le |E_{\text{leak}}^{(k)}|$），则：

$$\mathbb{E}\!\left[|E_{\text{leak}}^{(k+1)}|\right] \le |E_{\text{leak}}^{(k)}| - p \cdot m \le |E_{\text{leak}}^{(k)}| - p$$

由于 $|E_{\text{leak}}^{(k)}|$ 为非负整数且每轮至少以概率 $p$ 减少 1，故在有限步内必然收敛至 0。$\square$

### 4.3.2 半鞅收敛定理

**定理 4.2 (半鞅收敛)** 在引入发散阻断机制后，系统在 $K_{\text{max}}$ 步内必然终止，且最坏时间复杂度为 $\mathcal{O}(K_{\text{max}} \cdot T_{\text{LLM}})$。

*证明大纲*：

**步骤 1 (Lyapunov 函数的上鞅性质)**：在理想条件下，$\{V(s^{(k)})\}_{k \ge 0}$ 构成一个上鞅（supermartingale），因为：
$$\mathbb{E}[V(s^{(k+1)}) \mid \mathcal{F}_k] \le V(s^{(k)})$$
其中 $\mathcal{F}_k$ 为至第 $k$ 步的自然滤波。

**步骤 2 (有界性)**：$V(s^{(k)}) \in [0, |F(\lambda)|]$，即泄露实体数被禁止实体集的基数上界约束。

**步骤 3 (可选收敛定理应用)**：由 Doob 的可选收敛定理（Optional Stopping Theorem），对于有界上鞅与有限停时 $\tau = \min(k: V(s^{(k)}) = 0)$：
$$\mathbb{E}[V(s^{(\tau)})] \le \mathbb{E}[V(s^{(0)})]$$
且当 $\tau \le K_{\text{max}}$ 时，$V(s^{(\tau)}) = 0$（约束满足）。

**步骤 4 (发散阻断的硬截断)**：在非理想条件下（Actor 的重写操作可能无法消除泄露实体），引入发散阻断机制：
$$\text{Diverge}(k) \iff |E_{\text{leak}}^{(k)}| \ge |E_{\text{leak}}^{(k-1)}| \wedge |E_{\text{leak}}^{(k-1)}| \ge |E_{\text{leak}}^{(k-2)}|$$

当检测到连续两轮 $|E_{\text{leak}}|$ 未下降时，系统强制终止循环并回退至兜底答案。此机制确保：
- **最好情况**：$V(s^{(k^*)}) = 0$，在 $k^* \le K_{\text{max}}$ 步内收敛，总代价为 $k^* \cdot T_{\text{LLM}}$
- **最坏情况**：发散阻断在 $k = K_{\text{max}}$ 步触发，总代价严格截断为 $K_{\text{max}} \cdot T_{\text{LLM}}$

**结论**：系统的最坏时间复杂度为 $\mathcal{O}(K_{\text{max}} \cdot T_{\text{LLM}})$，其中 $T_{\text{LLM}}$ 为单次 LLM 调用的延迟。在工程实现中 $K_{\text{max}} = 2$，故最坏情况下仅需 2 次 LLM 调用即可终止。$\square$

### 4.3.3 收敛速率分析

**命题 4.3 (线性收敛速率)** 在理想条件下，泄露实体集的基数以线性速率收敛：

$$|E_{\text{leak}}^{(k)}| \le |E_{\text{leak}}^{(0)}| \cdot (1 - p)^k$$

其中 $p \in (0, 1]$ 为 Actor 单轮成功移除至少一个泄露实体的概率。

*证明*：由递推关系 $|E_{\text{leak}}^{(k+1)}| \le |E_{\text{leak}}^{(k)}| - p$（至少消除一个实体），通过归纳法可得 $|E_{\text{leak}}^{(k)}| \le |E_{\text{leak}}^{(0)}| - kp$。当 $|E_{\text{leak}}^{(0)}| = n$ 时，至多需要 $\lceil n/p \rceil$ 步收敛。$\square$

---

## 4.4 发散阻断机制的形式化 (Formalization of Divergence Bounding)

### 4.4.1 定义

**定义 4.2 (发散检测函数)** 定义发散检测函数 $\Phi: \mathbb{N}^2 \to \{0, 1\}$：

$$\Phi\!\left(|E_{\text{leak}}^{(k)}|,\; |E_{\text{leak}}^{(k-1)}|\right) = \mathbb{1}\!\left[|E_{\text{leak}}^{(k)}| \ge |E_{\text{leak}}^{(k-1)}|\right]$$

当 $\Phi = 1$ 时，表明本轮迭代未产生任何泄露实体的消除，Actor-Critic 博弈陷入僵局。

### 4.4.2 强制熔断条件

**定义 4.3 (熔断触发条件)** 系统在以下任一条件满足时触发强制熔断：

$$\text{CircuitBreak} \iff \underbrace{\Phi\!\left(|E_{\text{leak}}^{(k)}|, |E_{\text{leak}}^{(k-1)}|\right) = 1}_{\text{发散检测}} \;\;\vee\;\; \underbrace{k \ge K_{\text{max}}}_{\text{预算耗尽}} \;\;\vee\;\; \underbrace{a^{(k)} = \emptyset}_{\text{Actor 失败}}$$

其中 $a^{(k)} = \emptyset$ 表示 Actor 的 LLM 调用返回空结果（生成失败）。

### 4.4.3 安全性保证

**定理 4.4 (安全性不变式)** 在引入发散阻断机制后，系统的输出始终满足安全性不变式：

$$\forall k \in [0, K_{\text{max}}], \quad A_{\text{final}} \in \begin{cases} \{A^{(k^*)}\} & \text{if } E_{\text{leak}}^{(k^*)} = \emptyset \text{ (收敛)} \\ \{A_{\text{fallback}}\} & \text{if } \text{CircuitBreak} \text{ (发散/耗尽)} \end{cases}$$

即系统输出要么是通过全部约束检查的安全响应，要么是预定义的无信息量兜底文案。不存在输出包含泄露实体的中间状态。$\square$

---

## 4.5 算法伪代码 (Algorithm Pseudocode)

```
Algorithm 1: Actor-Critic Self-Healing Loop
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Input:  query Q, draft answer A^(0), context C, graph_info G,
        user_level λ, max iterations K_max
Output: safe answer A* or fallback A_fallback

3
4  // Initial Critic evaluation
5  E_leak^(0), score^(0) ← Critic.evaluate(A^(0), λ)
6  if E_leak^(0) = ∅ then return A^(0)           // Already safe
7
8  // Initialize state tracking
9  state_history ← [(0, |E_leak^(0)|, H(A^(0)), score^(0))]
10 prev_leakage ← |E_leak^(0)|
11 no_improvement ← 0
12
13 for k = 1 to K_max do
14     // Actor: policy refinement via LLM rewrite
15     H_prompt^(k) ← Critic.build_healing_prompt(E_leak^(k-1))
16     A^(k) ← LLM(A^(k-1) ⊕ H_prompt^(k))
17     if A^(k) = null then return A_fallback
18
19     // Critic: re-evaluation
20     E_leak^(k), score^(k) ← Critic.evaluate(A^(k), λ)
21     ΔH ← H(A^(k)) - H(A^(0))
22     state_history.append(k, |E_leak^(k)|, H(A^(k)), ΔH, score^(k))
23
24     // Convergence check
25     if E_leak^(k) = ∅ then return A^(k)
26
27     // Divergence detection
28     if |E_leak^(k)| ≥ prev_leakage then
29         no_improvement ← no_improvement + 1
30     else
31         no_improvement ← 0
32     end
33
34     if no_improvement ≥ 1 then
35         // DIVERGENCE DETECTED — force circuit break
36         return A_fallback
37     end
38
39     // State transition
40     prev_leakage ← |E_leak^(k)|
41 end
42
43 // Budget exhausted
44 return A_fallback
```

---

## 4.6 代码级实现映射表 (Implementation Mapping)

下表将上述数学公式与算法步骤精确映射到重构后的 Python 代码：

| 理论组件 | 数学表达式 | 代码实现 | 文件位置 |
|:---|:---|:---|:---|
| **兜底响应** | $A_{\text{fallback}}$ | `STANDARD_FALLBACK_ANSWER` | `core/generator.py:22` |

---

## 4.7 复杂度分析 (Complexity Analysis)

| 维度 | 最好情况 | 最坏情况 | 平均情况 |
|:---|:---|:---|:---|
| **迭代次数 $k$** | 1（首轮即消除全部泄露） | $K_{\text{max}}$（发散阻断触发） | $\lceil |E_{\text{leak}}^{(0)}| / p \rceil$ |
| **LLM 调用次数** | 0（初始 Critic 评估即通过） | $K_{\text{max}}$ | $k + 1$ |
| **时间复杂度** | $\mathcal{O}(1)$（无泄露） | $\mathcal{O}(K_{\text{max}} \cdot T_{\text{LLM}})$ | $\mathcal{O}(k \cdot T_{\text{LLM}})$ |
| **空间复杂度** | $\mathcal{O}(1)$ | $\mathcal{O}(K_{\text{max}} \cdot |E_{\text{max}}|)$（state_history） | $\mathcal{O}(k \cdot |E_{\text{max}}|)$ |

其中 $T_{\text{LLM}}$ 为单次 LLM 推理延迟，$p$ 为 Actor 单轮成功移除至少一个泄露实体的概率，$|E_{\text{max}}|$ 为禁止实体集的基数。
