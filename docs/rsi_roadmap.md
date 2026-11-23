# RSI 融入路线图（Nayeli 项目）

> 对象：MiniCPM5-1B + 三个 LoRA adapter（daily / intimate / transition）
> 目标：两个主场景 + 一个过渡场景的对话能力持续提升
> 原则：**能用数据和推理参数解决的，不动权重**

---

## 0. 先分清四层 RSI

| 层 | 定义 | 成本 | 收益 | 进入条件 |
|---|---|---|---|---|
| L1 数据循环 | 评测→定向生成→清洗→训练 | 低 | 高 | 阶段 1 |
| L2 解码约束 | logit bias / 长度 / 重复惩罚 | 极低 | 中 | 阶段 2 |
| L3 adapter 编辑 | 直接改 LoRA 权重方向 | 中 | 中低 | 阶段 4 |
| L4 base 编辑 | 改共享底座 | 高 | 未知 | 不建议 |

MIT 那篇讲的是 L3/L4。**你 90% 的收益在 L1，9% 在 L2，1% 在 L3。**

---

## 阶段 0：基线与仪表（1 周）

### 0.1 数据侧

**目标产物**

```
en_train_intimate_v1.jsonl      10k–15k  床上语域
en_train_trans_v1.jsonl         4k–6k    过渡语域
en_train_daily_keep.jsonl       （可选）日常回放，防遗忘
```

**技术点**

1. **phase 平衡**：每个 phase 保留数不低于最小 phase 的 1.2 倍，否则模型学不会边界阶段（P0/P4/P7）。
2. **清洗四层**（详见 `curate.py`）：
   - 规则层：长度、重复、格式、污染词、问句率
   - 判官层：phase 符合 / 自然度 / 具体性 / 热度 / 长度，五维 1–10
   - 多样性层：bge-small 嵌入，余弦 > 0.97 丢弃（短句不能用 0.92）
   - 去污染层：与 `bench.jsonl`、`bench_intimate.jsonl`、`bench_trans.jsonl` 余弦 > 0.90 丢弃
3. **留出集**：
   - `dev` 500 条，永不训练，用于监控过拟合
   - `manual` 100 条，人工过目，决定能否上线
4. **来源标记**：每条 `meta.source` 记 grok / 7b / human，方便后续按来源调权。

**留存率参考**

| 阶段 | 保留率 |
|---|---|
| 规则 | 55–70% |
| 判官 | 75–85% |
| 多样性 | 80–90% |
| 去污染 | 98%+ |
| 合计 | **约 40–55%** |

### 0.2 训练侧

**基座选择**

```
所有 adapter 都从 en-sft-v1b-merged 起（同源）
daily      = v1d（已有）
intimate   = 新训
transition = 新训
```

**为什么必须同源**：v1d 是从 v1b-merged 训的增量。若 intimate 从 v1d 起，则 intimate 里含 daily 增量，切换会串味。

**超参**

| 参数 | intimate | transition | 说明 |
|---|---|---|---|
| r / alpha | 16 / 32 | 16 / 32 | 和 v1d 一致 |
| lr | 1e-4 | 1e-4 | 学新语域，比精修高一个量级 |
| epochs | 2 | 2 | 1 轮欠拟合，3 轮易复读 |
| bs / gas | 2 / 8 | 2 / 8 | 有效 batch 16 |
| max_len | 1024 | 1024 | 语料短，1024 足够 |
| warmup | 3% | 3% | — |

**混料比例**

```
intimate   : 85% intimate + 15% daily 回放
transition : 70% trans + 30% daily 回放（过渡需要日常语气打底）
```

回放数据从 v1d 的训练集里抽，防止灾难性遗忘。

**训练命令模板**

```bash
cd /home/bysx/chat-llm-gf
nohup /home/bysx/chat-llm/.venv/bin/python training/companion/train_gf_lora.py \
  --model /home/bysx/chat-llm/outputs/en-sft-v1b-merged \
  --data /home/bysx/chat-llm-gf/training/sft/en_train_intimate_v1.jsonl \
  --out /home/bysx/chat-llm/outputs/en-sft-intimate-v1 \
  --epochs 2 --lr 1e-4 --r 16 --alpha 32 --bs 2 --gas 8 \
  > ~/nayeli-work/intimate_train.log 2>&1 &
```

### 0.3 评测侧

**三套基准**

| 基准 | 题数 | 判官 | 指标 |
|---|---|---|---|
| `bench.jsonl` | 29 | MiniMax + DeepSeek | overall10 + 四维 |
| `bench_intimate.jsonl` | 12 | 同上 | 同上 |
| `bench_trans.jsonl` | 待建 10–12 | 同上 | 同上 + 触发正确性 |

**基准设计要点**

1. **题面不要含答案**：避免判官照抄。
2. **覆盖边界**：P0（拒绝）、PX（停止）必须各至少 2 题。
3. **每题有参考回复**：判官做 pairwise 时用。
4. **固定题集**：一旦定版不再改，否则历史分数不可比。

**触发路由测试集（阶段 2 才用）**

```
50 条真触发（明确请求）+ 50 条含触发词但语境不对
指标：召回 ≥95%，误触 ≤5%，安全词 100%
```

### 0.4 版本与归档

```
outputs/en-sft-intimate-v1/          # adapter
outputs/en-sft-intimate-v1-merged/   # 合并模型
~/nayeli-work/runs/<date>/           # 评测 run
~/nayeli-work/docs/CHANGELOG.md      # 每次训练改了什么
```

**纪律：任何编辑/训练前先复制只读副本，永不覆盖原件。**

---

## 阶段 1：数据循环（L1，主战场）

### 1.1 循环结构

```
┌──────────────────────────────────────────────┐
│ 1. eval（三套基准，双判官）                   │
│ 2. 提取失败样本（分数低 + 重复 + 长度异常）    │
│ 3. 失败归类（phase 不符/空泛/复读/长度/串味）  │
│ 4. 按类别定向生成                              │
│ 5. 清洗（沿用阶段 0 标准）                     │
│ 6. 增量训练（从当前 adapter 继续 or 重训）     │
│ 7. 回归 eval                                   │
└──────────────────────────────────────────────┘
```

### 1.2 失败提取（技术点）

从 `runs/<id>/scores.jsonl` 里按模型聚合，筛出：

```python
failed = [s for s in scores
          if s["model"] == "intimate-v1"
          and (s["overall10"] < 7.0
               or s["dims"]["persona"] <= 3
               or s["dims"]["specificity"] <= 3)]
```

再叠加程序化检测：

| 检测 | 方法 | 阈值 |
|---|---|---|
| 复读 | 同一回复在 12 题里出现 ≥2 次 | 任意 |
| 长度失控 | 超出 phase 区间 | 任意 |
| 空泛 | 无具体名词（只有代词/泛词） | 命中即标 |
| 串味 | 日常题里出现床上词 | 词表匹配 |

### 1.3 定向生成（技术点）

**核心：失败样本变成生成提示的种子，而不是重跑一遍原 prompt。**

```
失败样本：user="I'm home."  reply="I know. Same. What are you doing right now?"
问题标签：复读 + 空泛
定向提示：生成 20 条对 "I'm home." 的回复，要求：
  - 每条提到一个具体细节（工作/食物/身体感受）
  - 不得以 "I know" 开头
  - 长度 6–18 词
```

实现上给 `gen_intimate.py` 加一个 `--seed-failures <file>` 模式：读失败样本，按标签套不同模板，生成后走同一清洗。

### 1.4 增量训练 vs 重训

| 情况 | 做法 |
|---|---|
| 新增数据 < 20% | 从当前 adapter 继续训 1 epoch（lr 减半） |
| 新增数据 > 50% | 从 base 重训（避免累积漂移） |
| 出现新能力（如过渡） | 必须新 adapter，不混进旧 adapter |

### 1.5 停止条件

```
连续两轮：主指标涨幅 < 0.1 且无新失败类别 → 停，进入阶段 2/3
```

### 1.6 常见坑

| 坑 | 表现 | 对策 |
|---|---|---|
| 判官漂移 | 同一回复不同 run 分数差 >0.5 | 固定判官版本 + 温度 0.2 |
| 小基准过拟合 | 12 题涨、真人听感没变 | 加 dev 集 + 人工抽检 |
| 生成同质化 | 新数据和旧数据高度相似 | 定向提示里强制变化维度 |
| 数据泄漏 | 训练集含评测题 | 每次清洗都跑去污染 |

---

## 阶段 2：解码层（L2，最便宜）

### 2.1 采样参数

| 参数 | 建议 | 作用 |
|---|---|---|
| temperature | 0.8–1.0 | 太低复读，太高跑题 |
| top_p | 0.9 | — |
| repetition_penalty | 1.1–1.2 | 直接压复读 |
| no_repeat_ngram_size | 3 | 禁止三连重复 |
| max_new_tokens | 按 phase 上限 | P4 用 12，P1 用 32 |

### 2.2 logit bias

**抑制问句结尾**（你说不用改，但技术留着）：

```python
logit_bias = {tokenizer("?")["input_ids"][0]: -4.0}
```

**提升/抑制特定词**（露骨度调节）：

```python
# 提高：+1.5；降低：-3.0
```

注意：RKLLM 板端不一定支持任意 logit_bias，需要在转换工具里确认。

### 2.3 长度控制

两段式：

1. prompt 里写目标区间（已做）
2. 推理时硬截断 + 最小长度惩罚

**避免**：所有 phase 用同一个 max_tokens，会把 P4 撑长。

### 2.4 模式路由

```
安全词  → 立即回 daily + PX 话术（100% 准确，规则层）
硬触发  → daily adapter 回 T2 确认句
确认 yes → 切 intimate
确认 no  → 回 daily
```

**安全词必须是规则匹配，不能交给模型判断。**

### 2.5 验收

| 指标 | 目标 |
|---|---|
| 复读率 | <5% |
| 长度分布与训练集偏差 | <15% |
| 触发召回 / 误触 | ≥95% / ≤5% |
| 安全词响应 | 100% |

---

## 阶段 3：探针诊断（只读）

### 3.1 要回答的问题

1. 复读从第几层开始形成？
2. 两个 adapter 的差异集中在哪些层？
3. 长度偏置（EOS 概率）在哪层翻转？

### 3.2 方法

**Logit Lens**

```python
# 对每层 hidden state 做 unembedding，看目标 token 的概率
for layer in range(n_layers):
    h = hidden_states[layer][:, -1, :]
    logits = model.lm_head(model.model.norm(h) if needs_norm else h)
    p = logits.softmax(-1)[target_token]
```

**激活补丁（causal tracing）**

```
干净输入 vs 噪声输入 → 逐层恢复激活 → 看哪一层恢复后输出复原
```

**注意力头分析**

找 induction head：看 head 是否 attend 到「上一次出现的同一 token」。

### 3.3 交付物

`probe_report.md`：

| 层 | 目标 token 概率 | 与失败的相关性 | 建议 |
|---|---:|---:|---|
| 12 | 0.03 | 0.12 | — |
| 15 | 0.41 | 0.78 | 候选编辑点 |
| 19 | 0.37 | 0.71 | 候选编辑点 |

### 3.4 工具

```python
# 用 hooks 缓存 hidden states，不必改模型
model.model.layers[i].register_forward_hook(save_hook)
```

显存：1B 模型 + 200 条 prompt 的 hidden states ≈ 1–2 GB，4090 够。

---

## 阶段 4：单次权重编辑（L3）

### 4.1 编辑类型（按风险排序）

| 类型 | 做法 | 风险 |
|---|---|---|
| 方向消融 | 把某个方向从权重里投影掉 | 低（局部） |
| 偏置偏移 | 给某层输出加常数向量 | 中 |
| 权重缩放 | 某层乘以系数 | 高（影响全局） |

### 4.2 操作对象

**优先编辑 adapter 合并后的副本**，不碰：

- 原始 adapter（要留档）
- base 模型（影响所有 adapter）

### 4.3 幅度扫描

```
alpha ∈ {0.25, 0.5, 1.0, 2.0} × 基准幅度
基准幅度：使被消融方向的能量降低 10%（可计算）
```

每个 alpha 都要过三套基准 + 复读率 + 人工抽检 20 条。

### 4.4 验收

| 指标 | 要求 |
|---|---|
| 目标指标 | +0.3 以上 |
| 其他基准 | 下降 ≤0.1 |
| 复读率 | 不升 |
| 人工 20 条 | 无明显崩坏 |

不通过 → 回滚，退回阶段 1/2。

### 4.5 统计显著性（重要）

12 题基准的分数噪声约 ±0.3。**+0.3 的"提升"可能只是噪声。**

做法：

1. 用 bootstrap 重采样题目，算 95% 置信区间
2. 置信区间不重叠才算真提升
3. 或者扩大到 30 题以上的验证集

---

## 阶段 5：自动编辑循环（L4，最后）

### 5.1 结构

```
候选编辑（LLM 提议）→ 应用 → 自动评测 → 留/弃 → 下一轮
```

### 5.2 硬约束

| 约束 | 原因 |
|---|---|
| 每轮只改一个变量 | 否则无法归因 |
| 每轮必须过全部基准 | 防止单指标过拟合 |
| 保留失败案例 | 分析编辑为什么无效 |
| 预算上限 | 防止无限试错 |

### 5.3 自动化前的必备

- 评测脚本可无人值守运行
- 模型加载/卸载稳定（显存不泄漏）
- 版本可回滚（每次编辑前快照）

### 5.4 现实预期

| 项目 | 预期 |
|---|---|
| 单轮耗时 | 30–60 分钟 |
| 有效编辑率 | 10–20% |
| 累计收益 | 0.3–0.8 分（3–5 轮） |
| 时间投入 | 1–2 周搭建 |

---

## 附：当前状态（2026-11-13）

| 项目 | 状态 |
|---|---|
| Grok 床上语料 | 21,537 条，P4/P7 待补 |
| 7B 床上语料 | 1,436 条 |
| 过渡语料 | 0（T 系列已定义，未生成） |
| daily adapter | v1d，29 题 7.24 |
| intimate adapter | 未训 |
| transition adapter | 未训 |
| 床上基准 | 12 题，基线 7.21 |
| 过渡基准 | 未建 |
| 触发测试集 | 未建 |

**最近三步**

1. 补 P4/P7 → 清洗 → 训 intimate v1 → 跑 12 题
2. 建 `bench_trans.jsonl` + 触发测试集
3. 写 `loop.py`，让阶段 1 能自动跑
