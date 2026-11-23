# nayeli-pipeline

Nayeli 陪伴模型的「数据 → 清洗 → 训练 → 评测 → 端侧」流水线脚本。

## 流程

```
生成(Grok / 7B) → 四层清洗 → LoRA 训练 → 合并 → 评测 → rkllm 转换
```

## 主要脚本

| 文件 | 作用 |
|---|---|
| `gen_intimate.py` | 床上/过渡语料生成（支持 Grok、本地 vLLM、Azure Responses） |
| `curate_v2.py` | 六层清洗：规则 → 判官 → 多样性 → 去污染 → 配额 → 切分 |
| `curate.py` | 早期四层清洗（保留用于对比） |
| `gen_px.py` | PX 安全场景模板生成（无需大模型） |
| `eval_model.sh` | 一键评测：合并 adapter → 注册三套基准 → 跑分 |
| `models_report.py` | 列出所有训练产物（步数/loss/耗时）与评测记录 |
| `select_data.py` / `score_data.py` | 日常数据打分与精选（v1d 用） |
| `cluster_24k.py` | 语料主题聚类 |
| `docs/rsi_roadmap.md` | RSI 六阶段落地方案 |

## 清洗标准（curate_v2）

1. **规则**：格式/污染词/AI腔/长度/重复/问句率/phase 泄漏
2. **判官**：phase 符合、自然、具体、热度、长度（1–10）
3. **多样性**：bge 嵌入最近邻 >0.97 去重
4. **去污染**：与评测集余弦 >0.90 剔除
5. **配额**：按 phase 配平
6. **切分**：train / dev / manual

## 注意

语料、模型权重、API key 均不在仓库内（见 `.gitignore`）。
