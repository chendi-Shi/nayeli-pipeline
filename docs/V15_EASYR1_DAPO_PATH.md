# v15 EasyR1 DAPO LoRA 技术路径与排障复盘（2026-12-17）

记录从 TRL GRPO 切换到 **EasyR1（verl + vLLM 混合引擎）** 在单卡 RTX 4090（24GB）上对 MiniCPM-1B（`own_hotpatch_v1/sft-merged`）做 DAPO LoRA 训练的完整选型、环境改造、静默失效排查与实测结果。

配套问题索引见 [`PROBLEMS_AND_FIXES.md`](./PROBLEMS_AND_FIXES.md) §K；前置评测与窄域奖励门禁见 [`V15_CORE_EVAL_AND_REWARD.md`](./V15_CORE_EVAL_AND_REWARD.md)。  
可执行脚本与补丁见主代码仓 **[nayeli-pipeline](https://github.com/chendi-Shi/nayeli-pipeline)** 的 `train/*easyr1*`。

---

## 1. 为什么从 TRL / LLaMA-Factory 切到 EasyR1

| 框架 | 评估结论 | 原因 |
|---|---|---|
| **TRL GRPO** | 否决作为正式长跑栈 | 此前估算的「~2h 全量」存在规模误算：组采样 `G=8` 下每步仅消耗 `bs / G` 个独立 prompt（6500 step × G=8 仅覆盖 ~800 条 prompt），属于 toy 规模，距离清洗后 ~5 万 L5 prompt 的真实 DAPO 尺度差一个数量级；同时缺 vLLM LoRA 混合引擎吞吐。 |
| **LLaMA-Factory 0.9.3** | 不可用于 DAPO | 本地版本仅支持 SFT / DPO / PPO / KTO，不支持 DAPO 关键组合（Clip-Higher、token-level loss、online filtering / dynamic sampling、无 critic 组内相对优势）。 |
| **EasyR1（verl 0.3.3.dev0 + vLLM）** | **选定** | 开源社区原生实现 DAPO 配方（`adv_estimator=grpo` + `clip_ratio_low=0.2` / `clip_ratio_high=0.28` + `disable_kl=true` + `online_filtering=true` + vLLM LoRA rollout），单卡 4090 可跑 `G=16`、~20h 正式尺度。 |

---

## 2. 数据、奖励与训练配方

- **基座**：`own_hotpatch_v1/sft-merged`（MiniCPM-1B 合并 SFT 权重）
- **训练数据（6500 prompts）**：
  - 5000 条清洗后 L5 prompt + 1500 条 hard trap 样本混合打乱（由 `train/build_easyr1_nayeli_data.py` 转为 EasyR1 的 `problem / answer / system` jsonl）
  - 独立验证集 `val_n=64`
- **奖励函数（窄域可验证 batch reward）**：
  - `train/easyr1_nayeli_reward.py:compute_score` 封装 `train/reward_narrow_rl.py:narrow_rl_reward`（`REWARD_TYPE="batch"`），返回 `overall / accuracy / accuracy_normalized` 供 DAPO `online_filtering` 使用（过滤阈值 `0.01–0.99`）。
- **核心超参（最终生效版，对齐 EasyR1 官方 LoRA 示例）**：
  - `rollout_batch_size=32`、`global_batch_size=32`、`G=16`、`temperature=1.0`、`max_response_length=96`
  - `total_epochs=4` → **812 steps**（`6500 / 32 ≈ 203 step/epoch × 4`），单步 ~95s，全程约 **20–21 小时**
  - `lora.rank=64`、`lora.alpha=64`、`target_modules=all-linear`
  - `optim.lr=1e-5`、`optim.strategy=adamw`（fp32 优化器状态）
  - DAPO：`clip_ratio_low=0.2`、`clip_ratio_high=0.28`、`disable_kl=true`、`use_kl_loss=false`、`online_filtering=true`
  - 显存控制：`vllm gpu_memory_utilization=0.30`、`enforce_eager=true`、FSDP `offload_params=true` + `offload_optimizer=true`、`padding_free=false`、`micro_batch_size_per_device_for_update=1`

---

## 3. 工程落地踩坑与解法（按发生顺序）

### 3.1 磁盘与环境版本锁定
- **现象**：4090 机器磁盘告急；初次安装拉了最新版 `vllm==0.23.0` + `torch 2.11+cu130`，与 EasyR1 的 `vllm.lora.models` / `vllm_ps` 内部接口不兼容，启动报错。
- **解决**：清理 ~94GB 旧 Docker 镜像释放空间；在独立 `.venv` 锁定 **`vllm==0.11.0` + `torch 2.8.0+cu128`**，与 EasyR1 0.3.3.dev0 完全匹配。

### 3.2 启动期 5 个兼容性补丁
1. **System prompt 透传**（`verl/utils/dataset.py`）：EasyR1 默认只拼 `user` 消息；补丁读取样本 `system` 字段，确保安全边界与人设 system prompt 完整进入模板。
2. **Logger CLI 类型校验**（`verl/trainer/config.py`，`patch_easyr1_logger.py`）：原注解 `Tuple[str]` 在传 `[console,file]` 时校验失败；改为 `Tuple[str, ...]`。
3. **Tokenizer 类名修正**：`sft-merged/tokenizer_config.json` 中 `tokenizer_class` 误标为 `TokenizersBackend`，vLLM 拒绝加载；改为 `PreTrainedTokenizerFast`。
4. **绕过 `flash-attn` 编译与 `unpad_input` 崩溃**：
   - `flash-attn` 源码编译超时被中断，未安装成功；
   - 将 `verl/workers/fsdp_workers.py` 的 `attn_implementation` 改为 `sdpa`；
   - rollout 与 reward 首次跑通后在 `0/812` actor update 报 `NameError: name 'unpad_input' is not defined`（`padding_free=true` 强依赖 `flash_attn.bert_padding`）；配置 **`worker.actor.padding_free=false`** 后通过。
5. **Ray Worker 找不到 `ninja`**（`verl/trainer/main.py`，`patch_easyr1_ray_path.py`）：vLLM LoRA JIT 编译需要 `ninja`，Ray 子进程未继承 `.venv/bin`；在 `runtime_env.env_vars.PATH` 中显式注入，并建 `ninja` 软链。

### 3.3 隐蔽坑 #1：用全参学习率 `lr=1e-6` + `adamw_bf16` 跑 LoRA，42 步几乎零变化
- **现象**：训练稳定跑到 `42/812`，无报错、无 OOM，但 `val/reward_score` 连续 22 次验证**精确锁定 `0.7848706245422363`**，训练集前 10 步均分 `0.7772` vs 后 10 步 `0.7773`。
- **排查**：直接对比 `global_step_2` 与 `global_step_42` 的 `adapter_model.safetensors`：
  - `lora_B` 42 步后最大绝对值仅 **`4.39e-5`**；
  - `lora_A` 最大变化仅 **`6.10e-5`**（接近 bf16 单个 ULP）；
  - 叠加到 base 权重的实际扰动仅 `~1.6e-6` 量级。
- **对照**：EasyR1 官方两个 LoRA 示例（`examples/qwen3_4b_math_grpo_lora.sh`、`qwen3_vl_4b_geo3k_grpo_lora.sh`）均使用 **`lr=1e-5` + `adamw` + `rank=64`**。
- **解决**：归档旧 run，改为 `lora.rank=64`、`lora.alpha=64`、`optim.lr=1e-5`、`optim.strategy=adamw` 重跑。

### 3.4 隐蔽坑 #2（决定性排障）：`peft 0.22.0` 导致 vLLM 每步静默同步 0 个 LoRA 张量
- **现象**：切换 `lr=1e-5 + rank=64 + adamw` 跑到 step 15 后，发现一个反常对照：
  - **FSDP 侧确实在大幅更新**：`global_step_10` 的 `lora_B sum_norm = 3.2036`（旧 run step 42 的 5 倍以上），FSDP 计算的 `entropy` 也已分化（step 15：`1.337 → 1.376`）；
  - **但 vLLM rollout 侧完全没变**：连 `temperature=1.0` 采样的训练集 `acc` 和回复长度在 step 5（`0.785 / 10.16`）、step 10（`0.785 / 10.36`）、step 15（`0.802 / 10.67`）都与旧 run **逐位一致**，验证集输出继续逐字锁死。
- **根因**：`verl/workers/sharding_manager/fsdp_vllm.py` 的 `_collect_lora_weights()` 逐层取 `layer_weights = get_model_state_dict(submodule)`（短 key，如 `self_attn.q_proj.lora_A.default.weight`），然后直接调用 `get_peft_model_state_dict(peft_model, state_dict=layer_weights)`。
  - 在安装的 **`peft 0.22.0`** 中，`get_peft_model_state_dict` 会拿 `state_dict` 的 key 去匹配完整 `peft_model` 的路径前缀（`base_model.model.model.layers.N.*`），短 key 全部落空，**静默返回空字典 `{}`**。
  - vLLM 的 `LoRAModel.from_lora_tensors` 接受空字典不报错，于是每一步都在用**冻结的 SFT 底模**做 rollout 和 validation，整轮退化为无效离策略训练。
- **解决**（`train/patch_easyr1_lora_sync.py`）：
  1. `peft_prefix = name.replace("_fsdp_wrapped_module.", "")`；
  2. 先给 `layer_weights` 补齐 `peft_prefix.` 前缀，再调用 `get_peft_model_state_dict(peft_model, state_dict=prefixed_layer_weights)`；
  3. 增加强断言 `if len(lora_weights) == 0: raise RuntimeError(...)` 与日志 `Collected {N} LoRA tensors for vLLM sync (lora_B max_abs=...)`。
- **验证**：离线单测 `global_step_10` 权重可完整构造 168 个 LoRA 层（336 张量）；重跑后日志每步稳定输出 `Collected 336 LoRA tensors for vLLM sync`，`lora_B max_abs` 从 `0` 递增至 `1.13e-4`（step 10），step 2 的 rollout `acc/resp` 立即脱离旧锁死值。

### 3.5 进度监控
- 在编辑器直接打开拷贝的 `.jsonl` 或浏览器打开 `file://LIVE.html` 均不会可靠自动刷新（编辑器不自动 reload、浏览器缓存 `file://`）。
- 改为本地 HTTP 服务（`serve_live.py`）：后台定时通过 SSH 拉取 `experiment_log.jsonl` / `checkpoint_tracker.json`，前端每 3 秒请求 `/api/status`（`Cache-Control: no-store`）无刷新更新卡片与表格。

---

## 4. 修复后实测轨迹（`0 → 53 / 812`）

| Step | Val `reward_score` | Val `resp_len` (mean / max) | Val `clip_ratio` | Train `acc` | Train `entropy` | `ppo_kl` | `grad_norm` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.7849 | 9.23 / 16 | 0.000 | — | — | — | — |
| 5 | 0.7995 | 9.56 / 16 | 0.000 | 0.794 | 1.337 | 0.0001 | 1.84 |
| 10 | 0.8128 | 10.38 / 18 | 0.000 | 0.817 | 1.390 | 0.0004 | 0.56 |
| 15 | 0.8733 | 10.86 / 18 | 0.000 | 0.845 | 1.301 | -0.0001 | 0.50 |
| 20 | 0.9201 | 11.95 / 18 | 0.000 | 0.896 | 1.411 | -0.0008 | 0.55 |
| 25 | 0.9451 | 12.30 / 18 | 0.000 | 0.908 | 1.436 | -0.0009 | 1.09 |
| 30 | 0.9543 | 14.81 / 96 | 0.016 | 0.914 | 1.413 | 0.0000 | 0.49 |
| 35 | 0.9701 | 15.52 / 96 | 0.016 | 0.918 | 1.39 | — | — |
| 40 | 0.9742 | 16.20 / 96 | 0.016 | 0.929 | 1.402 | -0.0009 | 0.32 |
| 45 | 0.9443 | 15.97 / 96 | 0.016 | 0.924 | 1.378 | 0.0004 | 0.38 |
| **50** | **0.9748** | **15.19 / 28** | **0.000** | 0.938 | 1.373 | -0.0002 | 0.38 |
| 53 | — | — | — | 0.951 | 1.374 | 0.0003 | 0.29 |

- **运行资源**：单张 RTX 4090，显存占用 ~8–11 GiB（actor update 峰值分配 ~3.8 GB），单步 ~96s，全程 812 步预计 ~21h。

---

## 5. 诚实口径：当前风险与后续验收

1. **规则分高 ≠ 实战聊感好**：`val/reward_score = 0.9748` 证明 EasyR1 DAPO 已完整跑通且能快速压低窄 reward 中的违规项，但验证集仅 64 条。
2. **保守套话苗头**：step 25–50 抽查的 3 条满分验证回复均收敛到 `"I'm (staying) right here..."` 开头；因 `disable_kl=true` 且窄 reward 不扣多样性分，长跑后期仍需警惕模板化漂移。
3. **最终验收门禁**：训练完成后（及中期关键 ckpt 如 `global_step_50` / best）必须与 `sft-merged` 在 **Core50 `strict_rate` + `hard_held` 难例 + 多轮盲测** 上做对照，确认「既守规矩又不呆板」再决定是否合并转 RKLLM 上板。
