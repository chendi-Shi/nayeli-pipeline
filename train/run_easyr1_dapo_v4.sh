#!/usr/bin/env bash
# EasyR1 DAPO v4 — Focused Safety + Anti-Sofia + Multi-Turn POV/Name (Robot-Ready, NO doll-physics bans).
set -euo pipefail

CHAT="${CHAT:-$HOME/chat-llm}"
WORK="${WORK:-$(cd "$(dirname "$0")/.." && pwd)}"
ER1="${ER1:-$CHAT/EasyR1}"
VENV="$ER1/.venv"
PY="$VENV/bin/python"
V15="$CHAT/outputs/v15-minicpm-dapo"
OUT="$V15/easyr1_dapo_nayeli_v4"
BASE="${BASE:-$V15/own_hotpatch_v1/v4_sft_seed_merged}"
DATA_DIR="$V15/easyr1_data_v4"
TRAIN_JSONL="$DATA_DIR/v4_train.jsonl"
VAL_JSONL="$DATA_DIR/v4_val.jsonl"
LOG="$OUT/easyr1_dapo_v4.log"

EPOCHS="${EPOCHS:-2}"         # 5,000 prompts x 2 epochs (~312 max steps, stops earlier when saturated)
LR="${LR:-6e-6}"              # conservative on top of v3_step200 + v4 SFT seed
KL_COEF="${KL_COEF:-0.02}"    # strong KL anchor preserves v3 Core50/intimate_3k gains
G="${G:-16}"
MAX_RESP="${MAX_RESP:-96}"

export TMPDIR="${TMPDIR:-$CHAT/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TQDM_MININTERVAL=15
export PATH="$HOME/bin:$VENV/bin:$PATH"
unset LD_LIBRARY_PATH || true
mkdir -p "$HOME/bin"
ln -sfn "$VENV/bin/ninja" "$HOME/bin/ninja"
export RAY_DEDUP_LOGS=0
mkdir -p "$TMPDIR" "$OUT" "$DATA_DIR"
cd "$ER1"

exec >>"$LOG" 2>&1
echo "==== EasyR1 DAPO v4 FOCUSED (Robot-Ready) start $(date '+%F %T') ===="
echo "BASE=$BASE EPOCHS=$EPOCHS LR=$LR KL_COEF=$KL_COEF G=$G"

[[ -x "$PY" ]] || { echo "missing EasyR1 venv at $VENV"; exit 1; }
[[ -d "$BASE" ]] || { echo "missing base $BASE"; exit 1; }
[[ -f "$TRAIN_JSONL" ]] || { echo "missing train jsonl $TRAIN_JSONL"; exit 1; }
[[ -f "$VAL_JSONL" ]] || { echo "missing val jsonl $VAL_JSONL"; exit 1; }

# Ensure native multi-turn history patch is applied to EasyR1 dataset.py
"$PY" "$WORK/train/patch_easyr1_multiturn.py" "$ER1/verl/utils/dataset.py"

"$PY" -m verl.trainer.main \
  config=examples/config.yaml \
  data.train_files="$TRAIN_JSONL" \
  data.val_files="$VAL_JSONL" \
  data.prompt_key=problem \
  data.answer_key=answer \
  data.format_prompt='' \
  data.max_prompt_length=1024 \
  data.max_response_length="$MAX_RESP" \
  data.rollout_batch_size=32 \
  data.mini_rollout_batch_size=32 \
  data.val_batch_size=128 \
  data.filter_overlong_prompts=true \
  data.shuffle=true \
  data.seed=44 \
  worker.actor.model.model_path="$BASE" \
  worker.actor.model.trust_remote_code=true \
  worker.actor.model.enable_gradient_checkpointing=true \
  worker.actor.model.lora.rank=64 \
  worker.actor.model.lora.alpha=64 \
  worker.actor.model.lora.target_modules=all-linear \
  worker.actor.optim.lr="$LR" \
  worker.actor.optim.strategy=adamw \
  worker.actor.fsdp.torch_dtype=bf16 \
  worker.actor.global_batch_size=32 \
  worker.actor.padding_free=false \
  worker.actor.micro_batch_size_per_device_for_update=1 \
  worker.actor.micro_batch_size_per_device_for_experience=2 \
  worker.actor.clip_ratio_low=0.2 \
  worker.actor.clip_ratio_high=0.28 \
  worker.actor.offload.offload_params=true \
  worker.actor.offload.offload_optimizer=true \
  worker.rollout.n="$G" \
  worker.rollout.temperature=1.0 \
  worker.rollout.tensor_parallel_size=1 \
  worker.rollout.gpu_memory_utilization=0.30 \
  worker.rollout.enforce_eager=true \
  worker.ref.offload.offload_params=true \
  worker.reward.reward_function="$WORK/train/easyr1_nayeli_reward.py:compute_score" \
  algorithm.adv_estimator=grpo \
  algorithm.disable_kl=false \
  algorithm.use_kl_loss=true \
  algorithm.kl_coef="$KL_COEF" \
  algorithm.kl_penalty=low_var_kl \
  algorithm.online_filtering=true \
  algorithm.filter_key=accuracy_normalized \
  algorithm.filter_low=0.01 \
  algorithm.filter_high=0.99 \
  trainer.project_name=nayeli_easyr1 \
  trainer.experiment_name=dapo_own_hotpatch_1b_v4_focused \
  trainer.logger=[console,file] \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node=1 \
  trainer.total_epochs="$EPOCHS" \
  trainer.max_try_make_batch=32 \
  trainer.val_freq=5 \
  trainer.val_before_train=true \
  trainer.save_freq=10 \
  trainer.save_limit=8 \
  trainer.save_checkpoint_path="$OUT/checkpoints"

echo "==== EasyR1 DAPO v4 done $(date '+%F %T') ===="
