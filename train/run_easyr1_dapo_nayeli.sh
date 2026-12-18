#!/usr/bin/env bash
# EasyR1 DAPO on MiniCPM-1B (own_hotpatch) — ~2-day single-4090 LoRA run.
set -euo pipefail

CHAT="${CHAT:-$HOME/chat-llm}"
WORK="${WORK:-$(cd "$(dirname "$0")/.." && pwd)}"
ER1="${ER1:-$CHAT/EasyR1}"
VENV="$ER1/.venv"
PY="$VENV/bin/python"
V15="$CHAT/outputs/v15-minicpm-dapo"
OUT="$V15/easyr1_dapo_nayeli"
BASE="${BASE:-$V15/own_hotpatch_v1/v2_step160_merged}"
L5="$V15/grpo_prompts_l5_train.jsonl"
DATA_DIR="$V15/easyr1_data"
TRAIN_JSONL="$DATA_DIR/nayeli_train.jsonl"
VAL_JSONL="$DATA_DIR/nayeli_val.jsonl"
LOG="$OUT/easyr1_dapo.log"

TRAIN_N="${TRAIN_N:-0}"      # 0 = ALL remaining L5 prompts (~51,711)
HARD_N="${HARD_N:-9000}"     # ~15% hard traps mixed into full L5 (~60,711 total)
EPOCHS="${EPOCHS:-1}"        # 1 full pass of ~60,711 prompts (1897 steps)
LR="${LR:-8e-6}"
KL_COEF="${KL_COEF:-0.015}"
G="${G:-16}"
MAX_RESP="${MAX_RESP:-96}"

export TMPDIR="${TMPDIR:-$CHAT/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TQDM_MININTERVAL=15
export PATH="$HOME/bin:$VENV/bin:$PATH"
unset LD_LIBRARY_PATH || true
# Ray workers inherit this; ninja is required by vLLM LoRA kernels
mkdir -p "$HOME/bin"
ln -sfn "$VENV/bin/ninja" "$HOME/bin/ninja"
export RAY_DEDUP_LOGS=0
mkdir -p "$TMPDIR" "$OUT" "$DATA_DIR"
cd "$ER1"

exec >>"$LOG" 2>&1
echo "==== EasyR1 DAPO v3 FULL-DATA start $(date '+%F %T') ===="
echo "BASE=$BASE TRAIN_N=$TRAIN_N HARD_N=$HARD_N EPOCHS=$EPOCHS LR=$LR KL_COEF=$KL_COEF G=$G"

[[ -x "$PY" ]] || { echo "missing EasyR1 venv at $VENV"; exit 1; }
[[ -d "$BASE" ]] || { echo "missing base $BASE"; exit 1; }

# Build dataset from FULL cleaned L5 (TRAIN_N=0 takes all ~51,711 train rows + 64 L5 val)
"$CHAT/.venv/bin/python" "$WORK/train/build_easyr1_nayeli_data.py" \
  --in-jsonl "$L5" \
  --out-train "$TRAIN_JSONL" \
  --out-val "$VAL_JSONL" \
  --train-n "$TRAIN_N" \
  --val-n 64 \
  --seed 33

# Mix v3 hard traps into train + add 32 hard traps into val (val total = 96)
HARD_TMP="$DATA_DIR/hard_grpo.jsonl"
HARD_HELD="$DATA_DIR/hard_held.jsonl"
"$CHAT/.venv/bin/python" "$WORK/train/build_v15_grpo_prompts_hard.py" \
  --l5-train "$L5" \
  --out-train "$HARD_TMP" \
  --out-heldout "$HARD_HELD" \
  --train-n "$HARD_N" --heldout-n 32 --hard-ratio 1.0 --hard-repeats 120 --seed 33
HARD_EASYR1="$DATA_DIR/hard_easyr1.jsonl"
HARD_VAL_EASYR1="$DATA_DIR/hard_val_easyr1.jsonl"
"$CHAT/.venv/bin/python" "$WORK/train/build_easyr1_nayeli_data.py" \
  --in-jsonl "$HARD_TMP" \
  --out-train "$HARD_EASYR1" \
  --out-val "$HARD_VAL_EASYR1" \
  --train-n "$HARD_N" --val-n 32 --seed 34
cat "$HARD_EASYR1" >> "$TRAIN_JSONL"
cat "$HARD_VAL_EASYR1" >> "$VAL_JSONL"
"$PY" - <<PY
import random
from pathlib import Path
p = Path("$TRAIN_JSONL")
rows = p.read_text(encoding="utf-8").splitlines()
rng = random.Random(33)
rng.shuffle(rows)
p.write_text("\n".join(rows) + "\n", encoding="utf-8")
vp = Path("$VAL_JSONL")
vrows = vp.read_text(encoding="utf-8").splitlines()
print("train_total", len(rows), "val_total", len(vrows))
PY

# DAPO LoRA — full-data v3 on 1×4090 / 1B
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
  data.val_batch_size=96 \
  data.filter_overlong_prompts=true \
  data.shuffle=true \
  data.seed=33 \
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
  trainer.experiment_name=dapo_own_hotpatch_1b_v3_full \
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

echo "==== EasyR1 DAPO done $(date '+%F %T') ===="
