#!/usr/bin/env bash
# 评测一个新模型：合并(如需) → 注册到三套基准 → 跑评测 → 汇总
# 用法: bash eval_model.sh <adapter或merged目录> <模型名> [基座merged目录]
set -uo pipefail
SRC="$1"; NAME="$2"; BASE="${3:-/home/bysx/chat-llm/outputs/en-sft-v1b-merged}"
OUT="/home/bysx/chat-llm/outputs/${NAME}-merged"
PY=/home/bysx/chat-llm/.venv/bin/python
EV=/home/bysx/llm-eval

need_gpu() {
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "${free:-0}" -lt 4500 ]; then
    echo "!! GPU 可用显存 ${free} MiB < 4500，评测会 OOM。等训练跑完再执行。"
    exit 1
  fi
}

if [ -f "$SRC/config.json" ] && [ ! -f "$SRC/adapter_config.json" ]; then
  OUT="$SRC"; echo "== 已是合并模型: $OUT"
else
  if [ ! -f "$SRC/adapter_config.json" ] && [ -f "$SRC/adapter/adapter_config.json" ]; then
    SRC="$SRC/adapter"
  fi
  echo "== 1/4 合并 adapter ($SRC) -> $OUT"
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $PY - "$SRC" "$BASE" "$OUT" <<'PY'
import sys
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
adapter, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
m = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16", device_map={"": "cpu"})
m = PeftModel.from_pretrained(m, adapter)
m.merge_and_unload().save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print("merged ->", out)
PY
fi

echo "== 2/4 注册到三套基准"
python3 - "$NAME" "$OUT" <<'PY'
import json, sys
name, path = sys.argv[1], sys.argv[2]
for cfg in ("deepseek-daily.json", "deepseek-intimate.json", "deepseek-p47.json"):
    p = f"/home/bysx/llm-eval/configs/{cfg}"
    c = json.load(open(p))
    if any(m["name"] == name for m in c["models"]):
        print("  skip (已存在):", cfg)
        continue
    c["models"].append({"name": name, "backend": "hf", "path": path, "note": "eval_model.sh",
                        "max_new_tokens": 64, "temperature": 0})
    json.dump(c, open(p, "w"), ensure_ascii=False, indent=2)
    print("  added:", cfg)
PY

need_gpu
echo "== 3/4 跑评测"
cd "$EV"
for cfg in deepseek-daily.json deepseek-intimate.json deepseek-p47.json; do
  echo "--- $cfg"
  $PY -m evalkit run --config "configs/$cfg" --models "$NAME" 2>&1 | tail -2
done

echo "== 4/4 汇总"
python3 - "$NAME" <<'PY'
import glob, json, os, sys
name = sys.argv[1]
rows = []
for p in sorted(glob.glob("/home/bysx/llm-eval/runs/*/summary.json"), key=os.path.getmtime, reverse=True)[:6]:
    s = json.load(open(p))
    models = s.get("models") or []
    for m in models:
        if m.get("name") == name:
            rows.append((os.path.basename(os.path.dirname(p)), m.get("overall10")))
print(f"{name}:")
for run, score in rows:
    print(f"  {run}  {score}")
PY
