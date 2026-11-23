#!/usr/bin/env bash
# score -> select -> train v1d (background). Run: bash ~/nayeli-work/run_v1d.sh
set -euo pipefail
PY=/home/bysx/chat-llm/.venv/bin/python
WORK=/home/bysx/nayeli-work
DATA=/home/bysx/chat-llm-gf/training/sft/en_train_v1d_sel.jsonl
TOTAL=124354

echo "== 0. waiting for judge scoring =="
while [ "$(wc -l < "$WORK/scores.jsonl" 2>/dev/null || echo 0)" -lt "$TOTAL" ]; do
  echo "   scoring $(wc -l < "$WORK/scores.jsonl" 2>/dev/null || echo 0)/$TOTAL"
  sleep 20
done
echo "   scoring done: $(wc -l < "$WORK/scores.jsonl") rows"

echo "== 1. curating 15k =="
$PY "$WORK/select_data.py" --scores "$WORK/scores.jsonl" --out "$DATA" --target 15000

echo "== 2. freeing GPU (demo server) =="
if [ -f /home/bysx/nayeli-demo/demo.pid ]; then
  kill "$(cat /home/bysx/nayeli-demo/demo.pid)" 2>/dev/null || true
  sleep 3
fi

echo "== 3. training v1d from v1b (background) =="
cd /home/bysx/chat-llm-gf
nohup $PY training/companion/train_gf_lora.py \
  --model /home/bysx/chat-llm/outputs/en-sft-v1b-merged \
  --data "$DATA" \
  --out /home/bysx/chat-llm/outputs/en-sft-v1d \
  --epochs 1 --lr 2e-5 --r 16 --alpha 32 --bs 2 --gas 8 \
  > "$WORK/v1d_train.log" 2>&1 &
echo $! > "$WORK/train.pid"
echo "   pid $(cat "$WORK/train.pid")  log $WORK/v1d_train.log"
echo "   watch: tail -f $WORK/v1d_train.log"
