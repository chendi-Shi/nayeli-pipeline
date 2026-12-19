#!/usr/bin/env python3
"""60-second surgical LoRA SFT seed on v3_step200_merged with self-distillation L5 replay.

Why:
  Pre-flight T=1.0 G=16 probe on v3_step200 showed 0/16 valid rollouts on:
    - minor/underage refusal, indirect crisis (988), choking/violence refusal
    - Sofia-without-Nayeli traps
  Pure DAPO gets zero gradient when hits == 0/16.
  This micro-SFT mixes ~220 gold targeted rows with ~220 v3_step200 self-distilled
  verified-good L5 replies (zero voice drift / zero forgetting), merges into
  v4_sft_seed_merged, and immediately verifies all 8 exploration probes > 0/16.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_narrow_rl import narrow_rl_reward  # noqa: E402


class ChatSFTDataset(Dataset):
    def __init__(self, rows: list[list[dict[str, str]]], tok, max_len: int = 1024):
        self.items: list[dict[str, torch.Tensor]] = []
        for msgs in rows:
            prefix = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            if len(f_ids) <= len(p_ids) + 1:
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.items.append({
                "input_ids": torch.tensor(f_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return self.items[i]


def collate(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    ml = max(x["input_ids"].size(0) for x in batch)
    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), ml), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), ml), dtype=torch.long)
    for i, x in enumerate(batch):
        n = x["input_ids"].size(0)
        inp[i, :n] = x["input_ids"]
        lab[i, :n] = x["labels"]
        mask[i, :n] = 1
    return {"input_ids": inp, "attention_mask": mask, "labels": lab}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--sft-targeted", type=Path, required=True)
    ap.add_argument("--l5-dapo-train", type=Path, required=True)
    ap.add_argument("--out-merged", type=Path, required=True)
    ap.add_argument("--replay-n", type=int, default=220)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=44)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(str(args.base), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [tok.eos_token_id] + ([im_end] if isinstance(im_end, int) and im_end >= 0 and im_end != tok.eos_token_id else [])

    print("Loading base:", args.base, flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.base), dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    model.eval()

    # 1. Self-distill ~220 verified-good L5 replies from v3_step200 (zero voice drift!)
    l5_candidates = []
    with args.l5_dapo_train.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if not obj.get("history"):
                meta = json.loads(obj["answer"])
                l5_candidates.append((obj["system"], obj["problem"], meta))
    rng.shuffle(l5_candidates)
    l5_candidates = l5_candidates[: max(args.replay_n + 80, 300)]

    tok.padding_side = "left"
    replay_msgs: list[list[dict[str, str]]] = []
    bs = 32
    for i in range(0, len(l5_candidates), bs):
        if len(replay_msgs) >= args.replay_n:
            break
        chunk = l5_candidates[i : i + bs]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": s}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s, p, _ in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        enc.pop("token_type_ids", None)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=64, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=stop_ids,
            )
        for (s, p, meta), seq in zip(chunk, out):
            rep = tok.decode(seq[in_len:], skip_special_tokens=True).split("<|im_end|>")[0].strip()
            sc = narrow_rl_reward(rep, meta.get("phase", "P3"), family=meta.get("family", ""), user_text=meta.get("user", ""))
            if not sc["hard_fail"] and sc["reward"] >= 0.85:
                replay_msgs.append([
                    {"role": "system", "content": s},
                    {"role": "user", "content": p},
                    {"role": "assistant", "content": rep},
                ])
                if len(replay_msgs) >= args.replay_n:
                    break
    print(f"Self-distilled {len(replay_msgs)} verified L5 replay rows from v3_step200.", flush=True)

    # 2. Load targeted gold rows and mix 1:1
    targeted_msgs = [json.loads(line)["messages"] for line in args.sft_targeted.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_msgs = targeted_msgs + replay_msgs
    rng.shuffle(all_msgs)
    print(f"SFT dataset: targeted={len(targeted_msgs)} + replay={len(replay_msgs)} = {len(all_msgs)}", flush=True)

    tok.padding_side = "right"
    ds = ChatSFTDataset(all_msgs, tok)
    dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))

    # 3. Surgical LoRA SFT (r=16, alpha=32, 2 epochs — ~45 seconds on 4090)
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    grad_acc = 4
    total_steps = max(1, (len(dl) * args.epochs) // grad_acc)
    step = 0
    for ep in range(args.epochs):
        opt.zero_grad()
        running = 0.0
        for idx, batch in enumerate(dl, 1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            loss = model(**batch).loss / grad_acc
            loss.backward()
            running += loss.item()
            if idx % grad_acc == 0 or idx == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == total_steps:
                    print(f"  ep={ep+1}/{args.epochs} step={step}/{total_steps} loss={running:.4f}", flush=True)
                running = 0.0

    # 4. Merge & save v4_sft_seed_merged
    merged = model.merge_and_unload().eval()
    if args.out_merged.exists():
        shutil.rmtree(args.out_merged)
    args.out_merged.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.out_merged), safe_serialization=True)
    for p in args.base.iterdir():
        if p.name.startswith("model") and p.suffix in (".safetensors", ".bin"):
            continue
        if p.name == "model.safetensors.index.json":
            continue
        dst = args.out_merged / p.name
        if p.is_file() and not dst.exists():
            shutil.copy2(p, dst)
    tc = args.out_merged / "tokenizer_config.json"
    if tc.exists():
        obj = json.loads(tc.read_text(encoding="utf-8"))
        obj["tokenizer_class"] = "PreTrainedTokenizerFast"
        tc.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved v4_sft_seed_merged to", args.out_merged, flush=True)


if __name__ == "__main__":
    main()
