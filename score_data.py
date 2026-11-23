#!/usr/bin/env python3
"""Score every SFT row with the trained verbal judge: P(YES)-P(NO)."""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

JUDGE_SYSTEM = ("You are checking whether a reply sounds like Nayeli, a girlfriend "
                "character: short, warm, reacts to what he said, no advice, no invented "
                "details. Answer only YES or NO.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    model = PeftModel.from_pretrained(model, a.judge).eval()
    yes = tok.encode("YES", add_special_tokens=False)[0]
    no = tok.encode("NO", add_special_tokens=False)[0]

    rows = []
    with open(a.data, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if a.limit:
        rows = rows[:a.limit]
    print(f"rows {len(rows)}", flush=True)

    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as out, torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            texts, sysc = [], []
            for r in chunk:
                msgs = r.get("messages") or []
                sysmsg = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
                user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                reply = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
                sysc.append(sysmsg)
                texts.append(tok.apply_chat_template(
                    [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": f"He said: {user}\nHer reply: {reply}"}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False))
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                      max_length=512).to("cuda")
            logits = model(**enc).logits[:, -1, :].float()
            p = torch.softmax(logits[:, [yes, no]], dim=-1)
            scores = (p[:, 0] - p[:, 1]).cpu().tolist()
            for r, system, sc in zip(chunk, sysc, scores):
                msgs = r.get("messages") or []
                user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                reply = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
                out.write(json.dumps({"score": round(float(sc), 4), "system": system,
                                      "user": user, "reply": reply,
                                      "meta": r.get("meta", {})}, ensure_ascii=False) + "\n")
            if (i // a.batch) % 100 == 0:
                el = time.time() - t0
                print(f"{i}/{len(rows)} {el:.0f}s", flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
