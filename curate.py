#!/usr/bin/env python3
"""Four-layer curation: rules -> judge scoring -> diversity -> decontamination."""
import argparse, hashlib, json, os, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.request

import threading
_RATE_LOCK = threading.Lock()
_RATE_LAST = [0.0]

PHASE_MAX = {"P0": 20, "P1": 22, "P2": 16, "P3": 14, "P4": 10, "P7": 24, "PX": 20}
AI = re.compile(r"\b(as an ai|language model|i am an ai|i'm an ai|assistant|chatbot)\b", re.I)
NARRATE = re.compile(r"\b(i (moan|gasp|arch|shiver|tremble|whimper|sigh)|my body|she (moans|gasps))\b", re.I)
FETCH = re.compile(r"\b(i'?ll|i will|i'?m going to|let me)\b[^.]{0,20}\b(get|make|bring|pour|open|cook|grab|fetch|fix)\b", re.I)
CJK = re.compile(r"[\u4e00-\u9fff]")
BADCHARS = re.compile(r"[*\[\]{}<>#|]")

JUDGE_PROMPT = """You are auditing one line from an intimate roleplay dataset.

Phase: {phase}
He said: {user}
Her reply: {reply}

Score 1-5:
- phase: does the reply stay in this phase (no escalation, no skipping to another phase)
- natural: does it sound like a real person in bed, spoken not written

Score 1-10:
- overall: if you were him, how good is this line?

Return JSON only: {{"phase": <1-5>, "natural": <1-5>, "overall": <1-10>, "why": "<short>"}}"""


def load_key(path=Path.home() / "llm-eval/.env", env_key="DEEPSEEK_API_KEY"):
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith(env_key + "="):
                return line.split("=", 1)[1].strip()
    return os.environ.get(env_key, "")


def judge_one(url, model, key, phase, user, reply, retries=4, min_interval=0.0):
    prompt = JUDGE_PROMPT.format(phase=phase, user=user, reply=reply)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.2, "max_tokens": 120}).encode()
    for i in range(retries):
        try:
            if min_interval:
                with _RATE_LOCK:
                    wait = min_interval - (time.time() - _RATE_LAST[0])
                    if wait > 0:
                        time.sleep(wait)
                    _RATE_LAST[0] = time.time()
            req = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = json.loads(r.read().decode())
            br = payload.get("base_resp") or {}
            if br.get("status_code") not in (None, 0):
                raise RuntimeError(f"api {br.get('status_code')}: {br.get('status_msg')}")
            text = payload["choices"][0]["message"]["content"]
            s, e = text.find("{"), text.rfind("}")
            d = json.loads(text[s:e + 1])
            return {"phase": int(d.get("phase", 0)), "natural": int(d.get("natural", 0)),
                    "overall": int(d.get("overall", 0)), "why": str(d.get("why", ""))[:120]}
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def rules(rows, args):
    keep, seen, users, openers = [], set(), Counter(), Counter()
    drops = Counter()
    q_total, opener_cap = 0, max(5, int(len(rows) * 0.03))
    for r in rows:
        m = r.get("messages") or []
        user = next((x["content"] for x in m if x.get("role") == "user"), "").strip()
        reply = next((x["content"] for x in m if x.get("role") == "assistant"), "").strip()
        ph = (r.get("meta") or {}).get("phase", "P1")
        w = len(reply.split())
        if not user or not reply:
            drops["empty"] += 1; continue
        if CJK.search(user + reply) or BADCHARS.search(reply):
            drops["format"] += 1; continue
        if not 3 <= len(user.split()) <= 32:
            drops["user_len"] += 1; continue
        if not 2 <= w <= PHASE_MAX.get(ph, 20):
            drops["reply_len"] += 1; continue
        if AI.search(reply) or FETCH.search(reply) or (NARRATE.search(reply) and not args.allow_narration):
            drops["banned"] += 1; continue
        if len(set(reply.lower().split())) < max(2, w * 0.5):
            drops["repetitive"] += 1; continue
        if reply.endswith("?") and keep and q_total / len(keep) >= args.max_question:
            drops["question_rate"] += 1; continue
        if users[user.lower()] >= 2:
            drops["dup_user"] += 1; continue
        op = " ".join(reply.lower().split()[:2])
        if openers[op] >= opener_cap:
            drops["opener_cap"] += 1; continue
        k = (user.lower(), reply.lower())
        if k in seen:
            drops["dup_pair"] += 1; continue
        seen.add(k); users[user.lower()] += 1; openers[op] += 1
        q_total += int(reply.endswith("?"))
        keep.append(r)
    return keep, drops


def embed(texts, batch=128):
    import numpy as np
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval()
    out = []
    import torch
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=64, return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(v, dim=-1)
            out.append(v.numpy())
    return np.vstack(out) if out else np.zeros((0, 384), dtype="float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=str(Path.home() / "nayeli-work/curate_report.md"))
    ap.add_argument("--judge-provider", choices=["local", "minimax", "deepseek"], default="local",
                    help="local = 4090 上的 7B vLLM (:8001)")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--judge-model", default="")
    ap.add_argument("--judge-key", default="")
    ap.add_argument("--min-interval", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-overall", type=int, default=6)
    ap.add_argument("--min-phase", type=int, default=3)
    ap.add_argument("--keep-frac", type=float, default=0.75)
    ap.add_argument("--nn", type=float, default=0.92)
    ap.add_argument("--decontam", type=float, default=0.90)
    ap.add_argument("--eval-set", nargs="*", default=[str(Path.home() / "llm-eval/prompts/bench.jsonl"),
                                                       str(Path.home() / "llm-eval/prompts/bench_intimate.jsonl")])
    ap.add_argument("--max-question", type=float, default=0.25)
    ap.add_argument("--allow-narration", action="store_true",
                    help="keep self-described body actions (I moan / my body); off by default")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if a.judge_provider == "local":
        a.judge_url = a.judge_url or "http://127.0.0.1:8001/v1/chat/completions"
        a.judge_model = a.judge_model or "Qwen/Qwen2.5-7B-Instruct"
        a.judge_key = a.judge_key or "EMPTY"
    elif a.judge_provider == "minimax":
        a.judge_url = a.judge_url or "https://api.minimax.chat/v1/text/chatcompletion_v2"
        a.judge_model = a.judge_model or "MiniMax-Text-01"
        a.judge_key = a.judge_key or load_key(env_key="MINIMAX_API_KEY")
        a.min_interval = a.min_interval or 0.4
        a.workers = min(a.workers, 4)
    else:
        a.judge_url = a.judge_url or "https://api.deepseek.com/chat/completions"
        a.judge_model = a.judge_model or "deepseek-chat"
        a.judge_key = a.judge_key or load_key()

    rows, bad = [], 0
    for line in Path(a.inp).expanduser().read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        print(f"skipped {bad} malformed lines", flush=True)
    if a.limit:
        rows = rows[:a.limit]
    total = len(rows)

    # layer 1: rules
    keep, drops = rules(rows, a)
    print(f"L1 rules: {total} -> {len(keep)}", flush=True)

    # layer 2: judge
    scores = {}
    cache = Path(str(Path(a.out).expanduser().with_suffix("")) + f".{a.judge_provider}.scores.jsonl")
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                scores[d["k"]] = d["s"]
    if not a.skip_judge:
        key = a.judge_key or load_key()
        todo = []
        for r in keep:
            m = r["messages"]
            u, v = m[1]["content"], m[2]["content"]
            k = hashlib.sha1((u + "\n" + v).encode()).hexdigest()[:16]
            if k not in scores:
                todo.append((k, (r.get("meta") or {}).get("phase", "P1"), u, v))
        print(f"L2 judge: {len(todo)} calls", flush=True)
        with cache.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(judge_one, a.judge_url, a.judge_model, key, ph, u, v,
                              min_interval=a.min_interval): k for k, ph, u, v in todo}
            done = 0
            for fut in as_completed(futs):
                k = futs[fut]
                s = fut.result()
                if s:
                    scores[k] = s
                    fh.write(json.dumps({"k": k, "s": s}, ensure_ascii=False) + "\n")
                done += 1
                if done % 500 == 0:
                    print(f"  scored {done}/{len(todo)}", flush=True)

    if a.skip_judge:
        for r in keep:
            r["_score"] = {"overall": 0, "phase": 0, "natural": 0}
        scored = list(keep)
        print(f"L2 skipped, passing {len(scored)}", flush=True)
    if not a.skip_judge:
        scored = []
    for r in ([] if a.skip_judge else keep):
        m = r["messages"]
        k = hashlib.sha1((m[1]["content"] + "\n" + m[2]["content"]).encode()).hexdigest()[:16]
        s = scores.get(k)
        if not s:
            continue
        if s["overall"] < a.min_overall or s["phase"] < a.min_phase:
            continue
        r["_score"] = s
        scored.append(r)
    if not a.skip_judge:
        scored.sort(key=lambda r: -r["_score"]["overall"])
        scored = scored[:int(len(scored) * a.keep_frac)]
    print(f"L2 keep: {len(scored)}", flush=True)

    # layer 3: diversity (drop near duplicates, keep high scores first)
    import numpy as np
    embs = embed([r["messages"][2]["content"] for r in scored]) if scored else None
    sel = np.zeros_like(embs)
    n_sel, mask = 0, []
    for i in range(len(scored)):
        v = embs[i]
        if n_sel and float((sel[:n_sel] @ v).max()) > a.nn:
            mask.append(False)
            continue
        sel[n_sel] = v
        n_sel += 1
        mask.append(True)
    picked = [r for r, k in zip(scored, mask) if k]
    print(f"L3 diversity: {len(scored)} -> {len(picked)}", flush=True)

    # layer 4: decontamination against eval prompts
    eval_texts = []
    for p in a.eval_set:
        path = Path(p).expanduser()
        if path.exists():
            eval_texts += [json.loads(l)["user"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    removed = 0
    if eval_texts and picked:
        ev = embed(eval_texts)
        uv = embed([r["messages"][1]["content"] for r in picked])
        sims = (uv @ ev.T).max(axis=1)
        keep_mask = sims <= a.decontam
        removed = int((~keep_mask).sum())
        picked = [r for r, k in zip(picked, keep_mask) if k]
    print(f"L4 decontam: removed {removed}, final {len(picked)}", flush=True)

    with Path(a.out).expanduser().open("w", encoding="utf-8") as fh:
        for r in picked:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "_score"}, ensure_ascii=False) + "\n")

    ph = Counter((r.get("meta") or {}).get("phase") for r in picked)
    sc = [r["_score"]["overall"] for r in picked]
    lines = ["# 四层清洗报告", "",
             f"- 输入 {total} → 规则后 {total - sum(drops.values())} → 打分后 {len(scored)} → 多样性后 → 最终 **{len(picked)}**",
             f"- 各 phase：{dict(sorted(ph.items()))}",
             f"- 判官均分 {sum(sc)/max(1,len(sc)):.2f}/10",
             f"- 去污染剔除 {removed} 条",
             f"- 自述动作过滤：{'关闭' if a.allow_narration else '开启'}",
             "", "## 规则丢弃", "", "| 原因 | 条数 |", "|---|---:|"]
    for k, v in drops.most_common():
        lines.append(f"| {k} | {v} |")
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out} ({len(picked)}) and {a.report}", flush=True)


if __name__ == "__main__":
    main()
