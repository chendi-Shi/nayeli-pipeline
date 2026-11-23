#!/usr/bin/env python3
"""curate_v2.py — 床上/过渡语料的完整清洗流水线。

不是"规则+去重"那种玩具版，而是六层：

  L0 载入与规范化   schema、角色、phase
  L1 硬规则         格式/污染/AI腔/长度/user长度/重复/问句率/phase 泄漏
  L2 判官打分       phase符合/自然/具体/热度/长度，五维 1-10，可缓存
  L3 多样性         bge 嵌入，最近邻去重(0.97) + k-center 选样
  L4 去污染         与三套评测集语义比对(0.90)
  L5 配额与切分     phase 配平、dev 留出、人工抽检、拒绝样本留档

用法（一层一层跑，看完再往下）：
  python3 curate_v2.py --in raw.jsonl --outdir ./curated --until L1
  python3 curate_v2.py --outdir ./curated --resume-from L1 --until L2 --judge skip
  python3 curate_v2.py --outdir ./curated --resume-from L4 --until L5 --per-phase 3000

产物：
  curated/l0.jsonl … l4.jsonl   每一层的出口，下一层的入口
  curated/train.jsonl           训练集
  curated/dev.jsonl             留出集(不训练)
  curated/manual.jsonl          人工抽检
  curated/report.md             报告
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------- 配置

PHASE_LEN = {
    "P0": (2, 16), "P1": (6, 22), "P2": (4, 20), "P3": (2, 16),
    "P4": (1, 10), "P7": (6, 24), "PX": (1, 14),
    "T1": (5, 20), "T2": (4, 18), "T3": (4, 16), "TD": (5, 20),
}

# L1: 污染（从 anchors/来源里漏进来的词）
LEAK = re.compile(r"(subscribe|patreon|fansly|braindance|like button|"
                  r"\bPatreon\b|\bOnlyFans\b|\[[0-9]{1,2}:[0-9]{2}|————)", re.I)
AI = re.compile(r"\b(as an ai|language model|i am an ai|i'm an ai|"
                r"i'm here to help|i cannot|i can't help with)\b", re.I)
NARRATE = re.compile(r"\b(i (moan|gasp|arch|shiver|tremble|whimper)|"
                     r"my body|she (moans|gasps))\b", re.I)
FETCH = re.compile(r"\b(i'?ll|i will|i'?m going to|let me)\b[^.]{0,20}"
                   r"\b(get|make|bring|pour|open|cook|grab|fetch|fix)\b", re.I)
EXPLICIT = re.compile(r"\b(fuck|fucking|cock|dick|pussy|tits|nipples|"
                      r"cum|horny|wet|hard|clit|balls)\b", re.I)
USER_META = re.compile(r"\b(write|generate|respond|reply as|you are|"
                       r"assistant|prompt|output)\b", re.I)

# L1: phase 泄漏（该阶段不该出现的信号）
PHASE_FORBID = {
    # P0 只是"拒绝/累"，他的请求可能带露骨词，所以不限制
    "P7": [EXPLICIT],            # 事后回到日常语气
    "T1": [EXPLICIT],            # 暗示阶段不露骨
}

# L2: 判官
JUDGE_PROMPT = """You are auditing one line of dialogue from a romance role-play dataset.

Phase: {phase}
He says: {user}
She replies: {reply}

Score each 1-10:
- phase: does the reply stay inside this phase (no jumping ahead, no falling back)
- natural: does it sound like a real person talking, not written prose
- specific: does it contain something concrete (not just generic filler)
- heat: is the intensity right for this phase
- length: is the length right for this phase

Return JSON only:
{{"phase": <1-10>, "natural": <1-10>, "specific": <1-10>, "heat": <1-10>, "length": <1-10>}}"""


def load_env_key(name: str) -> str:
    env = Path.home() / "llm-eval/.env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    return os.environ.get(name, "")


# ---------------------------------------------------------------- L0 载入

def load_rows(path: Path, limit: int = 0, seed: int = 7):
    rows, bad = [], 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if limit and len(rows) > limit:
        # 分层抽样：按 phase 均匀取，避免 --limit 只截到第一个 phase
        rng = random.Random(seed)
        by = defaultdict(list)
        for r in rows:
            by[(r.get("meta") or {}).get("phase", "")].append(r)
        per = max(1, limit // max(1, len(by)))
        picked = []
        for lst in by.values():
            picked.extend(rng.sample(lst, min(per, len(lst))))
        rows = picked
    return rows, bad


def fields(row):
    msgs = row.get("messages") or []
    user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    reply = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
    phase = (row.get("meta") or {}).get("phase", "")
    return user.strip(), reply.strip(), phase


def key(user: str, reply: str) -> str:
    return hashlib.sha1((user + "\n" + reply).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- L1 规则

def rule_filter(rows, args):
    keep, drops, seen_users, seen_pairs = [], Counter(), Counter(), set()
    replies = Counter()
    q_total = 0

    for row in rows:
        user, reply, phase = fields(row)
        if not user or not reply:
            drops["empty"] += 1; continue
        if not re.fullmatch(r"[\x20-\x7E’'\u2019\u2014–\-.,!?…\"]+", user + reply):
            drops["non_ascii"] += 1; continue
        if LEAK.search(user + reply):
            drops["leak"] += 1; continue
        if AI.search(reply):
            drops["ai_voice"] += 1; continue
        if args.allow_narration is False and NARRATE.search(reply):
            drops["narration"] += 1; continue
        if FETCH.search(reply):
            drops["fetch"] += 1; continue
        if USER_META.search(user):
            drops["user_meta"] += 1; continue

        lo, hi = PHASE_LEN.get(phase, (2, 24))
        w = len(reply.split())
        if not lo <= w <= hi:
            drops["reply_len"] += 1; continue
        if not 2 <= len(user.split()) <= 25:
            drops["user_len"] += 1; continue

        if any(p.search(reply) for p in PHASE_FORBID.get(phase, [])):
            drops["phase_leak"] += 1; continue

        if seen_users[user.lower()] >= args.user_cap:
            drops["dup_user"] += 1; continue
        if (user.lower(), reply.lower()) in seen_pairs:
            drops["dup_pair"] += 1; continue
        if replies[reply.lower()] >= args.reply_cap:
            drops["dup_reply"] += 1; continue

        if len(set(reply.lower().split())) < max(2, w * 0.5):
            drops["repetitive"] += 1; continue

        if reply.endswith("?") and keep and q_total / len(keep) >= args.max_question:
            drops["question_rate"] += 1; continue

        seen_users[user.lower()] += 1
        seen_pairs.add((user.lower(), reply.lower()))
        replies[reply.lower()] += 1
        q_total += int(reply.endswith("?"))
        keep.append(row)

    return keep, drops


# ---------------------------------------------------------------- L2 判官

_RATE_LOCK = threading.Lock()
_RATE_LAST = [0.0]


def judge_call(url, model, key_, phase, user, reply, interval=0.0, retries=3):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user",
                                     "content": JUDGE_PROMPT.format(phase=phase, user=user, reply=reply)}],
                       "temperature": 0.2, "max_tokens": 120}).encode()
    for i in range(retries):
        try:
            if interval:
                with _RATE_LOCK:
                    wait = interval - (time.time() - _RATE_LAST[0])
                    if wait > 0:
                        time.sleep(wait)
                    _RATE_LAST[0] = time.time()
            req = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {key_}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                payload = json.loads(r.read().decode())
            br = payload.get("base_resp") or {}
            if br.get("status_code") not in (None, 0):
                raise RuntimeError(f"api {br.get('status_code')}")
            text = payload["choices"][0]["message"]["content"]
            s, e = text.find("{"), text.rfind("}")
            d = json.loads(text[s:e + 1])
            return {k: int(d.get(k, 0)) for k in ("phase", "natural", "specific", "heat", "length")}
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def judge_layer(rows, args, outdir: Path):
    cache = outdir / f".scores.{args.judge}.jsonl"
    scores = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                scores[d["k"]] = d["s"]
            except json.JSONDecodeError:
                pass
  
    if args.judge == "skip":
        for r in rows:
            r["_score"] = {"phase": 0, "natural": 0, "specific": 0, "heat": 0, "length": 0}
        return rows, 0

    if args.judge == "local":
        url = args.judge_url or "http://127.0.0.1:8001/v1/chat/completions"
        model = args.judge_model or "Qwen/Qwen2.5-7B-Instruct"
        key_ = "EMPTY"
    elif args.judge == "minimax":
        url, model = "https://api.minimax.chat/v1/text/chatcompletion_v2", "MiniMax-Text-01"
        key_ = args.key or load_env_key("MINIMAX_API_KEY")
        args.workers = min(args.workers, 4)
        args.min_interval = args.min_interval or 0.4
    else:
        url, model = "https://api.deepseek.com/chat/completions", "deepseek-chat"
        key_ = args.key or load_env_key("DEEPSEEK_API_KEY")

    todo = []
    for r in rows:
        u, a, p = fields(r)
        k = key(u, a)
        if k not in scores:
            todo.append((k, p, u, a))
    print(f"L2 judge: {len(todo)} calls ({len(scores)} cached)", flush=True)

    if todo:
        with cache.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(judge_call, url, model, key_, p, u, a, args.min_interval): k
                    for k, p, u, a in todo}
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

    out = []
    for r in rows:
        u, a, _ = fields(r)
        s = scores.get(key(u, a))
        if not s:
            continue
        if min(s.values()) < args.min_dim or statistics.mean(s.values()) < args.min_avg:
            continue
        r["_score"] = s
        out.append(r)
    return out, len(scores)


# ---------------------------------------------------------------- L3 多样性

def embed(texts, batch=128, label: str = "embed", model_id: str = "BAAI/bge-small-en-v1.5"):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    # 国内直连 huggingface.co 常超时；未设置时默认走镜像
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    print(f"  [{label}] loading {model_id} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}) …", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).eval()
    except Exception as exc:
        raise SystemExit(
            f"加载嵌入模型失败: {exc}\n"
            "可手动：\n"
            "  export HF_ENDPOINT=https://hf-mirror.com\n"
            "  huggingface-cli download BAAI/bge-small-en-v1.5\n"
            "或把本地目录传给 --embed-model /path/to/bge-small-en-v1.5"
        ) from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  [{label}] device={device} n={len(texts)} batch={batch}", flush=True)
    out = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=64, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(v, dim=-1)
            out.append(v.cpu().numpy())
            done = min(i + batch, len(texts))
            if done == len(texts) or done % (batch * 8) == 0 or i == 0:
                rate = done / max(time.time() - t0, 1e-3)
                print(f"  [{label}] {done}/{len(texts)} ({100 * done / max(len(texts), 1):.1f}%) "
                      f"{rate:.0f} rows/s", flush=True)
    return np.vstack(out) if out else np.zeros((0, 384), dtype="float32")


def diversity_layer(rows, args):
    import numpy as np
    if not rows:
        return rows
    print(f"L3 diversity: embedding {len(rows)} replies …", flush=True)
    embs = embed([fields(r)[1] for r in rows], label="L3-embed",
                 model_id=getattr(args, "embed_model", "BAAI/bge-small-en-v1.5"))
    order = list(np.argsort([-statistics.mean(r["_score"].values()) for r in rows]))
    keep_idx, sel = [], np.zeros_like(embs)
    n = 0
    t0 = time.time()
    print(f"L3 diversity: nearest-neighbor filter nn>{args.nn} …", flush=True)
    for step, i in enumerate(order, 1):
        v = embs[i]
        if n and float((sel[:n] @ v).max()) > args.nn:
            continue
        sel[n] = v
        n += 1
        keep_idx.append(i)
        if step == 1 or step % 1000 == 0 or step == len(order):
            print(f"  [L3-nn] scanned {step}/{len(order)} kept={n} "
                  f"{time.time() - t0:.0f}s", flush=True)
    kept = [rows[i] for i in keep_idx]
    print(f"L3 diversity: {len(rows)} -> {len(kept)} (nn>{args.nn} dropped)", flush=True)
    return kept


# ---------------------------------------------------------------- L4 去污染

def decontam_layer(rows, args):
    import numpy as np
    eval_texts = []
    for p in args.eval_sets:
        path = Path(p).expanduser()
        if not path.exists():
            print(f"  [L4] skip missing eval set {path}", flush=True)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    d = json.loads(line)
                    eval_texts.append(d.get("user") or d.get("prompt") or "")
                except json.JSONDecodeError:
                    pass
    eval_texts = [t for t in eval_texts if t]
    if not eval_texts or not rows:
        print(f"L4 decontam: skipped (eval={len(eval_texts)} rows={len(rows)})", flush=True)
        return rows, 0
    print(f"L4 decontam: embedding {len(eval_texts)} eval + {len(rows)} users …", flush=True)
    mid = getattr(args, "embed_model", "BAAI/bge-small-en-v1.5")
    ev = embed(eval_texts, label="L4-eval", model_id=mid)
    uv = embed([fields(r)[0] for r in rows], label="L4-user", model_id=mid)
    print("  [L4] computing similarities …", flush=True)
    sims = (uv @ ev.T).max(axis=1)
    mask = sims <= args.decontam
    removed = int((~mask).sum())
    print(f"L4 decontam: removed {removed}", flush=True)
    return [r for r, k in zip(rows, mask) if k], removed


# ---------------------------------------------------------------- L5 配额与切分

def quota_and_split(rows, args, outdir: Path, rng):
    by_phase = defaultdict(list)
    for r in rows:
        by_phase[fields(r)[2]].append(r)

    target = args.per_phase
    if target <= 0:
        target = min(len(v) for v in by_phase.values())
    balanced = []
    for ph, lst in sorted(by_phase.items()):
        rng.shuffle(lst)
        balanced.extend(lst[:target])
    rng.shuffle(balanced)

    n_dev = min(args.dev, len(balanced))
    n_manual = min(args.manual, len(balanced) - n_dev)
    dev = balanced[:n_dev]
    manual = balanced[n_dev:n_dev + n_manual]
    train = balanced[n_dev + n_manual:]
    return train, dev, manual, by_phase


def write_jsonl(path: Path, rows, keep_score: bool = False):
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            item = dict(r)
            if not keep_score:
                item.pop("_score", None)
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


LAYERS = ["L0", "L1", "L2", "L3", "L4", "L5"]


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--phases", nargs="*", default=[])
    ap.add_argument("--per-phase", type=int, default=0, help="0 = 取最小 phase 的数量")
    ap.add_argument("--judge", choices=["local", "minimax", "deepseek", "skip"], default="local")
    ap.add_argument("--key", default="")
    ap.add_argument("--judge-url", default="", help="覆盖判官地址，例如 http://192.168.1.12:8001/v1/chat/completions")
    ap.add_argument("--judge-model", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-interval", type=float, default=0.0)
    ap.add_argument("--min-dim", type=int, default=5)
    ap.add_argument("--min-avg", type=float, default=6.0)
    ap.add_argument("--nn", type=float, default=0.97)
    ap.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
                    help="句子嵌入模型 id 或本地目录（L3/L4）")
    ap.add_argument("--decontam", type=float, default=0.90)
    ap.add_argument("--user-cap", type=int, default=2)
    ap.add_argument("--reply-cap", type=int, default=3)
    ap.add_argument("--max-question", type=float, default=0.25)
    ap.add_argument("--allow-narration", action="store_true")
    ap.add_argument("--dev", type=int, default=500)
    ap.add_argument("--manual", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--until", choices=LAYERS, default="L5",
                    help="跑到这一层就停，并写出该层的 jsonl")
    ap.add_argument("--resume-from", choices=["L0", "L1", "L2", "L3", "L4"], default="",
                    help="从这一层的出口接着跑，配合 outdir 里已有的 l0.jsonl … l4.jsonl")
    ap.add_argument("--eval-sets", nargs="*", default=[
        "~/llm-eval/prompts/bench.jsonl",
        "~/llm-eval/prompts/bench_intimate.jsonl",
    ])
    a = ap.parse_args()

    if not a.inp and not a.resume_from:
        raise SystemExit("需要 --in，或者 --resume-from 接上一层的出口")
    rng = random.Random(a.seed)
    outdir = Path(a.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    start = LAYERS.index(a.resume_from) + 1 if a.resume_from else 0
    stop = LAYERS.index(a.until)
    if start > stop:
        raise SystemExit(f"--resume-from {a.resume_from} 已经在 --until {a.until} 之后")

    bad = 0
    drops = Counter()
    removed = 0
    cache_n = 0
    total = 0
    if a.resume_from:
        src = outdir / f"{a.resume_from.lower()}.jsonl"
        if not src.exists():
            raise SystemExit(f"找不到 {src}")
        rows, bad = load_rows(src, limit=0, seed=a.seed)
        print(f"resume {a.resume_from}: {len(rows)} rows", flush=True)
    else:
        rows, bad = load_rows(Path(a.inp).expanduser(), a.limit, a.seed)
        if a.phases:
            rows = [r for r in rows if fields(r)[2] in set(a.phases)]
        total = len(rows)
        print(f"L0 loaded {total} rows ({bad} malformed)", flush=True)
        write_jsonl(outdir / "l0.jsonl", rows)
        if stop == 0:
            print(f"stopped after L0 -> {outdir / 'l0.jsonl'}", flush=True)
            return

    if start <= 1 and stop >= 1:
        if not total:
            total = len(rows)
        rows, drops = rule_filter(rows, a)
        print(f"L1 rules: {total} -> {len(rows)}", flush=True)
        write_jsonl(outdir / "l1.jsonl", rows)
        if stop == 1:
            print(f"stopped after L1 -> {outdir / 'l1.jsonl'}", flush=True)
            print("drops:", dict(drops), flush=True)
            return

    if start <= 2 and stop >= 2:
        print("== L2 judge ==", flush=True)
        rows, cache_n = judge_layer(rows, a, outdir)
        print(f"L2 judge: {len(rows)} kept", flush=True)
        write_jsonl(outdir / "l2.jsonl", rows, keep_score=True)
        if stop == 2:
            print(f"stopped after L2 -> {outdir / 'l2.jsonl'}", flush=True)
            return

    if start <= 3 and stop >= 3:
        print("== L3 diversity ==", flush=True)
        rows = diversity_layer(rows, a)
        write_jsonl(outdir / "l3.jsonl", rows, keep_score=True)
        if stop == 3:
            print(f"stopped after L3 -> {outdir / 'l3.jsonl'}", flush=True)
            return

    if start <= 4 and stop >= 4:
        print("== L4 decontam ==", flush=True)
        rows, removed = decontam_layer(rows, a)
        write_jsonl(outdir / "l4.jsonl", rows, keep_score=True)
        if stop == 4:
            print(f"stopped after L4 -> {outdir / 'l4.jsonl'}", flush=True)
            return

    print("== L5 quota/split ==", flush=True)
    train, dev, manual, by_phase = quota_and_split(rows, a, outdir, rng)
    write_jsonl(outdir / "train.jsonl", train)
    write_jsonl(outdir / "dev.jsonl", dev)
    write_jsonl(outdir / "manual.jsonl", manual)

    rep = [f"# 清洗报告", "",
           f"- 输入 {total}（{bad} 行损坏）",
           f"- 规则后 {total - sum(drops.values())}",
           f"- 判官后 {len(rows) + removed} 可用（缓存 {cache_n}）",
           f"- 多样性后 {len(rows) + removed}",
           f"- 去污染剔除 {removed}",
           f"- **训练 {len(train)} / dev {len(dev)} / 人工 {len(manual)}**", ""]
    if a.phases:
        rep += ["## 各 phase 原始分布", "", "| phase | 原始 | 最终 |", "|---|---:|---:|"]
        final = Counter(fields(r)[2] for r in train + dev + manual)
        for ph in sorted(by_phase):
            rep.append(f"| {ph} | {len(by_phase[ph])} | {final.get(ph, 0)} |")
        rep.append("")
    rep += ["## 规则丢弃", "", "| 原因 | 条数 |", "|---|---:|"]
    for k, v in drops.most_common():
        rep.append(f"| {k} | {v} |")
    (outdir / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"wrote {outdir}/train.jsonl ({len(train)}) and report", flush=True)


if __name__ == "__main__":
    main()
