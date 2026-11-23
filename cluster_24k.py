#!/usr/bin/env python3
"""Cluster the 24k SFT set by user message; cross-tab against meta.scenario."""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "chat-llm-gf/training/sft/en_train2.jsonl"))
    ap.add_argument("--out", default=str(Path.home() / "nayeli-work/clusters"))
    ap.add_argument("--k", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    DATA, OUT, K = Path(a.data).expanduser(), Path(a.out).expanduser(), a.k
    rows = []
    with open(DATA, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                msgs = r["messages"]
                user = next((m["content"] for m in msgs if m["role"] == "user"), "")
                reply = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                rows.append({"user": user.strip(), "reply": reply.strip(),
                             "scenario": (r.get("meta") or {}).get("scenario", "?")})
    if a.limit:
        rows = rows[:a.limit]
    print("rows", len(rows), flush=True)

    from transformers import AutoModel, AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval()

    embs = np.zeros((len(rows), 384), dtype=np.float32)
    B = 256
    with torch.inference_mode():
        for i in range(0, len(rows), B):
            batch = [r["user"] for r in rows[i:i + B]]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            embs[i:i + len(batch)] = emb.numpy()
            if i % (B * 20) == 0:
                print("embed", i, flush=True)

    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    km = KMeans(n_clusters=K, n_init=4, random_state=0).fit(embs)
    labels = km.labels_

    tf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3)
    X = tf.fit_transform([r["user"] for r in rows])
    terms = np.array(tf.get_feature_names_out())
    cent = np.asarray(X.mean(axis=0)).ravel()

    OUT.mkdir(parents=True, exist_ok=True)
    clusters = []
    for c in range(K):
        idx = np.where(labels == c)[0]
        if not len(idx):
            continue
        sub = X[idx]
        mean = np.asarray(sub.mean(axis=0)).ravel()
        top = terms[np.argsort(-(mean - cent))[:8]]
        scen = Counter(rows[i]["scenario"] for i in idx)
        samples = [rows[i] for i in idx[:: max(1, len(idx) // 6)][:6]]
        clusters.append({"id": int(c), "n": int(len(idx)),
                         "share": round(100 * len(idx) / len(rows), 1),
                         "top_terms": list(top),
                         "scenarios": scen.most_common(5),
                         "samples": samples})
    clusters.sort(key=lambda x: -x["n"])

    with open(OUT / "clusters.jsonl", "w", encoding="utf-8") as fh:
        for c in clusters:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    scen_counts = Counter(r["scenario"] for r in rows)
    md = ["# 24k 数据集话题聚类", "",
          f"- 数据：`{DATA}`（{len(rows)} 条）",
          f"- 方法：bge-small-en-v1.5 句向量 + KMeans(k={K})；用 TF-IDF 提取每簇关键词",
          "", "## 一、官方场景标签分布", "", "| 场景 | 条数 | 占比 |", "|---|---:|---:|"]
    for s, n in scen_counts.most_common():
        md.append(f"| {s} | {n} | {100*n/len(rows):.1f}% |")

    md += ["", "## 二、无监督聚类结果", ""]
    for c in clusters:
        md += [f"### 簇 {c['id']} · {c['n']} 条（{c['share']}%）", "",
               f"**关键词：** {', '.join(c['top_terms'])}", "",
               f"**对应场景：** {', '.join(f'{s}({n})' for s, n in c['scenarios'])}", ""]
        for s in c["samples"]:
            md.append(f"- 他：{s['user']}")
            md.append(f"  她：{s['reply'][:120]}")
        md.append("")

    (OUT / "clusters.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT / "clusters.md", flush=True)

if __name__ == "__main__":
    main()
