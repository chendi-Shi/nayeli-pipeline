#!/usr/bin/env python3
"""Curate the SFT set from judge scores: top score, opener cap, question cap, dedupe."""
import argparse, collections, json, re

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=15000)
    ap.add_argument("--opener-cap", type=float, default=0.05)
    ap.add_argument("--question-cap", type=float, default=0.20)
    ap.add_argument("--max-words", type=int, default=30)
    a = ap.parse_args()

    rows = []
    with open(a.scores, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print("scored", len(rows))
    rows.sort(key=lambda r: -r["score"])

    cap = max(20, int(a.target * a.opener_cap))
    openers, qn, qc = collections.Counter(), collections.Counter(), collections.Counter()
    seen, out = set(), []
    for r in rows:
        user, reply = r["user"].strip(), r["reply"].strip()
        if not user or not reply or len(reply.split()) > a.max_words:
            continue
        opener = " ".join(reply.lower().split()[:2])
        if openers[opener] >= cap:
            continue
        scen = (r.get("meta") or {}).get("scenario", "?")
        is_q = reply.endswith("?")
        if is_q and qn[scen] >= 5 and qc[scen] / qn[scen] >= a.question_cap:
            continue
        key = (user.lower(), reply.lower())
        if key in seen:
            continue
        seen.add(key)
        openers[opener] += 1
        qn[scen] += 1
        qc[scen] += int(is_q)
        out.append({"messages": [{"role": "system", "content": r["system"]},
                                 {"role": "user", "content": user},
                                 {"role": "assistant", "content": reply}]})
        if len(out) >= a.target:
            break

    with open(a.out, "w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = len(out)
    q = sum(1 for r in out if r["messages"][2]["content"].strip().endswith("?"))
    words = [len(r["messages"][2]["content"].split()) for r in out]
    print(f"selected {n} rows -> {a.out}")
    print(f"question-rate {100*q/max(1,n):.1f}%  avg-words {sum(words)/max(1,n):.1f}  "
          f"openers {len(openers)}  top5 {openers.most_common(5)}")

if __name__ == "__main__":
    main()
