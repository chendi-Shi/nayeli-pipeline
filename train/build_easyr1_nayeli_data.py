#!/usr/bin/env python3
"""Convert GRPO prompt jsonl → EasyR1 local jsonl (problem/answer/system)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--out-train", type=Path, required=True)
    ap.add_argument("--out-val", type=Path, required=True)
    ap.add_argument("--train-n", type=int, default=5000)
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=33)
    args = ap.parse_args()

    rows: list[dict] = []
    with args.in_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            prompt = obj.get("prompt") or []
            system = ""
            user = ""
            for m in prompt:
                if m.get("role") == "system" and not system:
                    system = str(m.get("content") or "")
                elif m.get("role") == "user":
                    user = str(m.get("content") or "")
            if not user:
                continue
            # Prefer last non-state line as verifier user text
            user_plain = user
            for part in reversed(user.split("\n")):
                p = part.strip()
                if p and not p.startswith("[State]"):
                    user_plain = p
                    break
            rows.append(
                {
                    "problem": user,
                    "answer": json.dumps(
                        {
                            "phase": obj.get("phase") or "P3",
                            "family": obj.get("expr_family") or "",
                            "user": user_plain,
                        },
                        ensure_ascii=False,
                    ),
                    "system": system,
                }
            )

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    val = rows[: args.val_n]
    rest = rows[args.val_n :]
    if args.train_n <= 0:
        train = rest
    else:
        train = rest[: args.train_n]
        if len(train) < args.train_n:
            # wrap if source shorter
            while len(train) < args.train_n and rows:
                train.append(rng.choice(rows))

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    with args.out_train.open("w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with args.out_val.open("w", encoding="utf-8") as f:
        for r in val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"train": len(train), "val": len(val), "source": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
