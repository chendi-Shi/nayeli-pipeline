#!/usr/bin/env python3
import os
from pathlib import Path

p = Path(os.environ.get("EASYR1_DIR", str(Path.home() / "chat-llm" / "EasyR1"))) / "verl/trainer/config.py"
t = p.read_text()
old = 'logger: Tuple[str] = ("console", "wandb")'
new = 'logger: Tuple[str, ...] = ("console", "file")'
if old not in t and "Tuple[str, ...]" in t:
    print("already patched")
elif old not in t:
    raise SystemExit(f"target missing: {old!r}")
else:
    p.write_text(t.replace(old, new, 1))
    print("patched", p)
