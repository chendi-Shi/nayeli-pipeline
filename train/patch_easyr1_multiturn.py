#!/usr/bin/env python3
"""Idempotently patch EasyR1/verl/utils/dataset.py to support optional JSON 'history' turns."""
from __future__ import annotations

import sys
from pathlib import Path

TARGET = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/bysx/chat-llm/EasyR1/verl/utils/dataset.py")
src = TARGET.read_text(encoding="utf-8")

MARKER = "# nayeli-multiturn-history"
if MARKER in src:
    print("Already patched:", TARGET)
    sys.exit(0)

if "import json\n" not in src:
    src = src.replace("import os\n", "import json\nimport os\n", 1)

OLD = """        else:
            messages = []
            system_str = example.get("system")
            if system_str:
                messages.append({"role": "system", "content": str(system_str)})
            messages.append({"role": "user", "content": prompt_str})
            return messages"""

NEW = """        else:
            messages = []
            system_str = example.get("system")
            if system_str:
                messages.append({"role": "system", "content": str(system_str)})
            history_raw = example.get("history")  # nayeli-multiturn-history
            if history_raw:
                turns = json.loads(history_raw) if isinstance(history_raw, str) else history_raw
                for t in turns:
                    if isinstance(t, dict) and t.get("role") and t.get("content"):
                        messages.append({"role": str(t["role"]), "content": str(t["content"])})
            messages.append({"role": "user", "content": prompt_str})
            return messages"""

assert OLD in src, "Expected _build_messages block not found in dataset.py"
src = src.replace(OLD, NEW, 1)
TARGET.write_text(src, encoding="utf-8")
print("Patched multi-turn history support in:", TARGET)
