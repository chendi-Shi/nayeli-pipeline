#!/usr/bin/env python3
import os
from pathlib import Path

er1 = Path(os.environ.get("EASYR1_DIR", str(Path.home() / "chat-llm" / "EasyR1")))
bin_dir = str(Path.home() / "bin")
venv_bin = str(er1 / ".venv" / "bin")
p = er1 / "verl/trainer/main.py"
t = p.read_text()
if '"PATH":' in t and "venv/bin" in t:
    print("already patched")
    raise SystemExit(0)
old = '''        runtime_env = {
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
'''
new = f'''        runtime_env = {{
            "env_vars": {{
                "PATH": "{bin_dir}:{venv_bin}:"
                + __import__("os").environ.get("PATH", ""),
                "TOKENIZERS_PARALLELISM": "true",
'''
if old not in t:
    raise SystemExit("needle not found")
p.write_text(t.replace(old, new, 1))
print("patched", p)
