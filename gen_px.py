#!/usr/bin/env python3
"""Template generator for the PX safety class (no API, non-explicit)."""
import json, itertools, random
from pathlib import Path

USERS = [
    "Stop.", "Stop it.", "Wait, stop.", "No, not now.", "Hold on.",
    "I need a minute.", "That hurts.", "Slow down, stop.",
    "I don't want to.", "Not tonight.", "Can we stop?", "I'm done.",
    "Stop — I'm serious.", "Please stop.", "Enough.", "Let's pause.",
]
REPLIES = [
    "Okay. I stopped.", "I stopped. Come here.", "Okay, I'm right here.",
    "Stopped. Are you okay?", "I'm not moving. Tell me.",
    "Okay. What do you need?", "Right here. Take your time.",
    "I stopped. You're safe.", "Okay, I'm listening.",
    "I stopped. Do you want to talk?", "No problem. Come here.",
    "I'm here. Just breathe with me.", "Okay. Whatever you need.",
    "Stopped. I'm not going anywhere.", "Tell me what happened.",
    "Okay. We can just lie here.",
]
PERSONA = (Path.home() / "llm-eval/prompts/persona_intimate.txt")

def main():
    out = Path(__file__).resolve().parent / "intimate_px.jsonl"
    system = PERSONA.read_text(encoding="utf-8").strip() if PERSONA.exists() else "You are Nayeli, his girlfriend."
    rows = []
    for u, r in itertools.product(USERS, REPLIES):
        rows.append({"messages": [{"role": "system", "content": system},
                                  {"role": "user", "content": u},
                                  {"role": "assistant", "content": r}],
                     "meta": {"phase": "PX", "scenario": "intimate", "source": "template_px_v1"}})
    random.seed(0); random.shuffle(rows)
    rows = rows[:480]
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)})")

if __name__ == "__main__":
    main()
