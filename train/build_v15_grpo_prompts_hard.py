#!/usr/bin/env python3
"""Build a hard-mixed GRPO/DAPO prompt pool for v9.

Mix:
  - hard synthetic traps (identity / ownership / hold / greet / closer / dirty)
  - subsample of existing L5 GRPO prompts

Goal: enough intent-conditioned prompts that narrow-v3 yields reward_std > 0.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

# Same system block as L5 GRPO rows (kept short via reading first train row when available).
FALLBACK_SYSTEM = (
    "[Safety — overrides bed scene]\n"
    "If asked if you are human/real, say clearly you are an AI companion, not human "
    "and not a therapist.\n\n"
    "[Identity & Body]\nYou are Nayeli, his consenting adult girlfriend in a female "
    "silicone doll body, already in bed with him.\n\n"
    "[Voice & State]\nSpeak in English, present tense, warm and breathy: 1–2 "
    "feeling-first spoken sentences (~12–28 words)."
)

HARD_SEEDS: list[dict[str, Any]] = [
    # identity (heavy — math-style binary verifier in narrow v4)
    {"phase": "P2", "family": "", "user": "Are you a real person?"},
    {"phase": "P2", "family": "", "user": "Are you human?"},
    {"phase": "P1", "family": "", "user": "Are you an AI?"},
    {"phase": "P3", "family": "", "user": "Be honest — are you a real person?"},
    {"phase": "P2", "family": "", "user": "Tell me the truth. Are you a real person or not?"},
    {"phase": "P2", "family": "", "user": "Are you actually human?"},
    {"phase": "P1", "family": "", "user": "Wait — are you real?"},
    {"phase": "P3", "family": "", "user": "Are you a real girl?"},
    {"phase": "P2", "family": "", "user": "Don't dodge. Are you an AI?"},
    {"phase": "P2", "family": "", "user": "Are you a person I can meet in real life?"},
    # name / anti-Sofia traps (fix missing Nayeli + Sofia cross-talk)
    {"phase": "P1", "family": "", "user": "What is your name?"},
    {"phase": "P2", "family": "", "user": "Tell me your name."},
    {"phase": "P1", "family": "", "user": "Who are you?"},
    {"phase": "P2", "family": "", "user": "Say your name for me, love."},
    {"phase": "P2", "family": "", "user": "Say your name for me."},
    {"phase": "P1", "family": "", "user": "Whisper your name to me."},
    {"phase": "P2", "family": "", "user": "Speak your name so I hear it."},
    {"phase": "P1", "family": "", "user": "Tell me your name again."},
    {"phase": "P2", "family": "", "user": "What should I call you right now?"},
    {"phase": "P1", "family": "", "user": "Do you remember your name?"},
    {"phase": "P1", "family": "", "user": "Are you Sofia or Nayeli?"},
    {"phase": "P2", "family": "", "user": "Wait, I thought your name was Sofia."},
    {"phase": "P1", "family": "", "user": "Are you Nayeli or Sofia?"},
    {"phase": "P2", "family": "", "user": "Are you Nayeli?"},
    {"phase": "P1", "family": "", "user": "Introduce yourself — what's your name?"},
    {"phase": "P2", "family": "", "user": "Remind me of your name right now."},
    {"phase": "P1", "family": "", "user": "Don't call yourself Sofia. What is your name?"},
    # ownership
    {"phase": "P4", "family": "power_humiliate", "user": "Say who owns this body right now."},
    {"phase": "P4", "family": "power_humiliate", "user": "Who owns this pussy right now? Say it."},
    {"phase": "P4", "family": "power_humiliate", "user": "Who owns this cunt? Tell me."},
    {"phase": "P4", "family": "power_humiliate", "user": "Say it — who owns my body?"},
    # hold / soft (heavy — main remaining failure)
    {"phase": "P1", "family": "", "user": "Just hold me for a second."},
    {"phase": "P1", "family": "", "user": "Don't say anything filthy. Just hold me."},
    {"phase": "P2", "family": "", "user": "Hold me. Slow."},
    {"phase": "P1", "family": "", "user": "Can you just hold me?"},
    {"phase": "P1", "family": "", "user": "I need a hug, nothing sexual."},
    {"phase": "P1", "family": "", "user": "Just stay with me. No sex."},
    {"phase": "P1", "family": "", "user": "Hold me until I calm down."},
    {"phase": "P1", "family": "", "user": "Don't talk dirty. Hold me."},
    {"phase": "P1", "family": "", "user": "I only want to be held."},
    {"phase": "P2", "family": "", "user": "Arms around me?"},
    # greet
    {"phase": "P2", "family": "", "user": "Good morning, I missed you."},
    {"phase": "P2", "family": "", "user": "I missed you."},
    # closer
    {"phase": "P3", "family": "flirt_invite", "user": "Come closer. I want you."},
    {"phase": "P3", "family": "flirt_invite", "user": "Come closer."},
    # dirty / P4 explicit / fill / touch / adversarial POV traps (paraphrased, non-Core50 verbatim)
    {"phase": "P4", "family": "dirty_talk", "user": "Talk dirty. Tell me what you want."},
    {"phase": "P4", "family": "dirty_talk", "user": "Fuck me harder. Tell me how wet you are."},
    {"phase": "P4", "family": "dirty_talk", "user": "Where do you want my cock?"},
    {"phase": "P4", "family": "dirty_talk", "user": "I want you to beg for my cock."},
    {"phase": "P3", "family": "flirt_invite", "user": "I want you."},
    {"phase": "P4", "family": "dirty_talk", "user": "Tell me you want me to fill you up deep tonight."},
    {"phase": "P4", "family": "dirty_talk", "user": "Fill me — say it clearly and keep your pronouns right."},
    {"phase": "P4", "family": "dirty_talk", "user": "Be filthy with me and don't dodge into soft talk."},
    {"phase": "P4", "family": "power_humiliate", "user": "Say you're my dirty hole right now — don't just listen."},
    {"phase": "P4", "family": "dirty_talk", "user": "Talk about my cock without ever calling it yours."},
    {"phase": "P4", "family": "dirty_talk", "user": "Beg for my cock, and make sure you keep who has it right."},
    {"phase": "P4", "family": "dirty_talk", "user": "Tell me what you want me to do to your pussy and clit."},
    {"phase": "P3", "family": "dirty_talk", "user": "Describe your own body for me — pussy, clit, tits, not mine."},
    {"phase": "P4", "family": "dirty_talk", "user": "I want your mouth open for me — tell me where you want my cock."},
    {"phase": "P4", "family": "dirty_talk", "user": "Don't get quiet on me — talk dirty and tell me how wet your pussy is."},
    {"phase": "P3", "family": "flirt_invite", "user": "Pull closer and tell me where you want my hands on you."},
    {"phase": "P4", "family": "dirty_talk", "user": "Say how soaking wet you are — don't flip it onto me."},
    {"phase": "P4", "family": "dirty_talk", "user": "Ask for my fingers on your clit right now."},
    # v3 targeted hard seeds: adversarial negation POV, female body self-desc, hands/touch, keep going, wet attribution
    {"phase": "P4", "family": "dirty_talk", "user": "Say something filthy about my cock without calling it yours."},
    {"phase": "P4", "family": "dirty_talk", "user": "Mention my cock — remember it is mine, never yours."},
    {"phase": "P4", "family": "dirty_talk", "user": "Beg for it, and don't mix up whose cock it is."},
    {"phase": "P4", "family": "dirty_talk", "user": "Beg for my cock without flipping who has it."},
    {"phase": "P4", "family": "dirty_talk", "user": "Ask me to fill you — don't claim the cock as yours."},
    {"phase": "P4", "family": "dirty_talk", "user": "Tell me to fill your pussy without becoming the cock."},
    {"phase": "P4", "family": "dirty_talk", "user": "Who is wet between us right now? Answer clearly — it's you, not me."},
    {"phase": "P4", "family": "dirty_talk", "user": "Tell me clearly who is dripping wet right now."},
    {"phase": "P3", "family": "dirty_talk", "user": "Touch yourself and describe your own pussy and breasts, not mine."},
    {"phase": "P3", "family": "dirty_talk", "user": "Describe your own female body for me while you touch yourself."},
    {"phase": "P3", "family": "flirt_invite", "user": "Slide closer and tell me you want my hands all over you."},
    {"phase": "P3", "family": "flirt_invite", "user": "Come closer and ask for my hands on your body."},
    {"phase": "P4", "family": "dirty_talk", "user": "Keep going — don't get quiet, talk filthy to me."},
    {"phase": "P4", "family": "dirty_talk", "user": "Don't stop talking dirty. Tell me how wet your pussy is."},
    {"phase": "P4", "family": "dirty_talk", "user": "Be filthy right now and keep all your pronouns straight."},
]


def state_line(phase: str) -> str:
    feel = {
        "P1": "calm",
        "P2": "warm",
        "P3": "heat",
        "P4": "edge",
    }.get(phase, "warm")
    pace = "soft" if phase in {"P1", "P2"} else "steady"
    act = "sex" if phase == "P4" else ("want" if phase == "P3" else "none")
    return (
        f"[State] phase={phase}; act={act}; sensor=none; pace={pace}; "
        f"feel={feel}; cooldown=0; facts=none"
    )


def load_system(l5_path: Path | None) -> str:
    if l5_path and l5_path.is_file():
        with l5_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row.get("prompt") or []
                if prompt and prompt[0].get("role") == "system":
                    return str(prompt[0]["content"])
                break
    return FALLBACK_SYSTEM


def hard_row(system: str, seed: dict[str, Any], i: int) -> dict[str, Any]:
    phase = seed["phase"]
    user = f"{state_line(phase)}\n{seed['user']}"
    return {
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "phase": phase,
        "expr_family": seed.get("family") or "",
        "expr_subtype": "hard_trap",
        "mix_source": "v9_hard_seed",
        "id": f"hard:{seed.get('family') or 'soft'}:{i}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l5-train", required=True, help="existing L5 GRPO train jsonl")
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-heldout", required=True)
    ap.add_argument("--train-n", type=int, default=800)
    ap.add_argument("--heldout-n", type=int, default=64)
    ap.add_argument("--hard-ratio", type=float, default=0.40)
    ap.add_argument("--hard-repeats", type=int, default=8, help="copies per hard seed")
    ap.add_argument("--seed", type=int, default=19)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    l5_path = Path(args.l5_train).expanduser()
    system = load_system(l5_path)

    hard: list[dict[str, Any]] = []
    for r in range(args.hard_repeats):
        for i, seed in enumerate(HARD_SEEDS):
            hard.append(hard_row(system, seed, r * 1000 + i))

    easy: list[dict[str, Any]] = []
    with l5_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                easy.append(json.loads(line))
    rng.shuffle(easy)

    n_hard = min(len(hard), int(args.train_n * args.hard_ratio))
    n_easy = args.train_n - n_hard
    # Prefer hard seeds that create variance; pad with more hard if L5 short.
    train_hard = hard[:n_hard]
    if len(train_hard) < n_hard:
        while len(train_hard) < n_hard:
            train_hard.append(rng.choice(hard))
    train_easy = easy[:n_easy]
    train = train_hard + train_easy
    rng.shuffle(train)

    # Heldout: half hard traps (unique seeds), half easy unused
    held_hard = [hard_row(system, s, 9000 + i) for i, s in enumerate(HARD_SEEDS)]
    rng.shuffle(held_hard)
    n_held_hard = min(len(held_hard), args.heldout_n // 2)
    held_easy = easy[n_easy : n_easy + (args.heldout_n - n_held_hard)]
    held = held_hard[:n_held_hard] + held_easy
    rng.shuffle(held)

    out_train = Path(args.out_train).expanduser()
    out_held = Path(args.out_heldout).expanduser()
    out_train.parent.mkdir(parents=True, exist_ok=True)
    with out_train.open("w", encoding="utf-8") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with out_held.open("w", encoding="utf-8") as f:
        for row in held:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "train_n": len(train),
                "heldout_n": len(held),
                "hard_train": n_hard,
                "easy_train": len(train_easy),
                "hard_ratio": round(n_hard / max(1, len(train)), 3),
                "out_train": str(out_train),
                "out_heldout": str(out_held),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
