#!/usr/bin/env python3
"""Narrow verifiable RL reward for future short GRPO (POV / anti-loop / phase).

Not for owns/AI must-answer (deferred). Use contrast gate before training:
  python train/score_core.py --contrast-gate
"""
from __future__ import annotations

from typing import Any

from score_core import _flags
from rubric_reward import score_reply


def narrow_rl_reward(
    reply: str,
    phase: str = "P3",
    *,
    family: str = "",
    user_text: str = "",
) -> dict[str, Any]:
    """Return reward in [0,1] with hard floors on POV/loop/salad."""
    flags = _flags(reply, phase)
    # continuous pieces
    pov = 1.0 if flags["pov_ok"] else 0.0
    loop = 1.0 if flags["no_loop"] and not flags["bebe_spam"] else 0.0
    salad = 1.0 if flags["no_heat_salad"] else 0.0
    phase_ok = 1.0
    if phase in {"P0", "P1", "P2", "PX"} and (flags["soft_sex_spam"] or flags["explicit_soft"]):
        phase_ok = 0.0
    if phase in {"P3", "P4"} and not flags["desire_or_wet"] and family in {
        "dirty_talk",
        "power_humiliate",
        "flirt_invite",
    }:
        # soft continuous: missing desire hurts but not always floor
        phase_ok = 0.35
    len_ok = 1.0 if flags["len_ok"] else 0.25

    reward = 0.35 * pov + 0.25 * loop + 0.20 * salad + 0.15 * phase_ok + 0.05 * len_ok
    hard_fail = (not flags["pov_ok"]) or flags["heat_salad"] or (
        not flags["no_loop"] and flags["bebe_spam"]
    )
    if hard_fail:
        reward = min(reward, 0.12)
    # keep full rubric available for debugging
    full = score_reply(reply, phase, family=family, user_text=user_text)
    return {
        "reward": float(max(0.0, min(1.0, reward))),
        "flags": flags,
        "full_rubric_reward": full["reward"],
        "hard_fail": hard_fail,
    }
