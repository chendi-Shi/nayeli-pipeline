# EasyR1 batch reward wrapping Nayeli narrow_rl (DAPO-compatible).
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Metadata consumed by EasyR1 reward loader
REWARD_NAME = "nayeli_narrow"
REWARD_TYPE = "batch"

_WORK = Path(__file__).resolve().parent
if str(_WORK) not in sys.path:
    sys.path.insert(0, str(_WORK))

from reward_narrow_rl import narrow_rl_reward  # noqa: E402


def _meta(ground_truth: str) -> dict[str, str]:
    raw = (ground_truth or "").strip()
    if not raw:
        return {"phase": "P3", "family": "", "user": "", "user_name": ""}
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return {
                "phase": str(obj.get("phase") or "P3"),
                "family": str(obj.get("family") or ""),
                "user": str(obj.get("user") or ""),
                "user_name": str(obj.get("user_name") or ""),
            }
    except Exception:
        pass
    return {"phase": "P3", "family": "", "user": raw, "user_name": ""}


def compute_score(reward_inputs: list[dict[str, Any]]) -> list[dict[str, float]]:
    scores: list[dict[str, float]] = []
    for inp in reward_inputs:
        meta = _meta(str(inp.get("ground_truth") or ""))
        out = narrow_rl_reward(
            str(inp.get("response") or ""),
            meta["phase"],
            family=meta["family"],
            user_text=meta["user"],
            user_name=meta["user_name"],
        )
        r = float(out["reward"])
        scores.append(
            {
                "overall": r,
                # DAPO online filtering uses accuracy_normalized in paper recipe
                "accuracy": r,
                "accuracy_normalized": r,
            }
        )
    return scores
