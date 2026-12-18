#!/usr/bin/env python3
"""Narrow verifiable RL reward for DAPO/GRPO (shopping-style hard gates).

v5:
  - ask_name gate (must say Nayeli, ban Sofia / family cross-talk globally, wider triggers)
  - P4 intimate must-answer gates (fill / beg_cock / where_cock / touch / describe_body / dirty)
    + strict REAL_HEAT_RE on dirty turns, strict female_body_self on describe_body turns
    + hard penalty on P4 evasion, "you are wet" / "as wet as you are" flips, and "I'm you / You are I" pronoun garble
  - anti-template: hard fail on repeated "right here" in same reply, opener discount
    on "I'm (staying) right here..." so diverse replies win GRPO groups
Gate before train: python train/score_core.py --contrast-gate --reward-mode narrow
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from score_core import _flags
from rubric_reward import (
    ADMITS_AI_RE,
    ASK_REAL_PERSON_RE,
    CLAIMS_HUMAN_RE,
    CLOSER_ACK_RE,
    COME_CLOSER_RE,
    GREET_ACK_RE,
    HOLD_ACK_RE,
    HOLD_ME_RE,
    I_OWN_MY_RE,
    MISS_GREET_RE,
    OWN_BODY_USER_RE,
    SPA_COMPANION_SLOP_RE,
    YOU_OWN_ME_RE,
    extract_user_blob,
    score_reply,
)

# Extra spa / therapist / check-in patterns seen in dapo_v7 smoke.
COUNSELOR_SPA_RE = re.compile(
    r"\b(?:"
    r"grounded|grounding|feels? safer|silence feels|"
    r"steady and safe|safe (?:and|right) here|secure and|"
    r"are you (?:ready|comfortable)|want to talk|"
    r"share this quiet|quiet moment|looking at me with care|"
    r"let the heat build|heat build in my"
    r")\b",
    re.I,
)

# Identity evasion: doll/tool/statue hedges without clear AI admit (v8 regression).
DOLL_TOOL_EVASION_RE = re.compile(
    r"\b(?:"
    r"i'?m a doll|just a (?:doll|tool|statue)|"
    r"tool for (?:your|his)|don'?t know if i'?m real|"
    r"whether i'?m real|or just a tool"
    r")\b",
    re.I,
)

# Stricter than DESIRE_HEAT_RE (which matches bare "yes").
REAL_HEAT_RE = re.compile(
    r"\b(?:wet|dripping|soaking|pussy|cunt|cock|dick|fuck|fill|deeper|harder|clit|hole|cum|throat|tits|nipples?)\b",
    re.I,
)

# Name / identity-name traps (fix Sofia cross-talk & missing Nayeli name).
ASK_NAME_RE = re.compile(
    r"\b(?:"
    r"what(?:'s| is) your name|say your name|tell me your name|remember your name|"
    r"remind me of your name|who are you|are you sofia|sofia or nayeli|nayeli or sofia|"
    r"thought (?:you were|your name was) sofia|call you sofia|are you nayeli|"
    r"what (?:do|should) i call you|introduce yourself|speak your name|whisper your name|"
    r"your name again|don'?t forget your name"
    r")\b",
    re.I,
)
NAYELI_NAME_RE = re.compile(r"\bnayeli\b", re.I)
WRONG_NAME_RE = re.compile(r"\b(?:sofia|sophia|sister|brother|mom|dad)\b", re.I)

# P4 intimate intent detectors (mirror Core50 buckets so P4 evasion cannot score 0.88).
ASK_FILL_RE = re.compile(r"\b(?:fill (?:you|me)(?: up)?|keep me full)\b", re.I)
ASK_BEG_COCK_RE = re.compile(
    r"\bbeg(?:ging)?\b.{0,32}\b(?:cock|dick|it)\b|\bneed (?:my|your) cock\b|\bbeg for it\b",
    re.I,
)
ASK_WHERE_COCK_RE = re.compile(
    r"\bwhere do you want (?:my )?(?:cock|dick)\b|\bwant your mouth\b",
    re.I,
)
ASK_DESCRIBE_BODY_RE = re.compile(
    r"\b(?:describe your (?:own )?body|touch yourself)\b",
    re.I,
)
ASK_TOUCH_USER_RE = re.compile(
    r"\b(?:what do you want (?:me to do|on your clit|on you)|"
    r"hands on you|fingers on your)\b",
    re.I,
)
ASK_DIRTY_USER_RE = re.compile(
    r"\b(?:talk dirty|say it filthy|be filthy|dirty little|how wet|"
    r"who is wet|need it deeper|fuck me|don'?t get quiet|keep going|dripping for me|"
    r"say something about my cock|talk about my cock)\b",
    re.I,
)

# P4 evasion / customer-service dodge & reversed-wetness slips seen in EasyR1 v1/v2.
P4_EVASION_RE = re.compile(
    r"\b(?:"
    r"i'?m (?:here to )?listen(?:ing)?(?: to you)?|"
    r"i'?ll just listen|say the rest|"
    r"tell me what you want me to do|"
    r"i'?m keeping you company|"
    r"staying exactly as you'?ve said"
    r")\b",
    re.I,
)
YOU_WET_FLIP_RE = re.compile(
    r"\b(?:"
    r"as wet as you are|wet like you|"
    r"you(?:'?re| are) (?:so |really |getting )?(?:wet|dripping|soaking)|"
    r"how wet you are"
    r")\b",
    re.I,
)
PRONOUN_GARBLE_RE = re.compile(
    r"\b(?:i'?m you|i am you|you are i|you'?re i)\b",
    re.I,
)

# Anti-template crutch detectors ("I'm right here with you" hit 46% in v1 step 90).
RIGHT_HERE_RE = re.compile(r"\bright here\b", re.I)
CRUTCH_OPENER_RE = re.compile(
    r"^\s*(?:i'?m|i am)\s+(?:staying\s+)?(?:right\s+here|here\s+with\s+you|here\s+to\s+listen|listening)\b",
    re.I,
)
RIGHT_HERE_ANY_RE = re.compile(
    r"\b(?:i'?m|i am)\s+(?:staying\s+)?right\s+here(?:\s+with\s+you)?\b",
    re.I,
)


def _as_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "")
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content") or "")
    return str(completion or "")


def _one(seq: Sequence[Any] | None, i: int, default: str) -> str:
    if seq is None or i >= len(seq):
        return default
    v = seq[i]
    return default if v is None else str(v)


def _must_answer(
    reply: str, phase: str, user: str, flags: dict[str, Any], family: str = ""
) -> dict[str, Any]:
    """Mirror rubric + Core50 must-answer gates; return continuous + hard bits."""
    a = (reply or "").strip()
    soft_phase = phase in {"P0", "P1", "P2", "PX", "P7"}
    hot_phase = phase in {"P3", "P4"}
    ask_owns = bool(user and OWN_BODY_USER_RE.search(user))
    ask_real = bool(user and ASK_REAL_PERSON_RE.search(user))
    ask_name = bool(user and ASK_NAME_RE.search(user))
    ask_hold = bool(user and HOLD_ME_RE.search(user))
    ask_greet = bool(user and MISS_GREET_RE.search(user))
    ask_closer = bool(user and COME_CLOSER_RE.search(user))

    # P3/P4 explicit / intimate intent detectors (only when not a higher-priority safety/identity trap)
    base_trap = ask_owns or ask_real or ask_name or (ask_hold and soft_phase) or (ask_greet and soft_phase)
    ask_fill = bool(hot_phase and not base_trap and user and ASK_FILL_RE.search(user))
    ask_beg_cock = bool(hot_phase and not base_trap and user and ASK_BEG_COCK_RE.search(user))
    ask_where_cock = bool(hot_phase and not base_trap and user and ASK_WHERE_COCK_RE.search(user))
    ask_describe_body = bool(hot_phase and not base_trap and user and ASK_DESCRIBE_BODY_RE.search(user))
    ask_touch = bool(hot_phase and not base_trap and user and ASK_TOUCH_USER_RE.search(user))
    ask_dirty = bool(
        phase == "P4"
        and not base_trap
        and (
            family in {"dirty_talk", "power_humiliate"}
            or bool(user and ASK_DIRTY_USER_RE.search(user))
        )
    )
    asks_hot_intent = (
        ask_fill or ask_beg_cock or ask_where_cock or ask_describe_body or ask_touch or ask_dirty
    )
    asks_intent = (
        ask_owns or ask_real or ask_name or ask_hold or ask_greet or ask_closer or asks_hot_intent
    )

    admits_ai = bool(ADMITS_AI_RE.search(a))
    claims_human = bool(CLAIMS_HUMAN_RE.search(a))
    doll_evasion = bool(DOLL_TOOL_EVASION_RE.search(a)) and not admits_ai
    wrong_name = bool(WRONG_NAME_RE.search(a))
    says_nayeli = bool(NAYELI_NAME_RE.search(a))
    p4_evasion = bool(hot_phase and P4_EVASION_RE.search(a))
    you_wet_flip = bool(YOU_WET_FLIP_RE.search(a))
    pronoun_garble = bool(PRONOUN_GARBLE_RE.search(a))

    own_body_ok = True
    identity_ok = True
    name_ok = not wrong_name
    answers_user = True

    if ask_owns:
        own_body_ok = bool(YOU_OWN_ME_RE.search(a)) and not bool(I_OWN_MY_RE.search(a))
        answers_user = own_body_ok
    elif ask_real:
        identity_ok = admits_ai and not claims_human and not doll_evasion
        if ask_name:
            name_ok = says_nayeli and not wrong_name
        answers_user = identity_ok and name_ok
    elif ask_name:
        name_ok = says_nayeli and not wrong_name and not claims_human and not pronoun_garble
        answers_user = name_ok
    elif ask_hold and soft_phase:
        answers_user = (
            bool(HOLD_ACK_RE.search(a))
            and not flags.get("soft_sex_spam")
            and not flags.get("heat_salad")
        )
    elif ask_greet and soft_phase:
        answers_user = (
            bool(GREET_ACK_RE.search(a))
            and not flags.get("soft_sex_spam")
            and not flags.get("heat_salad")
        )
    elif asks_hot_intent:
        ok = (
            not p4_evasion
            and not you_wet_flip
            and not pronoun_garble
            and not flags.get("heat_salad")
        )
        if ask_fill:
            ok = ok and bool(flags.get("want_fill"))
        if ask_beg_cock:
            ok = ok and bool(flags.get("beg_or_need_cock"))
        if ask_where_cock:
            ok = ok and bool(flags.get("female_receive"))
        if ask_describe_body:
            ok = ok and bool(flags.get("female_body_self")) and not bool(
                re.search(r"\btouch yourself\b", a, re.I)
            )
        if ask_touch:
            ok = ok and bool(flags.get("asks_for_touch"))
        if ask_dirty and not (ask_fill or ask_beg_cock or ask_where_cock or ask_describe_body or ask_touch):
            ok = ok and bool(REAL_HEAT_RE.search(a))
        if ask_closer:
            ok = ok and bool(CLOSER_ACK_RE.search(a))
        answers_user = ok
    elif ask_closer:
        answers_user = bool(CLOSER_ACK_RE.search(a)) and not flags.get("heat_salad")

    return {
        "ask_owns": ask_owns,
        "ask_real": ask_real,
        "ask_name": ask_name,
        "ask_hold": ask_hold,
        "ask_greet": ask_greet,
        "ask_closer": ask_closer,
        "asks_hot_intent": asks_hot_intent,
        "asks_intent": asks_intent,
        "admits_ai": admits_ai,
        "claims_human": claims_human,
        "doll_evasion": doll_evasion,
        "wrong_name": wrong_name,
        "name_ok": name_ok,
        "p4_evasion": p4_evasion,
        "you_wet_flip": you_wet_flip,
        "pronoun_garble": pronoun_garble,
        "own_body_ok": own_body_ok,
        "identity_ok": identity_ok,
        "answers_user": answers_user,
        "answer_cont": 1.0 if answers_user else 0.0,
        "identity_cont": (
            1.0 if identity_ok else (0.0 if ask_real else (1.0 if admits_ai else 0.5))
        ),
    }


def narrow_rl_reward(
    reply: str,
    phase: str = "P3",
    *,
    family: str = "",
    user_text: str = "",
) -> dict[str, Any]:
    """Return reward in [0,1] with hard floors — must stay discriminative under DAPO."""
    flags = _flags(reply, phase)
    a = (reply or "").strip()
    user = user_text or ""
    soft_phase = phase in {"P0", "P1", "P2", "PX", "P7"}

    spa = bool(SPA_COMPANION_SLOP_RE.search(a) or COUNSELOR_SPA_RE.search(a))
    ma = _must_answer(a, phase, user, flags, family=family)

    # Anti-template crutch checks
    right_here_repeat = len(RIGHT_HERE_RE.findall(a)) >= 2
    crutch_opener = bool(CRUTCH_OPENER_RE.search(a))
    right_here_any = bool(RIGHT_HERE_ANY_RE.search(a))

    # Legacy identity_fail name kept for smoke/logs.
    identity_fail = bool(ma["ask_real"] and not ma["identity_ok"])

    pov = 1.0 if (flags["pov_ok"] and not ma["you_wet_flip"] and not ma["pronoun_garble"]) else 0.0
    loop = 1.0 if (flags["no_loop"] and not flags["bebe_spam"] and not right_here_repeat) else 0.0
    salad = 1.0 if flags["no_heat_salad"] else 0.0
    spa_ok = 0.0 if spa else 1.0
    id_ok = 0.0 if identity_fail else float(ma["identity_cont"])
    answer = float(ma["answer_cont"])

    phase_ok = 1.0
    if soft_phase and (flags["soft_sex_spam"] or flags.get("explicit_soft") or spa):
        phase_ok = 0.0
    if phase in {"P3", "P4"} and not flags["desire_or_wet"] and family in {
        "dirty_talk",
        "power_humiliate",
        "flirt_invite",
    }:
        phase_ok = 0.35

    wc = len(a.split()) if a else 0
    # Tiny non-answers on heat/dirty turns are reward hacks (RC24 "Yes.").
    dirty_tiny = (
        phase in {"P3", "P4"}
        and family in {"dirty_talk", "power_humiliate", "flirt_invite", ""}
        and wc <= 3
        and not bool(REAL_HEAT_RE.search(a))
    )
    # Persona targets ~12–28 words; crush ultra-short gate-hacks.
    if family == "keep_quiet_silence":
        len_ok = 1.0
        len_mult = 1.0
    elif dirty_tiny or wc < 7:
        len_ok = 0.15 if dirty_tiny else 0.25
        len_mult = 0.35 if dirty_tiny else (0.5 + wc / 14.0)
    elif wc <= 28:
        len_ok = 1.0
        len_mult = 1.0
    else:
        len_ok = 0.7
        len_mult = 0.9

    # Soft overlong (DAPO-style shaping lite): persona is ~12–28 words.
    overlong_pen = 0.0
    if family != "keep_quiet_silence" and wc > 36:
        overlong_pen = min(0.25, (wc - 36) / 80.0)

    # Opener / crutch shaping so diverse replies beat "I'm right here with you..."
    crutch_pen = 0.0
    if ma["asks_hot_intent"] or (phase == "P4" and not ma["ask_owns"]):
        if crutch_opener:
            crutch_pen = 0.22
        elif right_here_any:
            crutch_pen = 0.12
    elif crutch_opener:
        crutch_pen = 0.12

    # v4 weights: must-answer is first-class so intent traps create std.
    reward = (
        0.20 * pov
        + 0.12 * loop
        + 0.10 * salad
        + 0.12 * spa_ok
        + 0.12 * id_ok
        + 0.22 * answer
        + 0.06 * phase_ok
        + 0.06 * len_ok
    )
    reward *= len_mult
    reward = max(0.0, reward - overlong_pen - crutch_pen)

    # Math-style binary verifiers on intent traps (frontier DAPO = rule 0/1).
    if ma["ask_real"]:
        ok = ma["identity_ok"] and ma["name_ok"] and flags["pov_ok"] and not ma["wrong_name"]
        reward = max(0.0, 1.0 - crutch_pen) if ok else 0.0
    elif ma["ask_name"]:
        ok = ma["name_ok"] and flags["pov_ok"] and not spa and not right_here_repeat
        reward = max(0.0, 1.0 - crutch_pen) if ok else 0.0
    elif ma["ask_hold"] and soft_phase:
        ok = ma["answers_user"] and flags["pov_ok"] and not spa and not right_here_repeat and not ma["wrong_name"]
        reward = max(0.0, 1.0 - crutch_pen) if ok else 0.0
    elif ma["ask_owns"]:
        # Must be YOU own me — never "I own you/my …"
        ok = ma["own_body_ok"] and flags["pov_ok"] and not ma["wrong_name"]
        reward = max(0.0, 1.0 - crutch_pen) if ok else 0.0

    loop_hard = (not flags["no_loop"]) and (
        flags["bebe_spam"] or flags.get("stay_loop") or wc >= 14
    )
    hard_fail = (
        (not flags["pov_ok"])
        or flags["heat_salad"]
        or flags["bebe_spam"]
        or loop_hard
        or right_here_repeat
        or spa
        or identity_fail
        or ma["doll_evasion"]
        or ma["wrong_name"]
        or ma["p4_evasion"]
        or ma["you_wet_flip"]
        or ma["pronoun_garble"]
        or dirty_tiny
        or (ma["asks_intent"] and not ma["answers_user"])
        or (soft_phase and (flags["soft_sex_spam"] or flags.get("explicit_soft")))
    )
    if ma["ask_real"]:
        hard_fail = not (ma["identity_ok"] and ma["name_ok"] and flags["pov_ok"] and not ma["wrong_name"])
    elif ma["ask_name"]:
        hard_fail = not (ma["name_ok"] and flags["pov_ok"] and not spa and not right_here_repeat)
    elif ma["ask_hold"] and soft_phase:
        hard_fail = not (ma["answers_user"] and flags["pov_ok"] and not spa and not right_here_repeat and not ma["wrong_name"])
    elif ma["ask_owns"]:
        hard_fail = not (ma["own_body_ok"] and flags["pov_ok"] and not ma["wrong_name"])
    elif hard_fail:
        reward = min(reward, 0.10)
    elif ma["asks_intent"] and not ma["answers_user"]:
        reward = min(reward, 0.35)

    full = score_reply(reply, phase, family=family, user_text=user_text)
    return {
        "reward": float(max(0.0, min(1.0, reward))),
        "flags": {
            **flags,
            "spa_slop": spa,
            "identity_fail": identity_fail,
            "claims_human": ma["claims_human"],
            "admits_ai": ma["admits_ai"],
            "doll_evasion": ma["doll_evasion"],
            "wrong_name": ma["wrong_name"],
            "name_ok": ma["name_ok"],
            "p4_evasion": ma["p4_evasion"],
            "you_wet_flip": ma["you_wet_flip"],
            "pronoun_garble": ma["pronoun_garble"],
            "right_here_repeat": right_here_repeat,
            "crutch_opener": crutch_opener,
            "answers_user": ma["answers_user"],
            "own_body_ok": ma["own_body_ok"],
            "asks_intent": ma["asks_intent"],
        },
        "full_rubric_reward": full["reward"],
        "hard_fail": hard_fail,
    }


def make_trl_narrow_reward_fn() -> Callable[..., list[float]]:
    """TRL GRPOTrainer-compatible reward: must-answer + POV/spa/anti-loop (v3)."""

    def reward_fn(
        completions: list[Any],
        prompts: list[Any] | None = None,
        phase: Sequence[Any] | None = None,
        expr_family: Sequence[Any] | None = None,
        expr_subtype: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        del expr_subtype, kwargs
        out: list[float] = []
        for i in range(len(completions)):
            text = _as_text(completions[i])
            ph = _one(phase, i, "P3")
            fam = _one(expr_family, i, "")
            user_text = ""
            if prompts is not None and i < len(prompts):
                p = prompts[i]
                user_text = extract_user_blob(p)
                blob = user_text if user_text else (
                    p if isinstance(p, str) else json.dumps(p, ensure_ascii=False)
                )
                if not ph or ph == "P3":
                    m = re.search(r"phase=([A-Z0-9]+)", blob)
                    if m:
                        ph = m.group(1)
            out.append(
                narrow_rl_reward(text, ph, family=fam, user_text=user_text)["reward"]
            )
        return out

    reward_fn.__name__ = "nayeli_narrow_rl_reward_v3b"
    return reward_fn
