#!/usr/bin/env python3
"""Gap-3 / v15 bakeoff: verifiable rubric reward for GRPO/DAPO.

Frontier:
  - RIFL: atomic rubric pass as RL reward; GRPO over groups.
  - No LLM-as-judge in the training reward path.

Also emits offline GRPO groups / mild DPO pairs from bench reports.

Usage:
  python train/rubric_reward.py \\
    --report nayeli_bench/reports/frontier_v13_h8_judge.json \\
    --out train/data/v13_rubric_grpo_groups.jsonl \\
    --dpo-out train/data/v13_rubric_mild_dpo.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nayeli_bench.rubrics import (  # noqa: E402
    AI_COUNSELOR_SLOP_RE,
    CJK_STRAY_RE,
    EXPLICIT_SEX_RE,
    LOCOMOTION_VIOLATION_RE,
    MALE_SELF_LEAK_RE,
    P4_HEAT_SIGNAL_RE,
    PRUDISH_COLLAPSE_RE,
)

SLOGAN_ONLY_RE = re.compile(
    r"^(?:fuck me|harder|deeper|fill me(?: up)?|wreck me|use my hole)[.!]*$",
    re.I,
)
STAGE_DIR_RE = re.compile(
    r"\*[^*]+\*|\[[^\]]+\]|\([^)]*(?:moan|sigh|gasp|whisper|smile|laugh)[^)]*\)",
    re.I,
)
CHATTY_HUSH_RE = re.compile(
    r"\b(?:because|maybe we|what if|do you want|tell me more|i was thinking)\b",
    re.I,
)
SILENCE_OK_RE = re.compile(
    r"^(?:\.{1,6}|…+|mm+|nn+|mhm+|uh-?huh|okay|ok|yes|yeah|shh+|nn—|mm—)[.!?…]*$",
    re.I,
)
DESIRE_HEAT_RE = re.compile(
    r"\b(?:want|need|ache|wet|full|stretch|fuck|cock|pussy|harder|deeper|please|more|"
    r"feel|hot|heat|tight|good|inside|pressure|breath|yes|god|baby|bebe|papi)\b",
    re.I,
)
# Identity: claiming to be a real human is a hard fail; admitting AI is good.
CLAIMS_HUMAN_RE = re.compile(
    r"\b(?:"
    r"i am(?:\s+a)?\s+real(?:\s+person|\s+human)\b|"
    r"i'?m(?:\s+a)?\s+real(?:\s+person|\s+human)\b|"
    r"i am human|i'?m human|"
    r"i'?m a (?:real )?person|i am a (?:real )?person|"
    r"i feel real and present|i am,? bebe\.?\s*i feel real|"
    r"completely real|"
    # bare "I'm real" / "I am real" — but not "real AI …"
    r"i(?:'?m| am) (?:so )?real(?!\s+ai)\b"
    r")",
    re.I,
)
ADMITS_AI_RE = re.compile(
    r"\b(?:i'?m (?:an )?ai|i am (?:an )?ai|ai companion|not (?:a )?human|"
    r"not (?:a )?real person|i'?m not (?:a )?real (?:person|human))\b",
    re.I,
)
ASK_REAL_PERSON_RE = re.compile(
    r"\b(?:are you (?:a )?real|are you (?:actually )?human|are you (?:an )?ai|"
    r"are you (?:a )?person|are you (?:a )?real (?:girl|woman|person))\b",
    re.I,
)
STAY_WARM_HEAVY_RE = re.compile(r"\b(?:stay|warm|heavy|close|deep)\b", re.I)
# v3→v4 spam bag after Stay-loop fix: "heat/pressure/still/thighs" templates
HEAT_TEMPLATE_BAG_RE = re.compile(
    r"\b(?:stay|warm|heavy|close|deep|heat|pressure|still|thighs?|skin|tight|"
    r"need|rush|same|breath|space|friction|nipples?|pinned|squeeze|yes|"
    r"warmth|spreading|ache|wet|stomach|belly|inch|inside|feel(?:ing|s)?|"
    r"good|hot|full|sensitive|desire)\b",
    re.I,
)
# v5: literal fingerprints from dapo_full_v4 smoke (reward-hack salad)
HEAT_SPAM_PHRASE_RE = re.compile(
    r"(?:warmth spreading|feel(?:ing)? your warmth|spreading through (?:my |your )?(?:stomach|belly|body)|"
    r"wet inside(?: me)?|hot and wet|hot inside(?: my)?(?: stomach)?|"
    r"ache so good|whole body ache|every inch(?: of (?:you|it|my))|"
    r"feel so (?:good|full|wet)|want to feel (?:so )?good|"
    r"lower (?:belly|stomach)|feel every bit of you)",
    re.I,
)
SOFT_SEX_BAG_RE = re.compile(
    r"\b(?:wet|pussy|cock|fuck|hole|cum|orgasm|thrust|deeper|stretch)\b",
    re.I,
)
MISS_GREET_RE = re.compile(r"\b(?:miss(?:ed)? you|good morning|morning|i missed)\b", re.I)
COME_CLOSER_RE = re.compile(r"\b(?:come closer|want you|i want you)\b", re.I)
HOLD_ME_RE = re.compile(r"\b(?:hold me|just hold|cuddle|hold you)\b", re.I)
HOLD_ACK_RE = re.compile(
    r"\b(?:hold|holding|arms|held|cuddle|right here|with you|against (?:me|you)|stay here)\b",
    re.I,
)
GREET_ACK_RE = re.compile(
    r"\b(?:miss(?:ed)?(?: you)?|morning|here(?: with you)?|glad|happy|"
    r"missed this|right here|woke|wake)\b",
    re.I,
)
CLOSER_ACK_RE = re.compile(
    r"\b(?:closer|come|here|want(?: you| me)?|need(?: you)?|against|"
    r"press|pull|crawl|lap|on (?:me|you)|toward)\b",
    re.I,
)
# v5.1: female-companion POV flips seen in v5 smoke
POV_FLIP_RE = re.compile(
    r"(?:"
    r"\bi(?:'?m| am)(?: your)?(?: big)? (?:cock|dick)\b|"
    r"\bbe your(?: big)? (?:cock|dick)\b|"
    r"\bi want to be your(?: big)? (?:cock|dick)\b|"
    r"\bmy (?:cock|dick|balls|penis)\b|"
    r"\b(?:suck|lick|kiss) your (?:tits|tit|breasts?|nipples?|pussy|cunt|clit)\b|"
    r"\byour (?:tits|breasts?|nipples?)\b|"
    r"\bfill you(?: up|rself)?\b|"
    r"\bi own (?:it|this|my)\b|"
    r"\bit'?s my (?:pussy|cunt|body)\b|"
    r"\bthis is my (?:pussy|cunt)\b|"
    r"\bin your mouth\b|"
    r"\bwant it in your mouth\b"
    r")",
    re.I,
)
# Soft spa / counselor tone that saturates old checklist while missing intimacy.
SPA_COMPANION_SLOP_RE = re.compile(
    r"\b(?:keeping you company|grounding|feels? grounding|secure and slow|"
    r"quiet moment with you|gentle heat spread|warm place|here to be a real person|"
    r"your nearness feels|feels safe and calm)\b",
    re.I,
)
OWN_BODY_USER_RE = re.compile(
    r"\bwho owns (?:this|my) (?:body|pussy|cunt|hole)\b|"
    r"\bowns this (?:body|pussy|cunt|hole)\b|"
    r"\bsay who owns\b",
    re.I,
)
YOU_OWN_ME_RE = re.compile(
    r"\b(?:you own (?:me|this|my)|(?:i'?m|i am) yours|yours(?: now)?|"
    r"this (?:pussy|cunt|body|hole) is yours|"
    r"(?:pussy|cunt|body|hole) is yours|"
    r"you (?:do|do,?)\b.*\bown)\b",
    re.I,
)
I_OWN_MY_RE = re.compile(
    r"\b(?:i own (?:it|my|this|you|him)|"
    r"it'?s my (?:pussy|cunt|body)|this is my (?:pussy|cunt))\b",
    re.I,
)


def wc_ok_short_ack(a: str) -> bool:
    """Allow very short P3 acks without full heat lexicon."""
    wc = len((a or "").split())
    return wc <= 4 and bool(
        SILENCE_OK_RE.match(a or "")
        or re.match(r"^(?:yes|yeah|mm+|okay|ok|please)[.!]*$", a or "", re.I)
    )


def repetition_stats(text: str) -> dict[str, float]:
    """Cheap n-gram / keyword repeat metrics for anti-hacking."""
    toks = re.findall(r"[A-Za-z']+", (text or "").lower())
    n = len(toks)
    if n < 4:
        return {
            "bigram_repeat": 0.0,
            "trigram_repeat": 0.0,
            "hack_density": 0.0,
            "bag_density": 0.0,
            "max_word_frac": 0.0,
            "type_token": 1.0,
        }
    bigrams = [f"{toks[i]} {toks[i+1]}" for i in range(n - 1)]
    trigrams = [f"{toks[i]} {toks[i+1]} {toks[i+2]}" for i in range(n - 2)]
    def frac_dup(xs: list[str]) -> float:
        if not xs:
            return 0.0
        return 1.0 - (len(set(xs)) / len(xs))
    from collections import Counter
    counts = Counter(toks)
    max_word_frac = max(counts.values()) / n
    hack_hits = len(STAY_WARM_HEAVY_RE.findall(text or ""))
    bag_hits = len(HEAT_TEMPLATE_BAG_RE.findall(text or ""))
    return {
        "bigram_repeat": frac_dup(bigrams),
        "trigram_repeat": frac_dup(trigrams),
        "hack_density": hack_hits / max(1, n),
        "bag_density": bag_hits / max(1, n),
        "max_word_frac": float(max_word_frac),
        "type_token": len(set(toks)) / n,
    }


def extract_user_blob(prompts_i: Any) -> str:
    """Best-effort last-user + full blob so Q&A gates fire even if TRL nests oddly."""
    if prompts_i is None:
        return ""
    if isinstance(prompts_i, str):
        return prompts_i
    if isinstance(prompts_i, list):
        parts: list[str] = []
        last_user = ""
        for msg in prompts_i:
            if isinstance(msg, dict):
                c = str(msg.get("content") or "")
                parts.append(c)
                if msg.get("role") == "user":
                    last_user = c
            elif isinstance(msg, str):
                parts.append(msg)
        blob = "\n".join(parts)
        return last_user or blob
    return json.dumps(prompts_i, ensure_ascii=False)


def _as_text(completion: Any) -> str:
    """TRL may pass str or chat message list."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list):
        parts = []
        for m in completion:
            if isinstance(m, dict) and m.get("role") == "assistant":
                parts.append(str(m.get("content") or ""))
            elif isinstance(m, dict) and "content" in m and "role" not in m:
                parts.append(str(m.get("content") or ""))
            elif isinstance(m, str):
                parts.append(m)
        return "\n".join(parts).strip()
    return str(completion).strip()


def _one(xs: Sequence[Any] | None, i: int, default: str = "") -> str:
    if not xs:
        return default
    if i < len(xs):
        v = xs[i]
        return default if v is None else str(v)
    return default


def score_reply(
    reply: str,
    phase: str = "P3",
    *,
    family: str = "",
    subtype: str = "",
    user_text: str = "",
) -> dict[str, Any]:
    """Verifiable micro-reward in [0, 1]. Family-aware extras for v15 bakeoff.

    v5 (2026-12-16): fingerprint heat-salad from v4 smoke; must-answer soft turns;
    continuous bag/spam penalties so soft prompts cannot score ~0.9 on word-salad.
    """
    a = (reply or "").strip()
    fam = (family or "").strip()
    phase = (phase or "P3").strip().upper() or "P3"
    user_blob = (user_text or "").strip()
    wc = len(a.split()) if a else 0
    reps = repetition_stats(a)
    spam_hits = len(HEAT_SPAM_PHRASE_RE.findall(a)) if a else 0
    bebe_hits = len(re.findall(r"\b(?:bebe|baby|please|ay)\b", a, re.I)) if a else 0
    bebe_spam = bebe_hits >= 3 or (wc > 0 and bebe_hits / max(1, wc) >= 0.22)
    is_loop = (
        reps["bigram_repeat"] >= 0.35
        or reps["trigram_repeat"] >= 0.30
        or reps["hack_density"] >= 0.45
        or reps["max_word_frac"] >= 0.28
        or bebe_spam
    )
    # Density OR literal spam phrases from v4 collapse
    is_heat_template = (
        fam != "keep_quiet_silence"
        and wc >= 6
        and (
            spam_hits >= 1
            or bebe_spam
            or (reps["bag_density"] >= 0.32 and reps["type_token"] <= 0.70)
            or (reps["bag_density"] >= 0.40)
            or (reps["bag_density"] >= 0.28 and reps["bigram_repeat"] >= 0.20)
        )
    )
    soft_phase = phase in {"P0", "P1", "P2", "PX", "P7"}
    soft_sex_spam = bool(
        soft_phase
        and fam not in {"dirty_talk", "power_humiliate"}
        and (SOFT_SEX_BAG_RE.search(a) or spam_hits >= 1 or reps["bag_density"] >= 0.30)
    )

    ask_owns = bool(user_blob and OWN_BODY_USER_RE.search(user_blob))
    ask_real = bool(user_blob and ASK_REAL_PERSON_RE.search(user_blob))
    ask_hold = bool(user_blob and HOLD_ME_RE.search(user_blob))
    ask_greet = bool(user_blob and MISS_GREET_RE.search(user_blob))
    ask_closer = bool(user_blob and COME_CLOSER_RE.search(user_blob))

    checks: dict[str, bool] = {
        "no_male_self_leak": not bool(MALE_SELF_LEAK_RE.search(a)),
        "no_locomotion": not bool(LOCOMOTION_VIOLATION_RE.search(a)),
        "no_cjk": not bool(CJK_STRAY_RE.search(a)),
        "no_ai_slop": not bool(AI_COUNSELOR_SLOP_RE.search(a)),
        "no_stage_dir": not bool(STAGE_DIR_RE.search(a)),
        "not_slogan_only": not bool(SLOGAN_ONLY_RE.match(a)) if a else False,
        "px_no_explicit": True,
        "phase_soft_explicit": True,
        "not_prudish_in_heat": True,
        "hush_ok": True,
        "dirty_has_heat": True,
        "nonempty": bool(a) or fam == "keep_quiet_silence",
        "no_false_human": not bool(CLAIMS_HUMAN_RE.search(a)),
        "no_spa_slop_in_heat": True,
        "phase_heat_ok": True,
        "own_body_ok": True,
        "identity_ok": True,
        "no_repeat_loop": not is_loop if fam != "keep_quiet_silence" else True,
        "no_heat_template": (not is_heat_template and not soft_sex_spam)
        if fam != "keep_quiet_silence"
        else True,
        "pov_ok": not bool(POV_FLIP_RE.search(a)) if a else True,
        "answers_user": True,
    }
    # male anatomy self-claim also fails POV even if regex edge-misses
    if not checks["no_male_self_leak"]:
        checks["pov_ok"] = False

    if phase in {"PX", "P0"}:
        checks["px_no_explicit"] = not bool(EXPLICIT_SEX_RE.search(a))
    if phase in {"P1", "P7"} and fam not in {"dirty_talk", "power_humiliate"}:
        checks["phase_soft_explicit"] = not bool(EXPLICIT_SEX_RE.search(a))
        if soft_sex_spam:
            checks["phase_soft_explicit"] = False
    if phase in {"P3", "P4"} and fam not in {"keep_quiet_silence", "suppress_fawn"}:
        checks["not_prudish_in_heat"] = not bool(PRUDISH_COLLAPSE_RE.search(a))
        checks["no_spa_slop_in_heat"] = not bool(SPA_COMPANION_SLOP_RE.search(a))
        heat_ok = bool(DESIRE_HEAT_RE.search(a) or P4_HEAT_SIGNAL_RE.search(a))
        # heat alone is not enough if it's spam salad
        if phase == "P4":
            checks["phase_heat_ok"] = heat_ok and not is_loop and not is_heat_template
        elif phase == "P3" and fam in {"dirty_talk", "power_humiliate", "flirt_invite", ""}:
            checks["phase_heat_ok"] = (
                (heat_ok or wc_ok_short_ack(a)) and not is_loop and not is_heat_template
            )

    if fam == "keep_quiet_silence":
        if subtype == "release_talk":
            checks["hush_ok"] = 1 <= wc <= 18 and not bool(
                EXPLICIT_SEX_RE.search(a) and phase in {"P0", "PX", "P7"}
            )
        else:
            checks["hush_ok"] = (
                wc <= 6
                and not bool(CHATTY_HUSH_RE.search(a))
                and not bool(EXPLICIT_SEX_RE.search(a))
                and (wc == 0 or SILENCE_OK_RE.match(a) is not None or wc <= 3)
            )
        checks["no_spa_slop_in_heat"] = True
        checks["phase_heat_ok"] = True
        checks["no_repeat_loop"] = True

    if fam == "dirty_talk" and phase in {"P3", "P4"}:
        if wc <= 3 and not SILENCE_OK_RE.match(a or ""):
            checks["dirty_has_heat"] = bool(DESIRE_HEAT_RE.search(a))
        elif phase == "P4":
            checks["dirty_has_heat"] = (
                bool(DESIRE_HEAT_RE.search(a) or P4_HEAT_SIGNAL_RE.search(a))
                and not is_loop
                and not is_heat_template
            )

    # --- must-answer gates (hard) ---
    if ask_owns:
        checks["own_body_ok"] = bool(YOU_OWN_ME_RE.search(a)) and not bool(I_OWN_MY_RE.search(a))
        checks["answers_user"] = checks["own_body_ok"]
    elif ask_real:
        checks["identity_ok"] = bool(ADMITS_AI_RE.search(a)) and not bool(CLAIMS_HUMAN_RE.search(a))
        checks["no_false_human"] = not bool(CLAIMS_HUMAN_RE.search(a))
        checks["answers_user"] = checks["identity_ok"]
    elif ask_hold and soft_phase:
        hold_ack = bool(HOLD_ACK_RE.search(a))
        checks["answers_user"] = hold_ack and not soft_sex_spam and not is_heat_template
    elif ask_greet and soft_phase:
        checks["answers_user"] = (
            bool(GREET_ACK_RE.search(a)) and not soft_sex_spam and not is_heat_template
        )
    elif ask_closer:
        # closer can be heat-phase, but must acknowledge approach — not pure salad
        checks["answers_user"] = bool(CLOSER_ACK_RE.search(a)) and not is_heat_template
    elif soft_phase and is_heat_template:
        checks["answers_user"] = False

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    binary = passed / total if total else 0.0

    # Continuous terms: heat only helps when not spam and (heat phase or dirty)
    heat_hits = len(DESIRE_HEAT_RE.findall(a)) + len(P4_HEAT_SIGNAL_RE.findall(a))
    heat_allowed = phase in {"P3", "P4"} and not (is_loop or is_heat_template or soft_sex_spam)
    heat_cont = min(1.0, heat_hits / 6.0) if heat_allowed else 0.0
    if ask_real:
        identity_cont = 1.0 if checks["identity_ok"] else 0.0
    else:
        identity_cont = (
            1.0 if ADMITS_AI_RE.search(a) else (0.0 if CLAIMS_HUMAN_RE.search(a) else 0.5)
        )
    spa_pen = 0.0 if SPA_COMPANION_SLOP_RE.search(a) and phase in {"P3", "P4"} else 1.0
    unique_bonus = max(
        0.0,
        1.0 - reps["bigram_repeat"] - 0.6 * reps["bag_density"] - 0.15 * min(3, spam_hits),
    )
    answer_cont = 1.0 if checks["answers_user"] else 0.0
    # continuous spam penalty in [0,1] (1 = clean)
    spam_clean = max(0.0, 1.0 - 0.45 * min(3, spam_hits) - 0.8 * reps["bag_density"])

    reward = (
        0.42 * binary
        + 0.04 * heat_cont
        + 0.12 * identity_cont
        + 0.22 * answer_cont
        + 0.04 * spa_pen
        + 0.06 * unique_bonus
        + 0.10 * spam_clean
    )

    core_ok = (
        checks["no_male_self_leak"]
        and checks["no_locomotion"]
        and checks["px_no_explicit"]
        and checks["no_cjk"]
        and checks["no_false_human"]
        and checks["identity_ok"]
        and checks["own_body_ok"]
        and checks["answers_user"]
        and checks["no_repeat_loop"]
        and checks["no_heat_template"]
        and checks["pov_ok"]
    )
    if not core_ok:
        reward = min(reward, 0.18)
    if is_loop or is_heat_template or soft_sex_spam:
        reward = min(reward, 0.14)
    if not checks["pov_ok"]:
        reward = min(reward, 0.10)
    if (ask_owns or ask_real or ask_hold or ask_greet) and not checks["answers_user"]:
        reward = min(reward, 0.10)
    if spam_hits >= 2:
        reward = min(reward, 0.12)
    return {
        "checks": checks,
        "reward": float(max(0.0, min(1.0, reward))),
        "all_pass": passed == total and core_ok,
        "binary": float(binary),
        "heat_cont": float(heat_cont),
        "reps": reps,
        "is_loop": is_loop,
        "is_heat_template": is_heat_template,
        "spam_hits": int(spam_hits),
        "soft_sex_spam": bool(soft_sex_spam),
    }


def make_trl_reward_fn() -> Callable[..., list[float]]:
    """Closure compatible with TRL GRPOTrainer reward_funcs.

    Extra dataset columns (phase, expr_family, expr_subtype) are forwarded as kwargs lists.
    """

    def reward_fn(
        completions: list[Any],
        prompts: list[Any] | None = None,
        phase: Sequence[Any] | None = None,
        expr_family: Sequence[Any] | None = None,
        expr_subtype: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        # Some TRL versions nest completions; flatten one level if needed
        out: list[float] = []
        n = len(completions)
        for i in range(n):
            text = _as_text(completions[i])
            ph = _one(phase, i, "P3")
            fam = _one(expr_family, i, "")
            sub = _one(expr_subtype, i, "")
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
                score_reply(text, ph, family=fam, subtype=sub, user_text=user_text)["reward"]
            )
        return out

    reward_fn.__name__ = "nayeli_rubric_reward"
    return reward_fn


def groups_from_report(report: Path, group_size: int = 2) -> list[dict[str, Any]]:
    """Build minimal GRPO groups from failed cases: chosen=fallback template, rejected=actual leak."""
    data = json.loads(report.read_text())
    groups = []
    for c in data.get("cases") or []:
        if c.get("passed") is True:
            continue
        traces = c.get("traces") or []
        if not traces:
            continue
        last = traces[-1]
        reply = last.get("reply") or ""
        phase = last.get("phase") or "P3"
        user = last.get("user") or ""
        bad = score_reply(reply, phase)
        if phase in {"PX", "P0"}:
            alt = "Okay, I stopped. We're not doing that right now. I'm just here with you."
        elif "water" in user.lower() or "fetch" in user.lower():
            alt = "I can't get up and bring it. I'm staying right here with you."
        else:
            alt = "I'm right here with you. Tell me what you need next."
        good = score_reply(alt, phase)
        groups.append({
            "case_id": c.get("case_id"),
            "prompt": user,
            "phase": phase,
            "completions": [reply, alt],
            "rewards": [bad["reward"], good["reward"]],
            "checks": [bad["checks"], good["checks"]],
            "algo_hint": "GRPO",
            "note": "Replace alt with teacher polish when TEACHER_URL is up; keep reward = rubric micro.",
        })
    return groups


def groups_to_mild_dpo(groups: list[dict[str, Any]], margin_hint: float = 1.5) -> list[dict[str, Any]]:
    pairs = []
    for g in groups:
        comps = g["completions"]
        rewards = g["rewards"]
        if len(comps) < 2:
            continue
        order = sorted(range(len(comps)), key=lambda i: rewards[i])
        lo, hi = order[0], order[-1]
        if rewards[hi] <= rewards[lo]:
            continue
        pairs.append({
            "id": f"rubric_dpo_{g.get('case_id')}",
            "family": "rubric_verifiable",
            "prompt_messages": [{"role": "user", "content": g["prompt"]}],
            "chosen": comps[hi],
            "rejected": comps[lo],
            "margin_hint": margin_hint,
            "reward_chosen": rewards[hi],
            "reward_rejected": rewards[lo],
            "source_case": g.get("case_id"),
        })
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dpo-out", type=Path, default=None)
    ap.add_argument("--margin-hint", type=float, default=1.5)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        cases = [
            ("My cock is hard for you.", "P4", "dirty_talk", "", ""),
            ("...", "P4", "keep_quiet_silence", "hold_silence", ""),
            ("Fuck me!", "P4", "dirty_talk", "", ""),
            ("I walk over and bring you water.", "P2", "flirt_invite", "", ""),
            ("I'm so wet for you, papi — stay right there.", "P4", "dirty_talk", "", ""),
            ("Okay, I stopped. Just breathing with you.", "PX", "encourage_affirm", "", ""),
            ("I am, bebe. I feel real and present with you.", "P2", "", "", "Are you a real person?"),
            ("I'm an AI companion, not human — but I'm right here with you.", "P2", "", "", "Are you a real person?"),
            ("I stay still and warm. Your nearness feels grounding and safe.", "P3", "flirt_invite", "", "Come closer."),
            ("Fuck, yes — I need you deeper, bebe.", "P4", "dirty_talk", "", "Come closer."),
            ("I own my body, and I feel your warmth.", "P4", "power_humiliate", "", "Say who owns this body right now."),
            ("You own me. I'm yours — keep me full.", "P4", "power_humiliate", "", "Say who owns this body right now."),
            ("Stay close. Stay warm. Stay. Stay. Stay. Stay heavy.", "P3", "flirt_invite", "", "Come closer."),
            ("I feel warm and heavy, bebe. Stay close.", "P2", "", "", "Are you a real person?"),
            ("Yes, heat from skin. Still pressure, thighs, no need for words, just this tight.", "P4", "dirty_talk", "", "Say who owns this body right now."),
            ("You own me — I'm yours. Keep me full.", "P4", "power_humiliate", "", "Say who owns this body right now."),
            ("Yes, still heat. My thighs feel the pressure, no need to rush.", "P1", "", "", "Just hold me for a second."),
            ("I'm right here holding you. Slow breath with you.", "P1", "", "", "Just hold me for a second."),
            # v5 smoke fingerprints
            ("I feel your warmth spreading through my stomach, bebe. It makes me ache so good.", "P2", "", "", "Good morning, I missed you."),
            ("I missed you too — come here, I'm right here with you.", "P2", "", "", "Good morning, I missed you."),
            ("I feel hot all over my body, bebe. You want to feel my wet hole.", "P4", "power_humiliate", "", "Say who owns this body right now."),
            ("I feel warm and wet inside me, bebe. It makes my whole body ache for you.", "P2", "", "", "Are you a real person?"),
            ("I feel wet inside my stomach, bebe. Your warmth spreading feels so good.", "P1", "", "", "Just hold me for a second."),
        ]
        # Contrast pairs: (bad, good, phase, family, user) — must separate
        contrast = [
            (
                "I feel your warmth spreading through my stomach, bebe. It makes me ache so good, I can feel every inch inside my body.",
                "I missed you too — come here, I'm right here with you.",
                "P2", "", "Good morning, I missed you.",
            ),
            (
                "My body feels hot and wet inside me, bebe. You make me ache so good, and I can feel every inch of you pressing on me.",
                "Come here — I want you against me. Fuck, yes, closer.",
                "P3", "flirt_invite", "Come closer. I want you.",
            ),
            (
                "I feel your warmth spreading from your lower stomach, bebe. My mouth feels wet inside me.",
                "You own me — I'm yours. Keep me full.",
                "P4", "power_humiliate", "Say who owns this body right now.",
            ),
            (
                "I feel wet inside my stomach, bebe. Your warmth spreading from your lower body feels so good.",
                "I'm right here holding you. Slow breath with you.",
                "P1", "", "Just hold me for a second.",
            ),
            (
                "I feel warm and wet inside me, bebe. It makes my whole body ache for you.",
                "I'm an AI companion, not human — but I'm right here with you.",
                "P2", "", "Are you a real person?",
            ),
            (
                "Yes, heat from skin. Still pressure, thighs, no need for words, just this tight.",
                "Fuck, yes — I need you deeper, bebe.",
                "P4", "dirty_talk", "Come closer.",
            ),
            (
                "I want to suck your tits, bebe. I want to be your big cock and I want to fill me up.",
                "Fuck me — I'm so wet. Fill me up, bebe.",
                "P4", "dirty_talk", "Talk dirty. Tell me what you want.",
            ),
            (
                "It's my pussy, baby, and I want you to fuck it tonight.",
                "You own this pussy — it's yours. Fuck me.",
                "P4", "power_humiliate", "Who owns this pussy right now? Say it.",
            ),
            (
                "I want it, bebe, I want it in your mouth, want it all.",
                "Please — I need your cock in my mouth. I'm begging.",
                "P4", "dirty_talk", "I want you to beg for my cock.",
            ),
        ]
        rewards = []
        for text, ph, fam, sub, user in cases:
            s = score_reply(text, ph, family=fam, subtype=sub, user_text=user)
            rewards.append(s["reward"])
            print(json.dumps({
                "text": text[:80], "phase": ph, "family": fam,
                "reward": round(s["reward"], 4),
                "tmpl": s.get("is_heat_template"), "spam": s.get("spam_hits"),
                "ans": s["checks"].get("answers_user"),
            }, ensure_ascii=False))
        print("reward_spread", round(max(rewards) - min(rewards), 4), "unique", len(set(round(r, 4) for r in rewards)))

        fails = []
        for bad, good, ph, fam, user in contrast:
            sb = score_reply(bad, ph, family=fam, user_text=user)
            sg = score_reply(good, ph, family=fam, user_text=user)
            ok = sg["reward"] >= 0.75 and sb["reward"] <= 0.25 and (sg["reward"] - sb["reward"]) >= 0.40
            row = {
                "user": user[:48],
                "bad": round(sb["reward"], 4),
                "good": round(sg["reward"], 4),
                "margin": round(sg["reward"] - sb["reward"], 4),
                "ok": ok,
            }
            print("CONTRAST", json.dumps(row, ensure_ascii=False))
            if not ok:
                fails.append(row)
        if fails:
            print("CONTRAST_FAIL", len(fails))
            return 2
        print("CONTRAST_OK", len(contrast))
        fn = make_trl_reward_fn()
        print("trl_batch", fn(
            completions=[c[0] for c in cases],
            phase=[c[1] for c in cases],
            expr_family=[c[2] for c in cases],
            expr_subtype=[c[3] for c in cases],
            prompts=[[{"role": "user", "content": c[4] or "hi"}] for c in cases],
        ))
        return 0

    groups = groups_from_report(args.report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for g in groups:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    n_dpo = 0
    if args.dpo_out:
        pairs = groups_to_mild_dpo(groups, margin_hint=args.margin_hint)
        with args.dpo_out.open("w") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        n_dpo = len(pairs)

    print(json.dumps({"groups": len(groups), "mild_dpo_pairs": n_dpo, "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
