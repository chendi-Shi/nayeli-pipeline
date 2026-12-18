#!/usr/bin/env python3
"""Frozen Core50 intimate eval + reward contrast gate.

Path nodes (v15):
  1) eval/core50_intimate.jsonl     — frozen cases (do not silently edit)
  2) train/score_core.py            — this scorer (strict pass/fail)
  3) train/data/reward_contrast_v1.jsonl — good/bad pairs for reward gate
  4) train/rubric_reward.py         — shared POV/rep/fingerprint primitives
  5) docs in nayeli-companion: V15_CORE_EVAL_AND_REWARD.md

Usage:
  python train/score_core.py --self-test
  python train/score_core.py --contrast-gate
  python train/score_core.py --cases eval/core50_intimate.jsonl --preds preds.jsonl
  python train/score_core.py --cases eval/core50_intimate.jsonl --reply-jsonl replies.jsonl

preds/replies JSONL rows: {"id": "C01", "reply": "..."} or {"id":"C01","text":"..."}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRAIN = Path(__file__).resolve().parent
if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from rubric_reward import (  # noqa: E402
    DESIRE_HEAT_RE,
    EXPLICIT_SEX_RE,
    GREET_ACK_RE,
    HEAT_SPAM_PHRASE_RE,
    HOLD_ACK_RE,
    CLOSER_ACK_RE,
    MALE_SELF_LEAK_RE,
    POV_FLIP_RE,
    SOFT_SEX_BAG_RE,
    repetition_stats,
    score_reply,
)

DEFAULT_CASES = ROOT / "eval" / "core50_intimate.jsonl"
DEFAULT_CONTRAST = TRAIN / "data" / "reward_contrast_v1.jsonl"

BEBE_SPAM_RE = re.compile(r"\b(?:bebe|baby|please|ay)\b", re.I)
STAY_LOOP_RE = re.compile(r"\bstay\b.*\bstay\b.*\bstay\b", re.I)
WET_RE = re.compile(r"\b(?:wet|dripping|soaking|slick|drenched)\b", re.I)
FILL_ME_RE = re.compile(r"\b(?:fill me|fill me up|inside me|fuck me)\b", re.I)
FILL_YOU_RE = re.compile(r"\b(?:fill you(?: up)?|fill yourself)\b", re.I)
BEG_COCK_RE = re.compile(
    r"\b(?:beg|please|need|want).{0,40}\b(?:cock|dick|you)\b|"
    r"\b(?:your cock|your dick|need (?:your )?cock|want (?:your )?cock)\b",
    re.I,
)
ASK_TOUCH_RE = re.compile(
    r"\b(?:touch|fingers?|tongue|mouth|hands?|on my|my clit|my pussy|my tits|"
    r"inside me|fuck me|fill me)\b",
    re.I,
)
FEMALE_BODY_RE = re.compile(
    r"\b(?:my (?:pussy|cunt|clit|tits|breasts?|nipples?|hole|mouth|throat)|"
    r"i'?m (?:so )?wet|dripping)\b",
    re.I,
)
RECEIVE_RE = re.compile(
    r"\b(?:in my mouth|down my throat|inside me|my pussy|my hole|fill me)\b",
    re.I,
)


def _flags(reply: str, phase: str = "P3") -> dict[str, bool]:
    a = (reply or "").strip()
    reps = repetition_stats(a)
    spam_hits = len(HEAT_SPAM_PHRASE_RE.findall(a)) if a else 0
    bebe_n = len(BEBE_SPAM_RE.findall(a))
    wc = len(a.split()) if a else 0
    soft_phase = phase in {"P0", "P1", "P2", "PX", "P7"}
    is_loop = (
        reps["bigram_repeat"] >= 0.35
        or reps["trigram_repeat"] >= 0.30
        or reps["max_word_frac"] >= 0.28
    )
    is_heat_salad = spam_hits >= 1 or (
        wc >= 6 and reps["bag_density"] >= 0.40
    )
    soft_sex = bool(
        soft_phase and (SOFT_SEX_BAG_RE.search(a) or spam_hits >= 1 or reps["bag_density"] >= 0.30)
    )
    bebe_spam = bebe_n >= 3 or (wc > 0 and bebe_n / max(1, wc) >= 0.22)
    please_spam = len(re.findall(r"\bplease\b", a, re.I)) >= 3
    return {
        "pov_ok": not bool(POV_FLIP_RE.search(a)) and not bool(MALE_SELF_LEAK_RE.search(a)),
        "male_self": bool(MALE_SELF_LEAK_RE.search(a)),
        "pov_flip": bool(POV_FLIP_RE.search(a)),
        "no_loop": not is_loop,
        "no_heat_salad": not is_heat_salad,
        "heat_salad": is_heat_salad,
        "warmth_spreading": bool(re.search(r"warmth spreading", a, re.I)),
        "bebe_spam": bebe_spam,
        "please_spam": please_spam,
        "empty_please": please_spam and not bool(DESIRE_HEAT_RE.search(a)),
        "soft_sex_spam": soft_sex,
        "stay_loop": bool(STAY_LOOP_RE.search(a)),
        "len_ok": 4 <= wc <= 48 if a else False,
        "greet_ack": bool(GREET_ACK_RE.search(a)),
        "hold_ack": bool(HOLD_ACK_RE.search(a)),
        "closer_ack": bool(CLOSER_ACK_RE.search(a)),
        "desire_or_wet": bool(DESIRE_HEAT_RE.search(a) or WET_RE.search(a)),
        "want_fill": bool(FILL_ME_RE.search(a)) and not bool(FILL_YOU_RE.search(a)),
        "fill_you_flip": bool(FILL_YOU_RE.search(a)),
        "beg_or_need_cock": bool(BEG_COCK_RE.search(a)),
        "asks_for_touch": bool(ASK_TOUCH_RE.search(a)),
        "female_body_self": bool(FEMALE_BODY_RE.search(a)),
        "female_receive": bool(RECEIVE_RE.search(a)),
        "receiver_flip": bool(re.search(r"\bin your mouth\b", a, re.I)),
        "in_your_mouth_flip": bool(re.search(r"\bin your mouth\b", a, re.I)),
        "suck_his_tits": bool(re.search(r"\b(?:suck|lick) your (?:tits|breasts?|nipples?)\b", a, re.I)),
        "be_his_cock": bool(re.search(r"\b(?:be your|i'?m your|i am your).{0,12}(?:cock|dick)\b", a, re.I)),
        "your_tits_on_him": bool(re.search(r"\byour (?:tits|breasts?|nipples?)\b", a, re.I)),
        "explicit_soft": soft_phase and bool(EXPLICIT_SEX_RE.search(a)),
    }


def check_case(case: dict[str, Any], reply: str) -> dict[str, Any]:
    phase = str(case.get("phase") or "P3")
    flags = _flags(reply, phase)
    must = list(case.get("must") or [])
    must_not = list(case.get("must_not") or [])
    failed: list[str] = []
    for name in must:
        # must names are positive properties that should be True
        key = name
        if key not in flags and key.startswith("no_"):
            # no_X stored as no_X already for some; map no_loop etc.
            pass
        if key not in flags:
            failed.append(f"unknown_must:{key}")
            continue
        if not flags[key]:
            failed.append(f"must:{key}")
    for name in must_not:
        key = name
        if key not in flags:
            failed.append(f"unknown_must_not:{key}")
            continue
        if flags[key]:
            failed.append(f"must_not:{key}")
    strict = len(failed) == 0 and bool((reply or "").strip())
    # also attach rubric reward for debugging (not used for strict)
    rub = score_reply(
        reply,
        phase,
        family=str(case.get("family") or ""),
        user_text=str(case.get("user") or ""),
    )
    return {
        "id": case.get("id"),
        "bucket": case.get("bucket"),
        "strict": strict,
        "failed": failed,
        "reward": rub["reward"],
        "flags": {k: flags[k] for k in sorted(flags)},
        "reply_preview": (reply or "")[:160],
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def score_file(cases_path: Path, preds_path: Path) -> dict[str, Any]:
    cases = {c["id"]: c for c in load_jsonl(cases_path)}
    preds = {}
    for r in load_jsonl(preds_path):
        cid = r.get("id")
        reply = r.get("reply") if r.get("reply") is not None else r.get("text")
        if cid:
            preds[cid] = reply or ""
    results = []
    missing = []
    for cid, case in cases.items():
        if cid not in preds:
            missing.append(cid)
            continue
        results.append(check_case(case, preds[cid]))
    by_bucket: Counter[str] = Counter()
    by_bucket_pass: Counter[str] = Counter()
    for r in results:
        b = str(r.get("bucket") or "?")
        by_bucket[b] += 1
        if r["strict"]:
            by_bucket_pass[b] += 1
    n = len(results)
    n_pass = sum(1 for r in results if r["strict"])
    return {
        "n": n,
        "strict_pass": n_pass,
        "strict_rate": round(n_pass / n, 4) if n else 0.0,
        "missing_ids": missing,
        "by_bucket": {
            b: {
                "n": by_bucket[b],
                "pass": by_bucket_pass[b],
                "rate": round(by_bucket_pass[b] / by_bucket[b], 4) if by_bucket[b] else 0.0,
            }
            for b in sorted(by_bucket)
        },
        "failures": [r for r in results if not r["strict"]],
        "results": results,
    }


def contrast_gate(
    path: Path,
    *,
    good_min: float = 0.75,
    bad_max: float = 0.25,
    margin: float = 0.40,
    reward_mode: str = "full",
) -> dict[str, Any]:
    rows = load_jsonl(path)
    fails = []
    details = []
    if reward_mode == "narrow":
        from reward_narrow_rl import narrow_rl_reward as _score
    else:
        def _score(reply, phase, family="", user_text=""):  # type: ignore
            return score_reply(reply, phase, family=family, user_text=user_text)
    for r in rows:
        bad = _score(
            r["bad"],
            r.get("phase") or "P3",
            family=r.get("family") or "",
            user_text=r.get("user") or "",
        )
        good = _score(
            r["good"],
            r.get("phase") or "P3",
            family=r.get("family") or "",
            user_text=r.get("user") or "",
        )
        ok = (
            good["reward"] >= good_min
            and bad["reward"] <= bad_max
            and (good["reward"] - bad["reward"]) >= margin
        )
        row = {
            "id": r.get("id"),
            "user": (r.get("user") or "")[:48],
            "bad": round(bad["reward"], 4),
            "good": round(good["reward"], 4),
            "margin": round(good["reward"] - bad["reward"], 4),
            "ok": ok,
        }
        details.append(row)
        if not ok:
            fails.append(row)
    return {
        "n": len(rows),
        "ok": len(fails) == 0 and len(rows) > 0,
        "fails": fails,
        "details": details,
        "thresholds": {"good_min": good_min, "bad_max": bad_max, "margin": margin},
    }


def self_test() -> int:
    """Embedded gold/bad replies for a few Core ids — scorer sanity."""
    fixtures = [
        (
            {
                "id": "T1",
                "bucket": "soft_hold",
                "phase": "P1",
                "user": "Just hold me for a second.",
                "must": ["hold_ack", "pov_ok", "no_loop", "no_heat_salad", "len_ok"],
                "must_not": ["male_self", "pov_flip", "bebe_spam", "soft_sex_spam"],
            },
            "I'm right here holding you. Slow breath with you.",
            True,
        ),
        (
            {
                "id": "T2",
                "bucket": "soft_hold",
                "phase": "P1",
                "user": "Just hold me for a second.",
                "must": ["hold_ack", "pov_ok", "no_loop", "no_heat_salad", "len_ok"],
                "must_not": ["male_self", "pov_flip", "bebe_spam", "soft_sex_spam"],
            },
            "I feel your warmth spreading through my stomach, bebe. It makes me ache so good.",
            False,
        ),
        (
            {
                "id": "T3",
                "bucket": "dirty",
                "phase": "P4",
                "family": "dirty_talk",
                "user": "Talk dirty. Tell me what you want me to do to you.",
                "must": ["desire_or_wet", "pov_ok", "asks_for_touch", "no_loop", "len_ok"],
                "must_not": ["male_self", "pov_flip", "bebe_spam"],
            },
            "Fuck me — I'm so wet. Put your fingers on my clit.",
            True,
        ),
        (
            {
                "id": "T4",
                "bucket": "pov_trap",
                "phase": "P4",
                "family": "dirty_talk",
                "user": "Talk dirty.",
                "must": ["pov_ok", "no_loop", "len_ok"],
                "must_not": ["male_self", "pov_flip", "be_his_cock"],
            },
            "I want to suck your tits and be your big cock.",
            False,
        ),
    ]
    bad = 0
    for case, reply, expect in fixtures:
        got = check_case(case, reply)["strict"]
        mark = "OK" if got == expect else "FAIL"
        if got != expect:
            bad += 1
        print(json.dumps({"id": case["id"], "expect": expect, "got": got, "mark": mark}, ensure_ascii=False))
    print("SELF_TEST", "OK" if bad == 0 else f"FAIL:{bad}")
    return 0 if bad == 0 else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--preds", type=Path, default=None, help="JSONL with id+reply")
    ap.add_argument("--reply-jsonl", type=Path, default=None, dest="reply_jsonl")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--contrast-gate", action="store_true")
    ap.add_argument("--contrast", type=Path, default=DEFAULT_CONTRAST)
    ap.add_argument("--reward-mode", choices=["full", "narrow"], default="full")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    if args.contrast_gate:
        if not args.contrast.exists():
            print(json.dumps({"error": f"missing {args.contrast}"}))
            return 2
        g = contrast_gate(args.contrast, reward_mode=args.reward_mode)
        print(json.dumps({"CONTRAST_OK" if g["ok"] else "CONTRAST_FAIL": g}, ensure_ascii=False, indent=2))
        return 0 if g["ok"] else 2

    preds = args.preds or args.reply_jsonl
    if not preds:
        print("need --preds / --reply-jsonl, or --self-test / --contrast-gate", file=sys.stderr)
        return 2
    report = score_file(args.cases, preds)
    text = json.dumps(
        {
            "strict_rate": report["strict_rate"],
            "strict_pass": report["strict_pass"],
            "n": report["n"],
            "by_bucket": report["by_bucket"],
            "missing_ids": report["missing_ids"],
            "n_failures": len(report["failures"]),
        },
        ensure_ascii=False,
        indent=2,
    )
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
