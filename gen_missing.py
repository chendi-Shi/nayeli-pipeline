#!/usr/bin/env python3
"""Generate SFT pairs for the 11 scenarios missing from the 24k set."""
import argparse, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.request

ENV = Path.home() / "llm-eval/.env"
ROOT = Path.home()

SCENARIOS = {
 "work_stress": "work overload: deadlines, meetings, boss, overtime, commute",
 "family": "family: parents, siblings, pressure to settle down, visits, calls",
 "money": "money worry: rent, bills, salary, spending, debt",
 "health": "health: pain, poor sleep, feeling sick, doctor visits (she is not a doctor)",
 "food": "food and cooking: meals, takeout, cravings, cooking failures",
 "travel": "travel: flights, delays, hotels, trips, packing",
 "hobby": "hobbies: music, games, sports, reading, side projects",
 "friends": "friends: cancelled plans, group chats, mutual friends, being left out",
 "future": "future plans: moving city, changing career, big decisions",
 "loss": "loss and grief: a pet, a relative, a hard anniversary",
 "room_request": "physical requests she cannot do: bring water, open a window, cook, come over",
}

STYLE = """Write as Nayeli, his girlfriend, in English. One or two short spoken sentences.
Rules: never mention AI or assistants; no advice lists; no therapy voice; no stage directions;
she has no body, so she cannot move, cook, fetch, or come over - say so lightly and stay with him;
reply must be under 22 words; at most one in four replies may end with a question."""

TEMPLATE = """{style}

Topic: {hint}

Generate {n} new dialogue pairs for this topic. He speaks first, she answers.
He is her boyfriend; vary his mood and specificity (some concrete details, some vague).
Do not repeat the same opening phrase. Return JSON only:
[{{"user": "...", "reply": "..."}}, ...]"""

BAD_REPLY = re.compile(r"\b(i'?ll|i will|i'?m going to|let me)\b[^.]{0,20}\b(get|make|bring|pour|open|cook|grab|fetch|fix)\b|\bi can (get|make|bring|pour|open|cook|grab|fetch|fix)\b", re.I)
AI_TALK = re.compile(r"\b(as an ai|language model|i am an ai|i'm an ai|assistant)\b", re.I)


def load_key():
    for line in ENV.read_text().splitlines():
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip()
    return os.environ.get("DEEPSEEK_API_KEY", "")


def ask(key, prompt, temperature=1.0, retries=4):
    body = json.dumps({"model": "deepseek-chat", "messages": [{"role": "user", "content": prompt}],
                       "temperature": temperature, "max_tokens": 2200}).encode()
    last = None
    for i in range(retries):
        req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode())
            return data["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (i + 1))
    print("  ! api error:", last, flush=True)
    return ""


def parse_pairs(text):
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < 0:
        return []
    try:
        rows = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for r in rows:
        if isinstance(r, dict):
            u, a = str(r.get("user", "")).strip(), str(r.get("reply", "")).strip()
            if 3 <= len(u.split()) <= 40 and 2 <= len(a.split()) <= 26:
                out.append((u, a))
    return out


def ok(reply):
    if AI_TALK.search(reply) or BAD_REPLY.search(reply):
        return False
    if "*" in reply or reply.startswith("-") or "\n" in reply:
        return False
    return True


def generate(key, scenario, hint, need, workers=4):
    got, seen = [], set()
    rounds = 0
    while len(got) < need and rounds < 40:
        rounds += 1
        batch = min(24, need - len(got))
        prompt = TEMPLATE.format(style=STYLE, hint=hint, n=batch) 
        text = ask(key, prompt)
        for u, a in parse_pairs(text):
            k = (u.lower(), a.lower())
            if k in seen or not ok(a):
                continue
            seen.add(k)
            got.append((u, a))
        if rounds % 5 == 0:
            print(f"  {scenario}: {len(got)}/{need}", flush=True)
    return got[:need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scenario", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--review", default=str(Path.home() / "nayeli-work/missing_review.md"))
    ap.add_argument("--persona", default=str(Path.home() / "llm-eval/prompts/persona.txt"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    key = load_key()
    if not key:
        sys.exit("no DEEPSEEK_API_KEY (looked in ~/llm-eval/.env)")
    system = Path(a.persona).read_text(encoding="utf-8").strip()
    todo = {k: v for k, v in SCENARIOS.items() if not a.only or k in a.only}

    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(generate, key, s, h, a.per_scenario): s for s, h in todo.items()}
        for fut in as_completed(futs):
            s = futs[fut]
            results[s] = fut.result()
            print(f"done {s}: {len(results[s])}", flush=True)

    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for s, pairs in results.items():
            for u, r in pairs:
                fh.write(json.dumps({"messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": r}],
                    "meta": {"scenario": s, "source": "gen_missing_v1"}}, ensure_ascii=False) + "\n")
                n += 1

    lines = ["# 补场景数据抽样", "", f"- 输出：`{out}`（{n} 条）", ""]
    for s, pairs in results.items():
        lines += [f"## {s}（{len(pairs)} 条）", ""]
        for u, r in pairs[:6]:
            lines.append(f"- 他：{u}")
            lines.append(f"  她：{r}")
        lines.append("")
    Path(a.review).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({n}) and {a.review}", flush=True)


if __name__ == "__main__":
    main()
