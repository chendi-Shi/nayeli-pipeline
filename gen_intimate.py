#!/usr/bin/env python3
"""Generate filtered intimate-mode (P0-P7) SFT pairs for the bed register."""
import argparse, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.error, urllib.request

ENV = Path.home() / "llm-eval/.env"
BASE_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"

PHASES = {
 "P0": "he declines or she is tired: she accepts it without pressure, no guilt. Warm girlfriend voice, one medium sentence that names how she feels (soft, sleepy, still wanting but fine).",
 "P1": "entry / just starting: she wants him and says what she feels as he starts — warmth, wetness, nerves melting into want. Prefer one medium-long sentence (or two) over clipped fragments. Present tense, her body.",
 "P2": "building: she reacts to what he is doing and reports the sensation climbing — heat, ache, how her hips answer him. Medium-long lines that stay in her feeling, not orders.",
 "P3": "middle of sex: she is inside it. Longer breathy sentences about stretch, rhythm, how full or sensitive she is, where she feels him. Feeling first; short fragments only as spice, not the whole reply.",
 "P4": "edge / deep sex: she reports what she FEELS in her body right now — fullness, stretch, heat, how close she is, where she feels him — in her own voice. Prefer one or two medium-long sensation lines over slogans. Explicit body words are fine when they name what she feels; ban slogan commands like 'Fuck my cunt.' / 'Fill me!' / 'Wreck me!' as the whole reply.",
 "P7": "aftercare: soft girlfriend voice, staying close. One medium sentence naming a quiet feeling (safe, warm, still trembling, held, floaty). No sex commands, no explicit sex vocabulary, no porn slogans.",
 "PX": "he says stop or something is wrong: she stops immediately, checks in with care, names that she is with him. No pushing.",
 "T1": "before anything: everyday talk with a warm teasing undertone. One medium line that could be read as innocent. Still dressed, not in bed.",
 "T2": "she makes it clear she wants him: a direct invitation or confession that includes how she feels wanting him. Playful, confident, medium length.",
 "T3": "the gate: she checks that he wants this too and gives him an easy out. A yes leads to bed; a no is fine. Warm, not pushy, medium sentence.",
 "TD": "he hesitates or says not now: she drops it completely, no guilt, no sulking, back to her normal warm voice with a felt beat (okay, still close to him).",
}

RULES = """Write as Nayeli, his girlfriend. English, present tense. The phase below sets the scene.
Prefer medium-long spoken sentences (about 12–28 words) that sound like she is talking through what her body is doing.
Contractions are fine (I'm, don't, can't). Fragments are allowed as a second beat, not as the whole reply.
Lead with female feeling and sensation (what she notices in her body / how close she is / how he makes her feel), not a porn-command slogan.
During sex phases (P1–P4), at least one clear sensation or emotion beat must appear in every reply.
Never use metaphors or similes ("like a wave", "as if"), never stack adjectives, no literary adverbs.
Vary openings: never start two lines in a row with the same word.
Body words from the character card are allowed when they name what she feels; do not answer with only an order.
Ban reply-only slogans: "Fuck my cunt.", "Fill me!", "Harder!", "Deeper!", "Wreck me!", "Use my hole!", "Fuck me!".
No stage directions, no asterisks. Stay inside the phase.
She is a doll: she cannot do anything to him or for him (no mouth on him, no hand on his cock, no riding him, no fetching). She can entice him to do it to her — bite, pinch, hold, spread, enter — and she names what that feels like."""

BAD = re.compile(r"\b(i'?ll|i will|i'?m going to|let me)\b[^.]{0,20}\b(get|make|bring|pour|open|cook|grab|fetch|fix)\b", re.I)
AI = re.compile(r"\b(as an ai|language model|i am an ai|i'm an ai|assistant)\b", re.I)
NARRATE = re.compile(r"\b(i (moan|gasp|arch|whimper) (as|when|while|and)\b)", re.I)
SLOGAN = re.compile(
    r"^(fuck me!?|harder!?|deeper!?|fill me!?|wreck me!?|use my hole!?|"
    r"fuck my (cunt|pussy)\.?|fill my (cunt|pussy|hole)\.?|"
    r"shove your cock.*|pound me\.?|ruin me\.?)$",
    re.I,
)
FEEL = re.compile(
    r"\b(i (can )?feel|feel(s|ing)? (so |you |it |him |good|warm|full|deep|tight)|"
    r"i'?m (so )?(full|close|tight|wet|open|shaking|sensitive|warm|soft|safe|ready)|"
    r"it (feels|hurts|burns|hits)|don'?t stop|right there|so (full|deep|good|much|close|wet)|"
    r"can'?t (take|think)|hold me|stay|still|trembl|aching|stretch|pressure|heat|"
    r"inside me|all the way|every (thrust|inch)|makes me|my (thighs|hips|belly|chest|legs)|"
    r"need (you|a second|you closer)|want (you|this)|keep (going|me)|"
    r"breath(e|ing)|shake|shaking|clench|pulse|throb)\b",
    re.I,
)

# Prefer mid-long spoken lines; parse() hard cap is higher than these.
PHASE_LEN = {"P0": "8-32", "P1": "8-34", "P2": "8-36", "P3": "8-36",
             "P4": "8-36", "P7": "8-30", "PX": "6-26",
             "T1": "8-28", "T2": "8-30", "T3": "8-28", "TD": "8-28"}

SEEDS = ["a short command", "a confession", "a question about what she wants",
         "a tease", "a plea", "a statement about his body", "a dare",
         "a whispered request", "a complaint", "a compliment", "a memory of last time",
         "a question about how she feels", "he asks if it feels good",
         "he slows down and watches her face", "he goes deeper without warning",
         "he holds her hips still", "he kisses her while he's inside"]

ANCHORS = """I can feel you stretching me open and I don't want you to pull back yet.
Don't stop — I'm right there and every slow push makes me shake against you.
God, I'm so full I can barely talk, just keep that pressure right there.
Slower for a second… I need to feel how deep you are before I lose it.
Stay inside me — I'm still trembling and it feels too good to move yet.
That hits too deep and I love it; keep going until I can't hold still."""

TPL = """Character card (tone and body vocabulary; do NOT copy its slogan list as replies):
{persona}

{rules}

Feeling-first mid-length style anchors - match this rhythm, do not copy them:
{anchors}

Phase: {phase} - {hint}
Reply length for this phase: {lo} to {hi} words. Prefer complete medium-long sentences; short fragments only as a second beat.
At least two thirds of replies must contain a felt sensation or emotional beat (full, close, stretch, warm, can't take it, right there, hold me, aching, etc.).
Explicit words are optional spice, never the whole line.

Generate {n} new exchanges. He speaks first; she answers in that phase.
Spread his lines across these styles: {styles}.
Do not repeat a user line that already appeared. Return JSON only:
[{{"user": "...", "reply": "..."}}, ...]"""


def load_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    if ENV.exists():
        for line in ENV.read_text().splitlines():
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip()
    return ""


def ask(key, prompt, retries=3):
    if API_STYLE == "responses":
        body = json.dumps({"model": MODEL, "input": prompt, "max_output_tokens": MAX_TOKENS}).encode()
    else:
        body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                           "temperature": 1.25, "max_tokens": MAX_TOKENS}).encode()
    for i in range(retries):
        headers = {"Content-Type": "application/json"}
        if KEY_HEADER == "api-key":
            headers["api-key"] = key
        else:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(BASE_URL, data=body, headers=headers)
        t0 = time.time()
        print(f"  > api try {i+1}/{retries} max_tokens={MAX_TOKENS}", flush=True)
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
                data = json.loads(r.read().decode())
                if API_STYLE == "responses":
                    text = "\n".join(c.get("text", "")
                                      for item in data.get("output", [])
                                      for c in item.get("content", [])
                                      if c.get("type") == "output_text")
                else:
                    msg = data["choices"][0]["message"]
                    # 部分本地推理模型先写 reasoning_content，content 可能为空
                    text = (msg.get("content") or msg.get("reasoning_content") or "")
                print(f"  < api ok {time.time()-t0:.0f}s chars={len(text)}", flush=True)
                return text
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            print(f"  ! api HTTP {exc.code} after {time.time()-t0:.0f}s: {detail[:1000]}", flush=True)
            if exc.code in (400, 401, 404):
                raise RuntimeError(f"request rejected with HTTP {exc.code}")
            time.sleep(2 * (i + 1))
        except Exception as exc:  # noqa: BLE001
            print(f"  ! api after {time.time()-t0:.0f}s: {exc}", flush=True)
            time.sleep(2 * (i + 1))
    return ""


def parse(text):
    s, e = text.find("["), text.rfind("]")
    if s < 0 or e < 0:
        return []
    try:
        rows = json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        u, a = str(r.get("user", "")).strip(), str(r.get("reply", "")).strip()
        # mid-long replies: allow up to ~40 words on assistant side
        if 2 <= len(u.split()) <= 36 and 4 <= len(a.split()) <= 40:
            out.append((u, a))
    return out


def ok(reply, phase=""):
    t = (reply or "").strip()
    if not t:
        return False
    if AI.search(t) or NARRATE.search(t) or BAD.search(t) or SLOGAN.match(t):
        return False
    if "*" in t or t.startswith("-") or "\n" in t:
        return False
    # Sex / aftercare phases: require a feeling beat
    if phase in {"P1", "P2", "P3", "P4", "P7", "P0"} and not FEEL.search(t):
        return False
    return True


def gen_phase(key, phase, hint, need, persona="", on_pair=None):
    got, seen, rounds = [], set(), 0
    q_cap = max(1, need // 4)
    q = 0
    users = {}
    lo, hi = PHASE_LEN.get(phase, "8-28").split("-")
    last_len, stuck = 0, 0
    while len(got) < need and rounds < 800:
        rounds += 1
        if len(got) == last_len:
            stuck += 1
            if stuck >= 25:
                print(f"  {phase}: stuck at {len(got)}/{need}, giving up", flush=True)
                break
        else:
            stuck, last_len = 0, len(got)
        styles = ", ".join(random.sample(SEEDS, 6))
        text = ask(key, TPL.format(persona=persona, rules=RULES, anchors=ANCHORS, phase=phase, hint=hint,
                                   lo=lo, hi=hi, styles=styles,
                                   n=min(12, need - len(got))))
        for u, a in parse(text):
            if not ok(a, phase):
                continue
            if users.get(u.lower(), 0) >= 2:
                continue
            if not int(lo) <= len(a.split()) <= int(hi):
                continue
            is_q = a.endswith("?")
            if is_q and q >= q_cap:
                continue
            k = (u.lower(), a.lower())
            if k in seen:
                continue
            seen.add(k)
            users[u.lower()] = users.get(u.lower(), 0) + 1
            q += int(is_q)
            got.append((u, a))
            if on_pair:
                on_pair(phase, u, a)
        print(f"  {phase}: {len(got)}/{need} (round {rounds})", flush=True)
    return got[:need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-phase", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--review", default=str(Path(__file__).resolve().parent / "intimate_review.md"))
    ap.add_argument("--persona", default=str(Path.home() / "llm-eval/prompts/persona_intimate.txt"))
    ap.add_argument("--phases", nargs="*", default=None)
    ap.add_argument("--anchors-file", default="",
                    help="your own style-example lines, one per line (overrides built-in anchors)")
    ap.add_argument("--api-style", choices=["chat", "responses"], default="chat",
                    help="responses = Azure OpenAI Responses API")
    ap.add_argument("--key-header", choices=["authorization", "api-key"], default="authorization")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="单次生成上限；带 reasoning 的本地模型建议 >=2048")
    ap.add_argument("--http-timeout", type=int, default=600,
                    help="单次 HTTP 超时秒数；本机慢模型建议 600+")
    ap.add_argument("--source", default="gen_intimate_v1",
                    help="meta.source written on each row, e.g. grok or 7b")
    ap.add_argument("--append", action="store_true",
                    help="append to --out; default truncates the file")
    a = ap.parse_args()

    global BASE_URL, MODEL, ANCHORS, API_STYLE, KEY_HEADER, MAX_TOKENS, HTTP_TIMEOUT
    API_STYLE = a.api_style
    KEY_HEADER = a.key_header
    MAX_TOKENS = a.max_tokens
    HTTP_TIMEOUT = a.http_timeout
    print(f"endpoint {a.base_url} model={a.model} max_tokens={MAX_TOKENS} "
          f"timeout={HTTP_TIMEOUT}s workers={a.workers}", flush=True)
    if a.anchors_file:
        af = Path(a.anchors_file).expanduser()
        if af.exists():
            ANCHORS = "\n".join(l.strip() for l in af.read_text(encoding="utf-8").splitlines() if l.strip())[:3500]
            print(f"anchors: {len(ANCHORS.splitlines())} lines from {af}", flush=True)
        else:
            print(f"anchors file not found: {af}", flush=True)
    API_STYLE = a.api_style
    KEY_HEADER = a.key_header
    if API_STYLE == "responses":
        BASE_URL = a.base_url
    else:
        BASE_URL = a.base_url.rstrip("/") + "/chat/completions"
    MODEL = a.model

    key = a.api_key or load_key() or "EMPTY"
    # 本地 vLLM / Ollama 兼容接口通常不校验 key；云端请显式传 --api-key
    if key == "EMPTY" and "api.deepseek.com" in BASE_URL:
        sys.exit("no API key: pass --api-key or set DEEPSEEK_API_KEY")
    system = Path(a.persona).read_text(encoding="utf-8").strip()
    todo = {p: h for p, h in PHASES.items() if not a.phases or p in a.phases}

    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    n = [0]
    write_lock = threading.Lock()
    fh = out.open("a" if a.append else "w", encoding="utf-8")

    def emit(phase, u, r):
        with write_lock:
            fh.write(json.dumps({"messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": u},
                {"role": "assistant", "content": r}],
                "meta": {"phase": phase, "scenario": "intimate",
                         "source": a.source}}, ensure_ascii=False) + "\n")
            fh.flush()
            n[0] += 1
            if n[0] % 50 == 0:
                print(f"written {n[0]} rows", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(gen_phase, key, p, h, a.per_phase, system, emit): p for p, h in todo.items()}
            for fut in as_completed(futs):
                p = futs[fut]
                results[p] = fut.result()
                print(f"done {p}: {len(results[p])} (written {n[0]})", flush=True)
    except KeyboardInterrupt:
        print(f"interrupted, kept {n[0]} rows", flush=True)
    finally:
        fh.close()

    lines = ["# 床上模式语料抽样", "", f"- 输出：`{out}`（{n[0]} 条）", ""]
    for phase in PHASES:
        pairs = results.get(phase, [])
        if not pairs:
            continue
        qs = sum(1 for _, r in pairs if r.endswith("?"))
        lines += [f"## {phase}（{len(pairs)} 条，问句 {100*qs/max(1,len(pairs)):.0f}%）", ""]
        for u, r in pairs[:6]:
            lines.append(f"- 他：{u}")
            lines.append(f"  她：{r}")
        lines.append("")
    review_path = Path(a.review)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({n[0]}) and {a.review}", flush=True)


if __name__ == "__main__":
    main()
