"""Teacher-generated dictation pairs (developer + everyday), for any OpenAI-compatible endpoint.

Works with llama-server on the Mac or vLLM on Colab:
  python -m quill.data.teacher plan            # write data/teacher/scenarios.jsonl (deterministic grid)
  python -m quill.data.teacher run --url http://127.0.0.1:8080/v1 --model teacher --workers 8 [--limit N]
  python -m quill.data.teacher verify          # guard + identifier checks -> data/teacher/{train,val}.jsonl
Resumable: `run` skips scenario ids already in data/teacher/raw.jsonl.

The teacher writes, per scenario, a batch of dictations. For each one it returns
  spoken   - what the speech recognizer typed (no punctuation, spoken technical terms, fillers per style)
  minimal  - the SAME words as spoken, with punctuation and capitals only
  written  - the faithful written form for the requested output form (Balanced): fillers and false starts
             resolved, identifiers in their written form, nothing added or summarized
  spellings- the technical terms/names a user vocabulary would plausibly contain for this text
"""

import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import re
import urllib.request

from quill.check.guard import SCRIPT_OF_LANG, _script, check, norm_words
from quill.check.translit import latinize_input
from quill.data.lexicon import entries, verbalize

NATIVE_INDIC = {"hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "ur"}

LANGS = {
    "en": "English",
    "hinglish": "Hinglish (Hindi-English code-mixed, Latin script as typed on phones)",
    "hi": "Hindi (Devanagari)",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi (Gurmukhi)",
    "or": "Odia",
    "ur": "Urdu",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese (Brazil)",
    "nl": "Dutch",
    "pl": "Polish",
    "ru": "Russian",
    "ja": "Japanese",
    "tanglish": "Tanglish (Tamil-English code-mixed, Latin script as typed on phones)",
}
SMALL = {"nl", "pl", "ru", "ja", "tanglish"}  # half-size slices
SCRIPT_NOTE = {
    "hinglish": "Write Hindi words in Latin script and English words in English, the way Indians type on WhatsApp.",
    "tanglish": "Write Tamil words in Latin script and English words in English, the way Tamil speakers type on WhatsApp.",
    "ja": "`spoken` has no punctuation and no spaces, like Japanese recognizer output; write technical terms in Latin script in `written`.",
    "default_indic": (
        "The recognizer writes English technical words inside {lang} speech in {lang} script "
        "(e.g. API as a transliteration). In `written`, write technical terms, product names and code "
        "identifiers in Latin script with their correct spelling; keep everything else in {lang} script."
    ),
}
SETTINGS = {
    "dev": [
        "instructions to an AI coding agent about a change in a codebase",
        "a git commit message describing a fix",
        "a pull-request review comment",
        "a bug report with steps to reproduce",
        "a daily stand-up update in a team chat",
        "a Slack message to a teammate about a failing build or deployment",
        "a note about terminal commands, file paths, ports or versions to remember",
        "explaining an API, database or cloud setup to a colleague",
        "a question to a senior developer about an error message",
        "planning a sprint task or estimating work",
    ],
    "everyday": [
        "a WhatsApp message to family",
        "a reply to a friend making weekend plans",
        "a work email to a manager",
        "an email to a client about a delay",
        "a personal to-do or reminder note",
        "a shopping list said aloud",
        "meeting notes with action items",
        "a message about a payment, bill or bank transfer",
        "booking a doctor appointment or travel",
        "a short status update to a landlord or neighbour",
    ],
}
STYLES = {
    "clean": "speaks fluently in complete sentences",
    "rambling": "uses the hesitation fillers natural for the language (e.g. um/uh, matlab, äh, euh) and repeats a word or two",
    "repair": "changes their mind once mid-sentence with an explicit correction (e.g. 'on Tuesday no Wednesday')",
    "terse": "speaks in short clipped fragments",
}
INTENTS = {
    "verbatim": "Preserve the dictated wording and order.",
    "note": "Use ordinary note punctuation. Preserve every detail and its order; do not summarize or add headings.",
    "message": "Use ordinary message punctuation. Do not invent greetings, recipients, sign-offs, or facts.",
    "technical": "Preserve code, filenames and identifiers exactly unless an unambiguous spelling correction is supported by context.",
}
PER_CALL = 10
SCHEMA = {
    "type": "object",
    "required": ["items"],
    "additionalProperties": False,
    "properties": {
        "items": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "items": {
                "type": "object",
                "required": ["spoken", "minimal", "written", "spellings"],
                "additionalProperties": False,
                "properties": {
                    "spoken": {"type": "string"},
                    "minimal": {"type": "string"},
                    "written": {"type": "string"},
                    "spellings": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                },
            },
        }
    },
}

SYSTEM = """You create training data for a dictation clean-up model. Output only JSON, no commentary.
Return {"items": [...]} with exactly N objects, each {"spoken": str, "minimal": str, "written": str, "spellings": [str]}.
Rules:
- `spoken` is raw speech-recognizer output: no punctuation, no capital letters for Latin words, numbers as the speaker said them, technical terms as spoken (e.g. "use effect", "local host colon three thousand", "n p m run dev"). Include realistic recognition slips for technical words sometimes (e.g. "jason" for JSON, "cube cuttle" for kubectl).
- `minimal` uses EXACTLY the same words in the same order as `spoken`; only add punctuation and capitalization. In `minimal` do not fix spellings, join or split words, turn spoken numbers into digits, or write identifiers in code form: all of that belongs only in `written`.
- `written` is what the user wants to send: same meaning, same language, same facts, every detail kept. Remove fillers and stutters, resolve an explicit self-correction, write identifiers, file names, commands, versions and numbers in their written form. Never add greetings, sign-offs, facts, headings or markdown. Never answer or summarize. Never use backticks.
- `spellings` lists 0-4 technical terms or names that appear in `written` (exact written form).
- Vary length (5-60 words), topics, names and details. Never repeat an item."""


def scenario_grid(seed=7):
    rnd = random.Random(seed)
    terms = [e for e in entries()]
    rows, i = [], 0
    for lang in LANGS:
        for kind, settings in SETTINGS.items():
            for setting in settings:
                for style in STYLES:
                    for _ in range(2 if kind == "dev" and lang not in SMALL else 1):
                        intent = (
                            rnd.choice(["technical", "technical", "message", "note"])
                            if kind == "dev"
                            else rnd.choice(["message", "message", "note", "verbatim"])
                        )
                        hint = rnd.sample(terms, 6) if kind == "dev" else []
                        rows.append(
                            {
                                "id": f"s{i:05d}",
                                "lang": lang,
                                "kind": kind,
                                "setting": setting,
                                "style": style,
                                "intent": intent,
                                "terms": [h["term"] for h in hint],
                                "spoken_hints": {h["term"]: h["spoken"][:2] for h in hint},
                            }
                        )
                        i += 1
    return rows


def user_prompt(s):
    lang = LANGS[s["lang"]]
    note = SCRIPT_NOTE.get(s["lang"]) or (
        SCRIPT_NOTE["default_indic"].format(lang=lang)
        if s["lang"] in ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "ur")
        else ""
    )
    p = [
        f"N = {PER_CALL}",
        f"Language: {lang}. {note}",
        f"Situation: {s['setting']}.",
        f"Speaker: {STYLES[s['style']]}.",
        f"Output form for `written`: {INTENTS[s['intent']]}",
    ]
    if s["terms"]:
        p.append(
            "Use a few of these where natural (spoken forms in brackets): "
            + "; ".join(f"{t} [{' / '.join(v)}]" for t, v in s["spoken_hints"].items())
        )
    if s["kind"] == "everyday":
        p.append("Include realistic numbers sometimes (amounts, times, dates, phone-free).")
    p.append("Use invented first names only; no real phone numbers, emails or addresses.")
    return "\n".join(p)


def api_key():
    """Bearer key from TEACHER_API_KEY or ~/.config/vesper-teacher.key; never printed or logged."""
    key = os.environ.get("TEACHER_API_KEY", "")
    path = os.path.expanduser("~/.config/vesper-teacher.key")
    if not key and os.path.exists(path):
        key = open(path).read().strip()
    return key


def call(url, model, s, timeout=600, opts=None):
    opts = opts or {}
    body = {
        "model": model,
        "temperature": 0.9,
        "top_p": 0.95,
        "max_tokens": 4096,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(s)}],
    }
    body["response_format"] = (
        {"type": "json_object"}
        if opts.get("no_schema")
        else {"type": "json_schema", "json_schema": {"name": "items", "strict": True, "schema": SCHEMA}}
    )
    if not opts.get("no_template_kwargs"):
        body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
    if opts.get("reasoning_none"):  # LM Studio ignores chat_template_kwargs; this field turns thinking off there
        body["reasoning_effort"] = "none"
    headers = {"Content-Type": "application/json"}
    if api_key():
        headers["Authorization"] = "Bearer " + api_key()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    out = json.load(urllib.request.urlopen(req, timeout=timeout))
    text = out["choices"][0]["message"]["content"]
    return json.loads(text[text.find("{") : text.rfind("}") + 1])["items"], out.get("usage", {})


def cmd_plan(_):
    os.makedirs("data/teacher", exist_ok=True)
    rows = scenario_grid()
    with open("data/teacher/scenarios.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter((r["kind"]) for r in rows)
    print(len(rows), "scenarios x", PER_CALL, "items =", len(rows) * PER_CALL, "dictations |", dict(c))


def cmd_run(a):
    scen = [json.loads(line) for line in open("data/teacher/scenarios.jsonl")]
    done = set()
    if os.path.exists("data/teacher/raw.jsonl"):
        done = {json.loads(line)["scenario"]["id"] for line in open("data/teacher/raw.jsonl")}
    todo = [s for s in scen if s["id"] not in done]
    rank = collections.Counter()  # interleave languages so early output covers all of them
    order = []
    for s in todo:
        order.append((rank[s["lang"]], s["id"], s))
        rank[s["lang"]] += 1
    todo = [s for _, _, s in sorted(order, key=lambda x: (x[0], x[1]))][: a.limit or None]
    print(len(done), "done,", len(todo), "to do", flush=True)
    with open("data/teacher/raw.jsonl", "a") as out, cf.ThreadPoolExecutor(a.workers) as ex:
        opts = {
            "no_schema": a.no_schema,
            "no_template_kwargs": a.no_template_kwargs,
            "reasoning_none": a.reasoning_none,
        }
        futs = {ex.submit(call, a.url, a.model, s, 600, opts): s for s in todo}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            s = futs[fut]
            try:
                items, usage = fut.result()
            except Exception as e:  # keep going; failed scenarios are retried on the next run
                print("ERR", s["id"], type(e).__name__, str(e)[:120], flush=True)
                continue
            out.write(json.dumps({"scenario": s, "items": items, "usage": usage}, ensure_ascii=False) + "\n")
            out.flush()
            if n % 20 == 0:
                print(n, "/", len(todo), flush=True)


LATIN_TECH = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._:/-][A-Za-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z0-9]*")


def spoken_view(text):
    """Map written identifiers back to a spoken-like form so the Balanced edit budget is fair to code terms."""
    return LATIN_TECH.sub(lambda m: verbalize(m.group(0)), text)


# spoken operator words glued into code form inside `minimal` ("Users-Slash-Router.dot-TS")
GLUED_OPERATOR = re.compile(r"(?i)[-./_](?:dot|slash|underscore|colon)\b|\b(?:dot|slash|underscore|colon)[-./_]\w")


def foreign_script(text, lang):
    """Letters from a script the language never uses (a low-bit teacher leaks Chinese into Hindi, Telugu into Tamil)."""
    ok = {SCRIPT_OF_LANG[lang], "LATIN"} | ({"FULLWIDTH"} if lang == "ja" else set())
    return sorted({sc for sc in (_script(c) for c in text if c.isalpha()) if sc and sc not in ok})


_ROMAN = {}


def roman_indic():
    """Romanized Hindi/Urdu/Punjabi words (Hinglish web text minus English words), cached to data/teacher/.

    A low-bit teacher sometimes writes native words in Latin inside Indic-script text ("galat", "karna");
    only technical terms belong in Latin there."""
    if "set" not in _ROMAN:
        path = "data/teacher/roman_indic.txt"
        if not os.path.exists(path):
            english = {w.strip().lower() for w in open("/usr/share/dict/words")}
            en, hing = collections.Counter(), collections.Counter()
            for line in open("raw/chunks.jsonl"):
                r = json.loads(line)
                if r["lang"] == "en":
                    en.update(w.lower() for w in re.findall(r"[A-Za-z]+", r["text"]))
            english |= {w for w, c in en.items() if c >= 2} | {
                w.lower() for e in entries() for w in re.findall(r"[A-Za-z]+", e["term"])
            }
            for line in open("raw/fineweb2/hinglish.jsonl"):
                hing.update(w.lower() for w in re.findall(r"[A-Za-z]+", json.loads(line)["text"]))
            words = sorted(w for w, c in hing.items() if c >= 5 and len(w) >= 3 and w not in english)
            open(path, "w").write("\n".join(words))
            _ROMAN["english"] = english
        _ROMAN["set"] = set(open(path).read().split())
    return _ROMAN["set"]


GLUED_UM = re.compile(
    r"\b([a-z]{4,})um\b"
)  # Tanglish-style suffix glued to an English stem ("checkum") in Tamil script


def romanized_native(text):
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    hits = [w for w in words if w in roman_indic()]
    hits += [
        m.group(0)
        for m in GLUED_UM.finditer(text.lower())
        if m.group(0) not in roman_indic()
        and len(m.group(1)) >= 4
        and m.group(1)
        in (
            "check",
            "logic",
            "export",
            "interval",
            "fix",
            "test",
            "file",
            "code",
            "config",
            "build",
            "error",
            "commit",
            "deploy",
        )
    ]
    return hits


def recognizer_view(minimal, lang, key):
    """The recognizer input derived from `minimal` (rule-data speechify), deterministic per item."""
    from quill.data.rules import speechify

    state = random.getstate()
    random.seed(key)
    try:
        return speechify(minimal, lang)
    finally:
        random.setstate(state)


def verify_item(lang, intent, it, known_terms):
    """Returns ((input, minimal, written), []) or (None, [reason]).

    When the teacher's `spoken` and `minimal` differ in words (it normalised spellings, joined words or wrote digits),
    the input is derived from `minimal` instead, so the Minimal pair is word-exact by construction."""
    g = lang
    spoken, minimal, written = (it.get(k, "").strip() for k in ("spoken", "minimal", "written"))
    if not (spoken and minimal and written):
        return None, ["missing"]
    for name, text in (("minimal", minimal), ("written", written)):
        bad = foreign_script(text, g)
        if bad:
            return None, [f"{name}:script-" + "-".join(bad)]
    if GLUED_OPERATOR.search(minimal):
        return None, ["minimal:glued-operator"]
    if g in NATIVE_INDIC and romanized_native(minimal + " " + written):
        return None, ["romanized:" + romanized_native(minimal + " " + written)[0]]
    if check(spoken, minimal, g, "minimal"):
        spoken = recognizer_view(minimal, g, minimal)
        bad = check(spoken, minimal, g, "minimal")
        if bad:
            return None, ["minimal:" + "+".join(bad)]
    compare = spoken
    if g in NATIVE_INDIC:  # native-script tech terms in the input may be written in Latin in the target
        compare, _ = latinize_input(spoken, written)
    bad = [b for b in check(spoken_view(compare), spoken_view(written), g, "balanced")]
    if bad:
        return None, ["written:" + "+".join(bad)]
    if "`" in written or written.count("\n") > 3:
        return None, ["markdown"]
    # every Latin identifier in `written` must be traceable to the spoken words or the vocabulary
    sp = " ".join(norm_words(compare, g))
    for tok in LATIN_TECH.findall(written):
        v = verbalize(tok)
        if (
            v not in sp
            and tok.lower() not in sp
            and " ".join(norm_words(tok, g)) not in sp
            and tok not in known_terms
            and tok not in it.get("spellings", [])
        ):
            return None, ["identifier:" + tok]
    return (spoken, minimal, written), []


def cmd_verify(_):
    known = {e["term"] for e in entries()}
    rng = random.Random(11)
    rows, why = [], collections.Counter()
    for line in open("data/teacher/raw.jsonl"):
        r = json.loads(line)
        s = r["scenario"]
        for it in r["items"]:
            ok, reasons = verify_item(s["lang"], s["intent"], it, known)
            if not ok:
                why[reasons[0].split(":")[0] + ":" + reasons[0].split(":")[-1][:20]] += 1
                continue
            spoken, minimal, written = ok
            spellings = [t for t in it.get("spellings", []) if isinstance(t, str)][:4]
            if rng.random() < 0.5:  # decoys the model must not insert
                spellings += rng.sample(sorted(known - set(spellings)), rng.randint(1, 4))
            rng.shuffle(spellings)
            base = {"lang": s["lang"], "source": "teacher", "kind": s["kind"], "style": s["style"], "input": spoken}
            rows.append(
                {
                    **base,
                    "task": "teacher_minimal",
                    "preset": "minimal",
                    "intent": "verbatim",
                    "spellings": spellings if rng.random() < 0.3 else [],
                    "target": minimal,
                }
            )
            rows.append(
                {
                    **base,
                    "task": "teacher_written",
                    "preset": "balanced",
                    "intent": s["intent"],
                    "spellings": spellings,
                    "target": written,
                }
            )
    # drop exact duplicates and stray backticks; split by input so both pairs of a dictation land on one side
    seen, uniq = set(), []
    for r in rows:
        k = (r["task"], r["input"], r["target"])
        if k not in seen and "`" not in r["target"]:
            seen.add(k)
            uniq.append(r)
    rows = uniq
    inputs = sorted({r["input"] for r in rows})
    rng.shuffle(inputs)
    val_in = set(inputs[: max(150, len(inputs) // 50)])
    parts = {"val": [r for r in rows if r["input"] in val_in], "train": [r for r in rows if r["input"] not in val_in]}
    rng.shuffle(parts["val"])
    rng.shuffle(parts["train"])
    for name, part in parts.items():
        with open(f"data/teacher/{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("kept pairs", len(rows), "| rejected", sum(why.values()), why.most_common(12))


def cmd_topup(a):
    """Append extra scenarios for thin languages, sized from each language's measured yield (kept per scenario)."""
    scen = [json.loads(line) for line in open("data/teacher/scenarios.jsonl")]
    kept = collections.Counter()
    for name in ("train", "val"):
        for line in open(f"data/teacher/{name}.jsonl"):
            r = json.loads(line)
            if r["task"] == "teacher_written":
                kept[r["lang"]] += 1
    per_lang = collections.Counter(s["lang"] for s in scen)
    pool = [r for r in scenario_grid(seed=a.seed)]
    rnd = random.Random(a.seed)
    rows, start = [], len([s for s in scen if s["id"].startswith("t")])
    for lang in a.langs:
        target = a.target_small if lang in SMALL else a.target
        rate = kept[lang] / per_lang[lang]
        need = max(0, round((target - kept[lang]) / rate * 1.1))
        cands = [r for r in pool if r["lang"] == lang]
        for _ in range(need):
            r = dict(rnd.choice(cands))
            hint = rnd.sample(list(entries()), 6) if r["kind"] == "dev" else []
            r.update(
                id=f"t{start + len(rows):05d}",
                terms=[h["term"] for h in hint],
                spoken_hints={h["term"]: h["spoken"][:2] for h in hint},
            )
            rows.append(r)
        print(f"{lang}: kept {kept[lang]}, {rate:.2f}/scenario, target {target} -> {need} scenarios")
    with open("data/teacher/scenarios.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "scenarios appended")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8080/v1")
    r.add_argument("--model", default="teacher")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--no-schema", action="store_true", help="json_object instead of json_schema")
    r.add_argument("--no-template-kwargs", action="store_true", help="omit vLLM chat_template_kwargs")
    r.add_argument("--reasoning-none", action="store_true", help="send reasoning_effort=none (LM Studio)")
    sub.add_parser("verify")
    t = sub.add_parser("topup")
    t.add_argument("langs", nargs="+")
    t.add_argument("--target", type=int, default=600, help="kept dictations for a full-size language")
    t.add_argument("--target-small", type=int, default=500, help="kept dictations for a half-size language")
    t.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "verify": cmd_verify, "topup": cmd_topup}[a.cmd](a)
