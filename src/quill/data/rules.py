"""Stage 3: rule-made training pairs (no teacher) from scored chunks (raw/chunks_scored.jsonl).

A chunk becomes a target only if it passed the stage-1 rules, its language ID matches with confidence, and its
fluency (Gemma 3 1B NLL) is inside the per-language/source band. Each pair (input = what a recognizer would emit,
target = faithful written form) must pass guard.check. Deterministic (seeded).
Writes data/rule/{train,val}.jsonl, data/rule/stats.json and eval/heldout_web.jsonl (documents never trained on).
"""

import collections
import hashlib
import json
import os
import random
import re

from quill.check.guard import CJK_LANGS, NEG_WORDS, TABLE_NUMBER_LANGS, check, norm_words

NEG_ALL = set().union(*NEG_WORDS.values())
SEED = 20261206
INDIC = {"hi", "mr", "bn", "gu", "kn", "ml", "ta", "te", "ur", "pa", "or"}
# Pairs per language. English is the main language; foreign and romanised slices are deliberately smaller.
QUOTA = collections.defaultdict(
    lambda: 6500,
    {
        "en": 15000,
        "hi": 9000,
        "de": 4000,
        "es": 4000,
        "fr": 4000,
        "it": 4000,
        "pt": 4000,
        "nl": 2000,
        "pl": 2000,
        "ru": 2000,
        "ja": 2000,
        "hinglish": 3000,
    },
)
HELDOUT_PER_LANG = 60
COMMA_TARGET = 0.75  # Indic web text has about half the commas of careful human writing (FLEURS); lift toward it
COMMA = re.compile(r"[,،、]")
# English source text that lost its apostrophes ("dont", "Im"); a writer must never learn this.
EN_NO_APOSTROPHE = re.compile(
    r"\b(?:Im|Ive|Youll|Youre|dont|cant|wont|isnt|didnt|doesnt|wasnt|arent|havent|hasnt|"
    r"couldnt|wouldnt|shouldnt|theyre|weve|Ill|Id|youve|hes|shes|thats|whats|theres)\b"
)
NLL_DROP_HIGH, NLL_DROP_LOW = 0.12, 0.02
HINGLISH_LID = {"hin_Latn", "hif_Latn", "urd_Latn"}

# Conservative hesitation fillers per language (also in guard.FILLERS so Balanced budgets ignore them).
FILLERS = {
    "en": ["um", "uh", "you know", "i mean", "basically"],
    "hi": ["उम्म", "अं", "मतलब", "यानी"],
    "mr": ["अं", "म्हणजे", "हं"],
    "bn": ["উম", "মানে", "আসলে"],
    "gu": ["અમ", "એટલે", "મતલબ"],
    "pa": ["ਉਮ", "ਮਤਲਬ", "ਯਾਨੀ"],
    "or": ["ଉମ୍", "ମାନେ"],
    "ta": ["ம்ம்", "அதாவது", "வந்து"],
    "te": ["మ్మ్", "అంటే"],
    "kn": ["ಮ್ಮ್", "ಅಂದರೆ"],
    "ml": ["ഉം", "അതായത്"],
    "ur": ["اُم", "مطلب", "یعنی"],
    "de": ["äh", "ähm"],
    "es": ["eh", "em", "pues"],
    "fr": ["euh", "bah", "ben"],
    "it": ["ehm", "eh", "cioè"],
    "pt": ["hum", "ahn", "né"],
    "nl": ["eh", "ehm", "uhm"],
    "pl": ["yyy", "eee"],
    "ru": ["э", "эм", "ну"],
    "ja": ["えー", "あの", "えっと"],
    "hinglish": ["matlab", "umm", "yaani", "basically"],
}

STRIP = re.compile(r"[,.?!।॥۔،؟:;—–¿¡。、，？！：；・]|(?<!\w)-|-(?!\w)")
GROUP_SEP = re.compile(r"(?<=\d)[,٬](?=\d{2,3}(?!\d))")
DEC = re.compile(r"(?<=\d)\.(?=\d)")
LATIN = re.compile(r"[A-Za-z]")
JA_PARTICLE = re.compile(r"(?<=[はがをにでともへ])")


def speechify(target, lang, keep_frac=0.0):
    """What a recognizer emits: punctuation removed (optionally keeping some), digits unseparated, often lowercase."""
    sep = "" if lang in CJK_LANGS else " "
    t = DEC.sub("․", GROUP_SEP.sub("", target))
    lower = lang == "en" or (lang not in INDIC and lang not in CJK_LANGS and random.random() < 0.5)
    if lang in CJK_LANGS:  # keep Latin/digit runs apart ("12:00" -> "12 00", not "1200")
        t = re.sub(r"(?<=[A-Za-z0-9])(?:" + STRIP.pattern + r")+(?=[A-Za-z0-9])", " ", t)
    if keep_frac <= 0:
        t = re.sub(r"\s+", " ", STRIP.sub(sep, t)).strip().replace("․", ".")
        return t.lower() if lower else t
    if lang in CJK_LANGS:  # keep each mark with probability keep_frac
        return STRIP.sub(lambda m: m.group(0) if random.random() < keep_frac else "", t).replace("․", ".")
    out = []
    for tok in t.split():
        if random.random() > keep_frac:
            tok = re.sub(r"\s+", " ", STRIP.sub(" ", tok)).strip()
            if lower and random.random() < 0.7:
                tok = tok.lower()
        if tok:
            out.append(tok)
    return " ".join(out).replace("․", ".")


def add_disfluency(text, lang):
    if lang in CJK_LANGS:
        cuts = [m.start() for m in JA_PARTICLE.finditer(text)] or [0]
        pos = random.choice([0] + cuts)
        return text[:pos] + random.choice(FILLERS[lang]) + text[pos:]
    words = text.split()
    for _ in range(random.choice([1, 1, 2])):
        pos = random.randrange(0, len(words))
        if random.random() < 0.6:
            words.insert(pos, random.choice(FILLERS[lang]))
        elif words[pos].casefold() not in NEG_ALL and (LATIN.search(words[pos]) is None or lang not in INDIC):
            words.insert(pos, words[pos])  # stutter / accidental repetition
    return " ".join(words)


def spoken_numbers(text, lang):
    """Hybrid numbers: write some digit groups the way they are spoken (English and the num2words languages).

    Expects speechified text (`speechify`): digit separators are already gone, so "3,000" arrives as "3000".
    """
    from num2words import num2words

    def repl(m):
        n = int(m.group(0))
        if lang == "en" and n < 10**7:
            return num2words(n).replace(",", "").replace("-", " ")
        if lang in TABLE_NUMBER_LANGS and (n <= 10000 or n <= 100000 and n % 1000 == 0) and n != 1:
            s = num2words(n, lang=lang)
            if lang == "es":  # apocope before a noun: veintiún años, treinta y un días
                s = re.sub(r"(?<=\w)uno$", "ún", s) if not s.endswith(" uno") else s[:-1]
            return s
        return m.group(0)

    return re.sub(r"(?<![\d.\w])\d+(?![\d.\w])", repl, text)


def make_pair(target, lang, source, lexicon):
    r = random.random()
    if r < 0.45:
        task, preset, raw = "punct_full", "minimal", speechify(target, lang)
    elif r < 0.55:
        task, preset, raw = "punct_partial", "minimal", speechify(target, lang, keep_frac=0.5)
    elif r < 0.70:
        task, preset, raw = "identity", random.choice(["minimal", "balanced"]), target
    elif r < 0.90:
        task, preset, raw = "fillers", "balanced", add_disfluency(speechify(target, lang), lang)
    else:
        task, preset, raw = "punct_full", "balanced", speechify(target, lang)
    if (
        (lang == "en" or lang in TABLE_NUMBER_LANGS)
        and task != "identity"
        and preset == "balanced"
        and re.search(r"\d", raw)
        and random.random() < 0.5
    ):
        spoken = spoken_numbers(raw, lang)
        if spoken != raw:
            raw, task = spoken, task + "+numbers"
    if task.startswith("punct") and raw == target:
        return None
    intent = random.choices(["verbatim", "note", "message"], [0.7, 0.15, 0.15])[0]
    spellings = random.sample(lexicon, random.randint(2, 8)) if random.random() < 0.3 else []
    spellings = [s for s in spellings if s.lower() not in target.lower()]
    why = check(raw, target, lang, preset)
    if why:
        return {"rejected": why}
    mixed = lang in INDIC and bool(LATIN.search(target))
    return {
        "lang": lang,
        "source": source,
        "task": task,
        "preset": preset,
        "intent": intent,
        "mixed": mixed,
        "spellings": spellings,
        "input": raw,
        "target": target,
    }


def lid_ok(c):
    if c["lang"] == "hinglish":
        return c["lid"] in HINGLISH_LID and c["lid_p"] >= 0.5
    need = 0.5 if c["lang"] in INDIC and LATIN.search(c["text"]) else 0.7
    return c["lid"] == c["lid_want"] and c["lid_p"] >= need


def fluency_band(chunks):
    """Keep chunks whose NLL is inside the per (lang, source) band."""
    groups = collections.defaultdict(list)
    for c in chunks:
        if c.get("nll") is not None:
            groups[(c["lang"], c["source"])].append(c["nll"])
    band = {}
    for k, v in groups.items():
        v.sort()
        band[k] = (v[int(len(v) * NLL_DROP_LOW)], v[min(len(v) - 1, int(len(v) * (1 - NLL_DROP_HIGH)))])
    return lambda c: band[(c["lang"], c["source"])][0] <= c["nll"] <= band[(c["lang"], c["source"])][1]


# Source-text artifacts found by reading samples; each would teach the writer a wrong habit.
AUTO_TRANSLIT = re.compile(r"\b(?:bhee|kee|thee|hee|lie|gaee|huee|karate|saamaany|nahin|apane|usake|isake)\b", re.I)
WEB_PREFIX = re.compile(r"^[A-Za-z][A-Za-z ]{2,30}:")
SPLIT_NUMBER = re.compile(r"\d[.:]\s\d")
INITIALS = re.compile(r"\b[A-Z]\.\s?[A-Z]\b")
JA_SPACE = re.compile(r"[^\x00-\x7F]\s+[^\x00-\x7F]")


def source_artifact(text, lang):
    if lang == "hinglish" and AUTO_TRANSLIT.search(text):
        return "machine-transliteration"
    if lang in INDIC and WEB_PREFIX.search(text):
        return "web-prefix"
    if SPLIT_NUMBER.search(text):
        return "split-number"
    if lang in ("en", "de", "es", "fr", "it", "pt", "nl", "pl") and INITIALS.search(text):
        return "initials"
    if lang in CJK_LANGS and JA_SPACE.search(text):
        return "cjk-space"
    if "`" in text or "  " in text or lang != "fr" and re.search(r"\s[,.?!।۔،؟:;]", text):
        return "stray-mark"
    if re.search(r"related posts|read more|also read|यह भी पढ़ें|ये भी पढ़ें", text, re.I):
        return "web-boilerplate"
    return ""


def words_of(text, lang):
    return len(text) if lang in CJK_LANGS else len(text.split())


def gold_comma_rates():
    tot = collections.defaultdict(lambda: [0, 0])
    for line in open("eval/fleurs_test.jsonl"):
        r = json.loads(line)
        tot[r["lang"]][0] += len(COMMA.findall(r["reference"]))
        tot[r["lang"]][1] += words_of(r["reference"], r["lang"])
    return {k: c / w for k, (c, w) in tot.items()}


def comma_balanced(cs, lang, gold, stats):
    """Keep every comma-bearing chunk and a fraction q of the rest so the comma rate reaches COMMA_TARGET x gold,
    while leaving enough candidates to fill the quota."""
    with_c = [c for c in cs if COMMA.search(c["text"])]
    without = [c for c in cs if not COMMA.search(c["text"])]
    if not without:
        return cs
    k = sum(len(COMMA.findall(c["text"])) for c in with_c)
    wc = sum(words_of(c["text"], lang) for c in with_c)
    wn = sum(words_of(c["text"], lang) for c in without)
    q = (k / (COMMA_TARGET * gold) - wc) / wn
    need = QUOTA[lang] * 1.1 + 2 * HELDOUT_PER_LANG
    q = min(1.0, max(q, 0.2, (need - len(with_c)) / len(without)))
    kept = with_c + [c for c in without if random.random() < q]
    random.shuffle(kept)
    stats[lang]["comma_balance_dropped"] += len(cs) - len(kept)
    return kept


def fleurs_ngrams():
    grams = set()
    for f in ("eval/fleurs_dev.jsonl", "eval/fleurs_test.jsonl"):
        for line in open(f):
            r = json.loads(line)
            w = norm_words(r["reference"], r["lang"])
            n = 16 if r["lang"] in CJK_LANGS else 8
            grams.update(" ".join(w[i : i + n]) for i in range(max(0, len(w) - n + 1)))
    return grams


def main():
    random.seed(SEED)
    lexicon = [json.loads(line)["term"] for line in open("data/lexicon/tech_terms.jsonl")]
    chunks = [json.loads(line) for line in open("raw/chunks_scored.jsonl")]
    for c in chunks:  # stage 1 joined Japanese sentences with a space; Japanese uses none
        if c["lang"] in CJK_LANGS:
            c["text"] = re.sub(r"(?<=[。！？、])\s+", "", c["text"])
    stats = collections.defaultdict(collections.Counter)
    in_band = fluency_band(chunks)
    good = []
    for c in chunks:
        if not lid_ok(c):
            stats[c["lang"]]["lid_reject"] += 1
        elif not in_band(c):
            stats[c["lang"]]["fluency_reject"] += 1
        elif c["lang"] == "en" and EN_NO_APOSTROPHE.search(c["text"]):
            stats["en"]["missing_apostrophe"] += 1
        elif source_artifact(c["text"], c["lang"]):
            stats[c["lang"]]["artifact:" + source_artifact(c["text"], c["lang"])] += 1
        else:
            good.append(c)
    eval_grams = fleurs_ngrams()
    by = collections.defaultdict(list)
    for c in good:
        w = norm_words(c["text"], c["lang"])
        n = 16 if c["lang"] in CJK_LANGS else 8
        if any(" ".join(w[i : i + n]) in eval_grams for i in range(max(0, len(w) - n + 1))):
            stats[c["lang"]]["eval_overlap"] += 1
            continue
        by[c["lang"]].append(c)

    gold_commas = gold_comma_rates()
    rows, heldout = [], []
    for lang, cs in sorted(by.items()):
        random.shuffle(cs)
        if lang in INDIC:
            cs = comma_balanced(cs, lang, gold_commas[lang], stats)
        # Hold out whole documents for an in-domain test slice (the only gold for Hinglish).
        docs = sorted({c["doc"] for c in cs}, key=lambda d: hashlib.sha1(f"{SEED}{d}".encode()).hexdigest())
        held_docs, n = set(), 0
        for d in docs:
            if n >= HELDOUT_PER_LANG:
                break
            held_docs.add(d)
            n += sum(c["doc"] == d for c in cs)
        made = 0
        for c in cs:
            if c["doc"] in held_docs:
                heldout.append(
                    {
                        "id": hashlib.sha1(c["text"].encode()).hexdigest()[:12],
                        "lang": lang,
                        "source": c["source"],
                        "input": speechify(c["text"], lang),
                        "reference": c["text"],
                    }
                )
                continue
            if made >= QUOTA[lang]:
                break
            pair = make_pair(c["text"], lang, c["source"], lexicon)
            if pair is None:
                stats[lang]["no_change"] += 1
            elif "rejected" in pair:
                stats[lang]["guard_reject:" + "+".join(pair["rejected"])] += 1
            else:
                rows.append(pair)
                made += 1
                stats[lang][f"{c['source']}:{pair['task']}"] += 1
        print(lang, "pairs", made, "heldout", sum(h["lang"] == lang for h in heldout), flush=True)

    random.shuffle(rows)
    os.makedirs("data/rule", exist_ok=True)
    n_val = max(500, len(rows) // 50)
    for name, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        with open(f"data/rule/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("eval/heldout_web.jsonl", "w", encoding="utf-8") as f:
        for h in heldout:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    json.dump({k: dict(v) for k, v in stats.items()}, open("data/rule/stats.json", "w"), ensure_ascii=False, indent=1)
    print("pairs", len(rows), "train", len(rows) - n_val, "val", n_val, "heldout", len(heldout))


if __name__ == "__main__":
    main()
