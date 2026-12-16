"""Stage 1: candidate target chunks (1-3 sentences) from every text source, with rule-based quality filters.

Sources: Sangraha Verified (Indic + English), cleaned YODAS captions, FineWeb-2 (foreign + romanized Indic).
Writes raw/chunks.jsonl: {lang, source, doc, text}. Stage 2 (`quill.data.scoring`) adds language ID and fluency.
"""

import collections
import glob
import hashlib
import json
import re
import unicodedata

from quill.check.guard import CJK_LANGS, SCRIPT_OF_LANG, norm_words, script_counts

LANG3 = {
    "ben": "bn",
    "eng": "en",
    "guj": "gu",
    "hin": "hi",
    "kan": "kn",
    "mal": "ml",
    "mar": "mr",
    "ori": "or",
    "pan": "pa",
    "tam": "ta",
    "tel": "te",
    "urd": "ur",
}
DANDA_LANGS = {"hi", "bn", "pa", "or"}
CASED = {"en", "de", "es", "fr", "it", "pt", "nl", "pl", "ru"}
ROMANIZED = {"hinglish"}
# Candidate chunks to collect per language (the builder samples from the survivors of scoring).
WANT = collections.defaultdict(
    lambda: 12000,
    {
        "en": 30000,
        "hi": 16000,
        "de": 9000,
        "es": 9000,
        "fr": 9000,
        "it": 9000,
        "pt": 9000,
        "nl": 5000,
        "pl": 5000,
        "ru": 5000,
        "ja": 5000,
        "hinglish": 6000,
    },
)
MAX_PER_DOC = 6

SENT_END = re.compile(r"(?<=[.?!।۔؟])\s+")
SENT_END_CJK = re.compile(r"(?<=[。！？])")
BAD = re.compile(
    r"https?://|www\.|@|#|\||\.\.\.|…|।।|॥|--|\s-\s|\s–\s|[•●▪■►✓✔※©®™]|[()\[\]{}<>（）【】]"
    r"|\d{5,}|[=+*/\\^~_]|&"
)
BOILER = re.compile(
    r"cookie|javascript|privacy|copyright|all rights reserved|click here|subscribe|newsletter|"
    r"lorem|login|log in|sign up|password|download|datenschutz|impressum|política de privacidad|"
    r"mentions légales|informativa|termos de uso|wp-|http",
    re.I,
)
ADULT = re.compile(
    r"\bsex|porn|xxx|nude|kama ?kath|kamaveri|antarvasna|antavasna|chudai|chut\b|lund\b|bhabhi ki|casino|"
    r"betting|viagra|hookup",
    re.I,
)
# Machine-transliterated Hindi mirrors ("mean" for में), not real Hinglish.
BLOCK_DOMAINS = ("bharatdiscovery.org", "krishnakosh.org", "transliteratewebsite.com")
# Legacy Hindi font conversion turns commas into "ए": "थीए", "हैए".
KRUTIDEV = re.compile(r"(?:है|हैं|था|थी|थे|गा|गी|गे|ता|ती|ते)ए(?=[\s।?!]|$)")
GLUED = re.compile(r"[a-zà-ÿа-я][,;:!?][A-Za-zÀ-ÿА-Яа-я]|[.।۔][^\s\d.।۔'\"]")
QUOTES = re.compile(r"[\"“”«»„‟‹›「」『』]")


def nfc(t):
    return unicodedata.normalize("NFC", t)


def fix_apostrophes(t):
    t = t.replace("’", "'").replace("‘", "'").replace("ʼ", "'")
    # keep in-word apostrophes (don't, l'homme) and the English possessive s'; drop quoting apostrophes
    t = re.sub(
        r"(?<![A-Za-zÀ-ÿ])'|'(?![A-Za-zÀ-ÿ])",
        lambda m: "'" if re.search(r"s'$", t[max(0, m.start() - 1) : m.end()]) else "",
        t,
    )
    return t


def convention(text, lang, french_space=False):
    """Normalize marks to each language's written convention; drop quotation marks."""
    t = QUOTES.sub("", fix_apostrophes(text))
    if lang in CJK_LANGS:
        t = t.replace("!", "！").replace("?", "？").replace(",", "、")
        return re.sub(r"\s+", "", t) if lang == "zh" else re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.?!।۔:;،؟])", r"\1", t)
    t = re.sub(r"([,;:،])(?=[^\s\d])", r"\1 ", t)
    t = re.sub(r"[.।]{2,}", lambda m: m.group(0)[-1], t)
    if lang in DANDA_LANGS:
        t = re.sub(r"(?<![A-Za-z\d])\.(?=\s|$)", "।", t)
        t = re.sub(r"(?<=\S) I(?=\s|$)", "।", t) if lang == "or" else t
    elif lang == "ur":
        t = re.sub(r"(?<![A-Za-z\d])\.(?=\s|$)", "۔", t).replace("?", "؟").replace(",", "،")
    else:
        t = t.replace("।", ".")
    if lang == "fr" and french_space:
        t = re.sub(r"(?<=\w)([?!:;])", r" \1", t)
    return re.sub(r"\s+", " ", t).strip()


def ok_chunk(text, lang):
    """Rule filters; returns None when acceptable, else the reason."""
    if BAD.search(text) or BOILER.search(text):
        return "bad-pattern"
    if lang in CJK_LANGS:
        if not 12 <= len(text) <= 140:
            return "length"
        if not re.search(r"[。！？]$", text):
            return "no-end"
    else:
        words = text.split()
        if not 5 <= len(words) <= 60:
            return "length"
        if not re.search(r"[.?!।۔؟]$", text):
            return "no-end"
        if max(len(w) for w in words) > (40 if lang == "de" else 28):
            return "long-token"
        if any(
            words[i].casefold() == words[i + 1].casefold() == words[i + 2].casefold() for i in range(len(words) - 2)
        ):
            return "repeat"
        if GLUED.search(text):
            return "glued"
        if lang in CASED or lang in ROMANIZED:
            first = words[0].lstrip("¿¡")
            if not first or not first[0].isupper() and not first[0].isdigit():
                return "lower-start"
            inner = [w for i, w in enumerate(words) if i and not re.search(r"[.?!]$", words[i - 1])]
            caps = sum(w[0].isupper() for w in inner) / max(1, len(inner))
            if caps > (0.6 if lang == "de" else 0.4):
                return "title-case"
            if sum(len(w) > 4 and w.isupper() for w in words) > 1:
                return "all-caps"
    if lang in ("hi", "mr") and KRUTIDEV.search(text):
        return "legacy-font"
    sc = script_counts(text)
    total = sum(sc.values())
    if not total:
        return "script"
    want = SCRIPT_OF_LANG[lang]
    share = sc.get(want, 0) / total
    if lang == "en" and share < 0.97 or lang in CJK_LANGS and share < 0.8 or share < 0.55:
        return "script"
    if sum(ch.isdigit() for ch in text) / len(text) > 0.2:
        return "digits"
    return None


def sentences(doc, lang):
    doc = nfc(doc)
    doc = re.sub(r"([।۔?!؟])(?=[^\s\d।۔?!؟.])", r"\1 ", doc)  # "ہے۔اس" -> "ہے۔ اس"
    if lang in CJK_LANGS:
        return [s.strip() for s in SENT_END_CJK.split(doc.replace("\n", "")) if s.strip()]
    return [s.strip() for s in SENT_END.split(doc.replace("\n", " ")) if s.strip()]


def doc_ok(doc, lang, source, doc_id=""):
    if ADULT.search(doc) or ADULT.search(doc_id) or any(d in doc_id for d in BLOCK_DOMAINS):
        return False
    if lang in ("hi", "mr") and len(KRUTIDEV.findall(doc)) >= 1:
        return False
    if source == "fineweb2":  # C4-style: most real lines end in a sentence mark
        lines = [line.strip() for line in doc.split("\n") if len(line.strip()) > 30]
        if not lines or sum(bool(re.search(r"[.?!。！？]$", line)) for line in lines) / len(lines) < 0.6:
            return False
    return True


def main():
    import random

    import pyarrow.parquet as pq

    random.seed(20261206)
    french_space = json.load(open("eval/conventions.json")).get("fr_space_before_question", False)
    stats = collections.defaultdict(collections.Counter)
    got = collections.Counter()
    prefix = collections.Counter()
    seen = set()
    out = open("raw/chunks.jsonl", "w", encoding="utf-8")

    def take(doc, lang, source, doc_id):
        if got[lang] >= WANT[lang] or not doc_ok(doc, lang, source, str(doc_id)):
            stats[lang]["doc-rejected"] += 1
            return
        sents = sentences(doc, lang)
        i = n = 0
        while i < len(sents) and n < MAX_PER_DOC:
            k = random.choice([1, 1, 2, 2, 3])
            chunk = convention(("" if lang in CJK_LANGS else " ").join(sents[i : i + k]), lang, french_space)
            i += k
            why = ok_chunk(chunk, lang)
            if why:
                stats[lang][why] += 1
                continue
            w = norm_words(chunk, lang)
            key = hashlib.sha1(" ".join(w).encode()).hexdigest()
            pre = (lang, " ".join(w[:5]))
            if key in seen or prefix[pre] >= 2:
                stats[lang]["dup-or-template"] += 1
                continue
            seen.add(key)
            prefix[pre] += 1
            out.write(
                json.dumps({"lang": lang, "source": source, "doc": doc_id, "text": chunk}, ensure_ascii=False) + "\n"
            )
            got[lang] += 1
            stats[lang]["kept:" + source] += 1
            n += 1

    for line in open("raw/yodas_clean_videos.jsonl"):
        v = json.loads(line)
        if v["lang"] in SCRIPT_OF_LANG:
            take(v["text"], v["lang"], "yodas", v["video"])
    for path in sorted(glob.glob("raw/sangraha/verified/*/*.parquet")):
        lang = LANG3[path.split("/")[-2]]
        docs = pq.read_table(path, columns=["doc_id", "text"]).to_pylist()
        random.shuffle(docs)
        for d in docs:
            take(d["text"], lang, "sangraha", d["doc_id"])
            if got[lang] >= WANT[lang]:
                break
    for path in sorted(glob.glob("raw/fineweb2/*.jsonl")):
        rows = [json.loads(line) for line in open(path)]
        random.shuffle(rows)
        for r in rows:
            take(r["text"], r["lang"], "fineweb2", r["url"])
            if got[r["lang"]] >= WANT[r["lang"]]:
                break
    out.close()
    json.dump({k: dict(v) for k, v in stats.items()}, open("raw/chunks_stats.json", "w"), ensure_ascii=False, indent=1)
    for lang in sorted(got):
        print(lang, got[lang], dict(stats[lang].most_common(6)))


if __name__ == "__main__":
    main()
