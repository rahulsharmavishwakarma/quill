"""Per-video quality filter for YODAS caption text: right script, real punctuation, no spam."""

import collections
import glob
import json
import re
import sys
import unicodedata

SCRIPT = {
    "hi": "DEVANAGARI",
    "mr": "DEVANAGARI",
    "bn": "BENGALI",
    "gu": "GUJARATI",
    "kn": "KANNADA",
    "ml": "MALAYALAM",
    "ta": "TAMIL",
    "te": "TELUGU",
    "ur": "ARABIC",
    "pa": "GURMUKHI",
    "or": "ORIYA",
    "en": "LATIN",
    "de": "LATIN",
    "es": "LATIN",
    "fr": "LATIN",
    "it": "LATIN",
    "pt": "LATIN",
    "nl": "LATIN",
    "pl": "LATIN",
    "ru": "CYRILLIC",
    "ja": "CJK",
}
TERM = re.compile(r"[.?!।॥۔？！。]")
PUNCT = re.compile(r"[,.?!।॥۔،؟？！。、，:;]")
SPAM = re.compile(
    r"subscribe|abonn|suscr|iscriv|inscreva|abonneer|subskryb|подпис|チャンネル登録|like\s*(&|and|&amp;)\s*share|channel|bell icon|♪|\[music\]|\[संगीत\]|https?://|www\.",
    re.I,
)


def script_of(ch):
    try:
        n = unicodedata.name(ch)
    except ValueError:
        return None
    if "CJK" in n or "HIRAGANA" in n or "KATAKANA" in n:
        return "CJK"
    return n.split()[0]


def script_ratio(text, want):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(script_of(c) == want for c in letters) / len(letters)


def videos(shard):
    vids = collections.defaultdict(list)
    for f in sorted(glob.glob(f"raw/yodas/data/{shard}/text/*.txt")):
        for line in open(f, encoding="utf-8"):
            k, _, t = line.rstrip("\n").partition(" ")
            vids[k.rsplit("-", 3)[0]].append(t.strip())
    return vids


def keep(text, lang):
    words = text.split()
    if len(words) < 40:
        return "short"
    if script_ratio(text, SCRIPT[lang]) < (0.6 if lang in ("ja",) else 0.8):
        return "script"
    if SPAM.search(text):
        return "spam"
    terms = len(TERM.findall(text))
    if lang != "ja" and (terms == 0 or len(words) / terms > 30):
        return "no-sentences"
    if lang != "ja" and len(PUNCT.findall(text)) / len(words) < 0.06:
        return "sparse-punct"
    if len(set(words)) / len(words) < 0.3:
        return "repetitive"
    return "ok"


if __name__ == "__main__":
    out = open("raw/yodas_clean_videos.jsonl", "w", encoding="utf-8")
    for shard in sys.argv[1:]:
        lang = shard[:2]
        why = collections.Counter()
        kept_words = 0
        for vid, segs in videos(shard).items():
            text = re.sub(r"\s+", " ", " ".join(segs)).replace("&amp;", "&")
            r = keep(text, lang)
            why[r] += 1
            if r == "ok":
                kept_words += len(text.split())
                out.write(json.dumps({"lang": lang, "video": vid, "text": text}, ensure_ascii=False) + "\n")
        print(
            f"{lang}: videos {sum(why.values())}, kept {why['ok']}, words kept {kept_words:,} | {dict(why.most_common())}"
        )
