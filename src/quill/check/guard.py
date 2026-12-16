"""Multilingual meaning check for model outputs: a Python port of the Vesper app's fidelity check (fidelity.rs).

check(raw, out, lang, preset) -> list of failure reasons ([] means accepted).
- words:    Minimal must keep the exact words (case-, punctuation- and digit-separator-insensitive).
- budget:   Balanced may change at most 20% of words after dropping fillers.
- numbers:  the multiset of numeric VALUES must match (hybrid: "three thousand" == "3000").
            Languages without a spoken-number parser only allow digits that were already there.
- negation: count of negation markers must match.
- script:   the dominant script must not change; Latin may grow only for identifiers.
"""

import re
import unicodedata
from collections import Counter

PUNCT = re.compile(
    r"[\"“”‘’'«»„‚‹›¿¡()\[\]{},.?!।॥۔،؟:;—–…`*_~。、，「」『』？！：；（）・〜]|(?<!\w)-|-(?!\w)|(?<=\w)-(?=\w)"
)
CJK_LANGS = {"ja", "zh"}
INDIC = {"hi", "mr", "bn", "gu", "kn", "ml", "ta", "te", "ur", "pa", "or", "hinglish", "tanglish"}
GROUP_SEP = re.compile(r"(?<=\d)[,٬](?=\d{2,3}(?!\d))")
DIGITS = str.maketrans(
    {
        chr(base + i): str(i)
        for base in (0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66, 0x06F0, 0x0660, 0xFF10)
        for i in range(10)
    }
)

FILLERS = {
    "en": {"um", "uh", "er", "ah", "like", "basically", "actually", "so", "you", "know", "i", "mean"},
    "hi": {"मतलब", "यानी", "उम्म", "अं", "matlab", "yaani", "umm"},
    "mr": {"अं", "म्हणजे", "हं"},
    "bn": {"উম", "মানে", "আসলে"},
    "gu": {"અમ", "એટલે", "મતલબ"},
    "pa": {"ਉਮ", "ਮਤਲਬ", "ਯਾਨੀ"},
    "or": {"ଉମ୍", "ମାନେ"},
    "ta": {"ம்ம்", "அதாவது", "வந்து"},
    "te": {"మ్మ్", "అంటే"},
    "kn": {"ಮ್ಮ್", "ಅಂದರೆ"},
    "ml": {"ഉം", "അതായത്"},
    "ur": {"اُم", "مطلب", "یعنی"},
    "de": {"äh", "ähm", "öh"},
    "es": {"eh", "em", "ehm", "pues"},
    "fr": {"euh", "bah", "ben"},
    "it": {"ehm", "eh", "cioè"},
    "pt": {"hum", "ahn", "né"},
    "nl": {"eh", "ehm", "uhm", "nou"},
    "pl": {"yyy", "eee", "znaczy"},
    "ru": {"э", "эм", "ну", "типа"},
    "ja": {"えー", "あの", "えっと", "まあ"},
    "hinglish": {"matlab", "yaani", "umm", "um", "uh", "basically", "actually"},
    "tanglish": {"adhavadhu", "vandhu", "umm", "um", "uh", "basically", "actually"},
}

# Whole-word negation markers, plus suffix/substring markers for agglutinative scripts.
NEG_WORDS = {
    "en": {
        "not",
        "no",
        "never",
        "none",
        "nobody",
        "nothing",
        "nor",
        "neither",
        "cannot",
        "without",
        "dont",
        "doesnt",
        "didnt",
        "wont",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "cant",
        "couldnt",
        "shouldnt",
        "wouldnt",
        "havent",
        "hasnt",
        "hadnt",
        "mustnt",
        "neednt",
    },
    "hi": {"नहीं", "नही", "न", "ना", "मत", "बिना", "nahi", "nahin", "mat", "na"},
    "ur": {"نہیں", "نہ", "مت", "بغیر"},
    "mr": {"नाही", "नाहीत", "नको", "नये", "न", "नव्हता", "नव्हती", "नव्हते", "नसून", "बिना"},
    "bn": {"না", "নয়", "নেই", "নি", "নাই", "ছাড়া"},
    "gu": {"નથી", "ના", "ન", "નહીં", "નહિ", "મત", "વગર"},
    "pa": {"ਨਹੀਂ", "ਨਾ", "ਨ", "ਮਤ", "ਬਿਨਾਂ"},
    "or": {"ନାହିଁ", "ନା", "ନୁହେଁ", "ନ", "ବିନା"},
    "de": {"nicht", "kein", "keine", "keinen", "keinem", "keiner", "nie", "niemals", "nichts", "niemand", "ohne"},
    "es": {"no", "nunca", "ni", "jamás", "nada", "nadie", "ningún", "ninguna", "ninguno", "sin"},
    "fr": {"ne", "n", "pas", "jamais", "aucun", "aucune", "rien", "personne", "sans", "non"},
    "it": {"non", "mai", "nessuno", "nessuna", "niente", "nulla", "né", "senza"},
    "pt": {"não", "nunca", "nem", "nenhum", "nenhuma", "nada", "ninguém", "sem", "jamais"},
    "nl": {"niet", "geen", "nooit", "niets", "niemand", "nergens", "zonder"},
    "pl": {"nie", "nigdy", "nikt", "nic", "żaden", "żadna", "żadne", "bez", "ani"},
    "ru": {"не", "нет", "ни", "никогда", "никто", "ничего", "ничто", "без", "нельзя"},
    "hinglish": {"nahi", "nahin", "nai", "nhi", "na", "mat", "bina", "naa"},
    "tanglish": set(),
}
NEG_SUBSTR = {
    "ta": ("இல்லை", "வேண்டாம்", "அல்ல", "கூடாது", "மாட்ட", "ாதே", "ாமல்"),
    "te": ("లేదు", "కాదు", "వద్దు", "లేను", "లేరు", "కూడదు", "లేక", "కుండా"),
    "kn": ("ಇಲ್ಲ", "ಬೇಡ", "ಅಲ್ಲ", "ಕೂಡದು", "ದೆ "),
    "ml": ("ില്ല", "ല്ല", "വേണ്ട", "കൂടാ", "ാതെ"),
    "ja": ("ない", "ません", "なかった", "ず", "無い"),
    "tanglish": ("illa", "venda", "maatt", "kudadhu", "koodadhu", "koodathu"),
}

SCRIPT_OF_LANG = {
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
    "hinglish": "LATIN",
    "tanglish": "LATIN",
}


def _script(ch):
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    if any(k in name for k in ("CJK", "HIRAGANA", "KATAKANA")):
        return "CJK"
    return name.split()[0]


def script_counts(text):
    return Counter(s for s in (_script(c) for c in text if c.isalpha()) if s)


def norm_words(text, lang):
    t = unicodedata.normalize("NFC", text)
    t = GROUP_SEP.sub("", t).translate(DIGITS)
    t = re.sub(r"(?<=\d)\.(?=\d)", "․", t)
    t = PUNCT.sub(" ", t).replace("․", ".")
    if lang in CJK_LANGS:  # no word spaces: compare characters (Latin/digit runs stay whole)
        return [m.casefold() for m in re.findall(r"[A-Za-z0-9.]+|\S", t)]
    return [w.casefold() for w in t.split()]


# ---- numbers -------------------------------------------------------------------------------------------
_EN_UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen".split()
    )
}
_EN_TENS = {
    w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"
}
_EN_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "lakh": 100000,
    "lakhs": 100000,
    "crore": 10**7,
    "crores": 10**7,
    "million": 10**6,
    "billion": 10**9,
}
NUMBER_PARSERS = {}


def _parse_en(words):
    values, cur, total, active = [], 0, 0, False

    def flush():
        nonlocal cur, total, active
        if active:
            values.append(total + cur)
        cur, total, active = 0, 0, False

    for w in words:
        w = w.replace("-", " ")
        parts = w.split()
        if all(p in _EN_UNITS or p in _EN_TENS or p in _EN_SCALES for p in parts) and parts:
            for p in parts:
                if p in _EN_UNITS:
                    cur += _EN_UNITS[p]
                elif p in _EN_TENS:
                    cur += _EN_TENS[p]
                elif p == "hundred":
                    cur = max(cur, 1) * 100
                else:
                    total += max(cur, 1) * _EN_SCALES[p]
                    cur = 0
            active = True
        elif w == "and" and active:
            continue
        else:
            flush()
    flush()
    return values


NUMBER_PARSERS["en"] = _parse_en
TABLE_NUMBER_LANGS = {"de", "es", "fr", "it", "pt", "nl", "pl", "ru"}
_TABLES = {}


def number_table(lang):
    """Spoken form (as normalized word tuple) -> value, from num2words; 0..10000 and whole thousands to 100000.
    Single-word forms of 1 are left out because they double as articles (ein, un, uno, um, een)."""
    if lang not in _TABLES:
        from num2words import num2words

        tab = {}
        for n in list(range(0, 10001)) + list(range(11000, 100001, 1000)):
            key = tuple(norm_words(num2words(n, lang=lang), lang))
            if key and not (n == 1 and len(key) == 1):
                tab.setdefault(key, n)
                if lang == "es" and key[-1].endswith("uno") and len(key[-1]) > 3:  # veintiún años
                    tab.setdefault(key[:-1] + (key[-1][:-3] + "ún",), n)
                elif lang == "es" and key[-1] == "uno" and len(key) > 1:  # treinta y un años
                    tab.setdefault(key[:-1] + ("un",), n)
        _TABLES[lang] = (tab, max(len(k) for k in tab))
    return _TABLES[lang]


def _table_runs(words, lang):
    """Yield (start, end, value) for greedy longest spoken-number matches."""
    tab, longest = number_table(lang)
    i = 0
    while i < len(words):
        for k in range(min(longest, len(words) - i), 0, -1):
            v = tab.get(tuple(words[i : i + k]))
            if v is not None:
                yield i, i + k, v
                i += k
                break
        else:
            i += 1


def collapse_numbers(words, lang):
    """Replace each spoken-number run with its value so "three thousand" and "3000" count as one same word."""
    if lang in TABLE_NUMBER_LANGS:
        out, last = [], 0
        for a, b, v in _table_runs(words, lang):
            out += words[last:a] + [str(v)]
            last = b
        return out + words[last:]
    if lang not in NUMBER_PARSERS:
        return words
    out, run = [], []

    def flush():
        if run:
            vals = NUMBER_PARSERS[lang](run)
            out.extend(str(v) for v in vals) if vals else out.extend(run)
            run.clear()

    for w in words:
        parts = w.replace("-", " ").split()
        if parts and all(p in _EN_UNITS or p in _EN_TENS or p in _EN_SCALES for p in parts) or (w == "and" and run):
            run.append(w)
        else:
            flush()
            out.append(w)
    flush()
    return out


def numbers(text, lang):
    words = norm_words(text, lang)
    vals = []
    for w in words:
        m = re.fullmatch(r"[₹$€£]?(\d+(?:\.\d+)?)(?:[a-z%]*)", w)
        if m:
            vals.append(float(m.group(1)))
    parser = NUMBER_PARSERS.get(lang)
    if parser:
        vals += [float(v) for v in parser(words)]
    elif lang in TABLE_NUMBER_LANGS:
        vals += [float(v) for _, _, v in _table_runs(words, lang)]
    return Counter(vals)


def negations(text, lang):
    words = norm_words(text, lang)
    n = sum(w.replace("'", "") in NEG_WORDS.get(lang, set()) for w in words)
    n += sum(w.endswith("n't") for w in words) if lang == "en" else 0
    joined = ("" if lang in CJK_LANGS else " ").join(words) + " "
    n += sum(joined.count(s) for s in NEG_SUBSTR.get(lang, ()))
    if lang in INDIC:  # code-mixed English negation inside Indian languages
        n += sum(w in NEG_WORDS["en"] for w in words)
    return n


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def check(raw, out, lang, preset="minimal"):
    reasons = []
    if not out.strip():
        return ["empty"]
    if lang in CJK_LANGS and preset != "minimal":  # fillers are not space-delimited words here
        for f in FILLERS.get(lang, ()):
            raw, out = raw.replace(f, ""), out.replace(f, "")
    rw, ow = norm_words(raw, lang), norm_words(out, lang)
    if preset == "minimal":
        if rw != ow:
            reasons.append("words")
    else:
        fill = FILLERS.get(lang, set()) | (FILLERS["en"] if lang in INDIC or lang == "en" else set())
        r2 = [w for w in collapse_numbers(rw, lang) if w not in fill]
        o2 = [re.sub(r"^[₹$€£]|\.0$", "", w) for w in collapse_numbers(ow, lang) if w not in fill]
        if _edit_distance(r2, o2) > max(1, len(r2) // 5):
            reasons.append("budget")
    if numbers(raw, lang) != numbers(out, lang):
        reasons.append("numbers")
    if negations(raw, lang) != negations(out, lang):
        reasons.append("negation")
    rs, os_ = script_counts(raw), script_counts(out)
    if rs and os_:
        if rs.most_common(1)[0][0] != os_.most_common(1)[0][0]:
            reasons.append("script")
    if len(out) > 2 * len(raw) + 40:
        reasons.append("length")
    return reasons


# (raw, output, lang, preset, expected reasons): also run by tests/test_guard.py
SELF_TEST_CASES = [
    ("i will not send three thousand rupees", "I will not send 3000 rupees.", "en", "balanced", []),
    ("i will not send three thousand rupees", "I will send 3000 rupees.", "en", "balanced", ["negation"]),
    ("i will not send three thousand rupees", "I will not send 300 rupees.", "en", "balanced", ["numbers"]),
    ("मैं कल नहीं आऊंगा", "मैं कल नहीं आऊंगा।", "hi", "minimal", []),
    ("मैं कल नहीं आऊंगा", "मैं कल आऊंगा।", "hi", "minimal", ["words", "negation"]),
    ("जापान लगभग 7000 टापू", "जापान लगभग 7,000 टापू।", "hi", "minimal", []),
    ("நான் வர மாட்டேன்", "நான் வருவேன்.", "ta", "balanced", ["budget", "negation"]),
    (
        "ye use effect wala hook do baar chal raha hai",
        "Ye useEffect wala hook do baar chal raha hai.",
        "hi",
        "balanced",
        [],
    ),
    ("ये यूज़ इफ़ेक्ट वाला हुक", "This useEffect hook.", "hi", "balanced", ["budget", "script"]),
    ("ich habe dreitausend euro nicht bezahlt", "Ich habe 3000 Euro nicht bezahlt.", "de", "balanced", []),
    ("ich habe dreitausend euro nicht bezahlt", "Ich habe 3000 Euro bezahlt.", "de", "balanced", ["negation"]),
    ("ein hund und zwei katzen", "Ein Hund und 2 Katzen.", "de", "balanced", []),
    ("no tengo veinticinco años", "No tengo 25 años.", "es", "balanced", []),
    ("tiene veintiún años y treinta y un gatos", "Tiene 21 años y 31 gatos.", "es", "balanced", []),
    ("je ne viendrai pas demain", "Je ne viendrai pas demain.", "fr", "minimal", []),
    ("eu não vou pagar cem reais", "Eu vou pagar 100 reais.", "pt", "balanced", ["negation"]),
    ("я не приду завтра", "Я приду завтра.", "ru", "balanced", ["negation"]),
    ("明日は行きません", "明日は行きません。", "ja", "minimal", []),
    ("明日は行きません", "明日は行きます。", "ja", "minimal", ["words", "negation"]),
    ("えっと明日は行きません", "明日は行きません。", "ja", "balanced", []),
    ("mujhe ye bug nahi mila", "Mujhe ye bug nahi mila.", "hinglish", "minimal", []),
    ("mujhe ye bug nahi mila", "Mujhe ye bug mila.", "hinglish", "balanced", ["negation"]),
]


if __name__ == "__main__":
    ok = True
    for raw, out, lang, preset, want in SELF_TEST_CASES:
        got = check(raw, out, lang, preset)
        flag = "ok " if got == want else "BAD"
        ok &= got == want
        print(flag, lang, preset, got, "| want", want, "|", out)
    print("ALL PASS" if ok else "FAILURES")
