"""Match Latin technical terms in a target to their native-script spelling in the recognizer input.

Indic recognizers write English technical words in the native script ("कॉन्फ़िग", "ஏபிஐ", "کنفیگ"); the writer
must output them in Latin script ("config", "API"). The meaning check would count each such term as a changed
word, so `latinize_input` swaps each native-script span that sounds like a Latin target term for that term
before the check runs. Matching uses a coarse consonant skeleton built from Unicode character names, so it
works for every Indic script and Urdu without a transliteration library. Voicing and aspiration are merged
(Tamil script does not mark them), vowels are dropped.
"""

import difflib
import re
import unicodedata

# coarse sound classes shared by both sides
_CLASS = {
    "k": "K",
    "g": "K",
    "q": "K",
    "c": "K",
    "x": "KS",
    "t": "T",
    "d": "T",
    "p": "P",
    "b": "P",
    "f": "P",
    "s": "S",
    "z": "S",
    "j": "J",
    "v": "V",
    "w": "V",
    "l": "L",
    "r": "R",
    "n": "N",
    "m": "M",
}
# Arabic-script letter names whose first letter misleads
_ARABIC = {
    "ALEF": "",
    "AIN": "",
    "HAMZA": "",
    "YEH": "",
    "WAW": "V",
    "HEH": "",
    "HAH": "",
    "TEH MARBUTA": "",
    "GHAIN": "K",
    "KHAH": "K",
    "QAF": "K",
    "THEH": "S",
    "THAL": "S",
    "ZAH": "S",
    "TAH": "T",
    "DAD": "S",
    "SHEEN": "S",
    "TCHEH": "J",
    "JEH": "J",
    "ALEF MAKSURA": "",
    "FARSI YEH": "",
    "YEH BARREE": "",
    "HEH DOACHASHMEE": "",
    "HEH GOAL": "",
    "NOON GHUNNA": "N",
    "GAF": "K",
    "KEHEH": "K",
    "PEH": "P",
    "TTEH": "T",
    "DDAL": "T",
    "RREH": "R",
}


def _native_class(ch):
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return ""
    if " LETTER " not in name or "VOWEL" in name:
        return ""
    script, letter = name.split(" LETTER ", 1)
    if script == "ARABIC":
        if letter in _ARABIC:
            return _ARABIC[letter]
        return _CLASS.get(letter[0].lower(), "")
    letter = letter.split()[0].lower()  # "KA", "KHA", "LLA", "VOCALIC R" -> first word
    if letter in ("a", "aa", "i", "ii", "u", "uu", "e", "ee", "ai", "o", "oo", "au", "vocalic"):
        return ""
    if letter.startswith("ch") or letter == "ca":
        return "J"  # च / ச: "ch", close to j in loanwords
    if letter.startswith("sh") or letter.startswith("ss"):
        return "S"
    if letter.startswith("ph"):
        return "P"
    if letter in ("ya", "ha", "nya", "nga", "llla"):
        return {"nya": "N", "nga": "N", "llla": "L"}.get(letter, "")
    return _CLASS.get(letter[0], "")


def native_skeleton(word):
    return "".join(_native_class(c) for c in word if c.isalpha())


def latin_skeleton(word):
    w = word.lower()
    w = re.sub(r"[^a-z]", "", w)
    w = re.sub(r"ph", "f", w)
    w = re.sub(r"ch", "j", w)
    w = re.sub(r"sh", "s", w)
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = re.sub(r"ck", "k", w)
    w = re.sub(r"th", "t", w)
    out = "".join(_CLASS.get(c, "") for c in w)
    return re.sub(r"(.)\1+", r"\1", out)


def _acronym_skeleton(word):
    """API -> 'ए पी आई' is spoken letter by letter: skeleton of the letter names."""
    names = {
        "a": "",
        "b": "P",
        "c": "S",
        "d": "T",
        "e": "",
        "f": "PS",
        "g": "J",
        "h": "J",
        "i": "",
        "j": "J",
        "k": "K",
        "l": "L",
        "m": "M",
        "n": "N",
        "o": "",
        "p": "P",
        "q": "K",
        "r": "R",
        "s": "S",
        "t": "T",
        "u": "",
        "v": "V",
        "w": "TPLV",
        "x": "KS",
        "y": "V",
        "z": "S",
    }
    return "".join(names[c] for c in word.lower() if c in names)


LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9.+#/_-]*[A-Za-z0-9+#]|[A-Za-z]")
NATIVE = re.compile(r"[^\W\dA-Za-z_]")


def _similar(a, b, acronym=False):
    if not a or not b:
        return False
    if min(len(a), len(b)) < 2:  # one consonant ("मैं" ~ "am") is too weak, except a spelled-out acronym
        return acronym and a == b
    if a == b:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def latinize_input(inp, target):
    """Replace native-script spans of `inp` that spell a Latin term from `target` with that term.

    Returns (new_input, matched_terms)."""
    words = inp.split()
    terms = []
    for m in LATIN_TOKEN.finditer(target):
        t = m.group(0)
        if t.lower() not in (x.lower() for x in terms):
            terms.append(t)
    matched = []
    for term in terms:
        parts = re.split(r"[./_-]", term)
        variants = {latin_skeleton(term), "".join(latin_skeleton(p) for p in parts)}
        if term.isupper() or len(term) <= 4:
            variants.add(_acronym_skeleton(term))
        variants.discard("")
        best, best_r = None, 0.0
        for i in range(len(words)):
            if not NATIVE.search(words[i]):
                continue
            for n in (1, 2, 3):
                span = words[i : i + n]
                if len(span) < n or not all(NATIVE.search(w) for w in span):
                    break
                sk = "".join(native_skeleton(w) for w in span)
                for v in variants:
                    if _similar(sk, v, term.isupper()):
                        r = difflib.SequenceMatcher(None, sk, v).ratio() - 0.01 * n  # prefer the shortest span
                        if r > best_r:
                            best, best_r = (i, n), r
        if best:
            i, n = best
            words[i : i + n] = [term]
            matched.append(term)
    return " ".join(words), matched


if __name__ == "__main__":
    cases = [
        ("मैंने कॉन्फ़िग फ़ाइल अपडेट की", "मैंने config फ़ाइल update की।", ["config"]),
        ("ஏபிஐ கீ சரியா இல்ல", "API key சரியா இல்ல.", ["API"]),
        ("डॉकर कंटेनर रीस्टार्ट करो", "Docker container restart करो।", ["Docker", "container", "restart"]),
        ("गिटहब पर पुल रिक्वेस्ट खोलो", "GitHub पर pull request खोलो।", ["GitHub"]),
        ("نیا کنفیگ بناؤ", "نیا config بناؤ۔", ["config"]),
        ("मैं घर जा रहा हूँ", "I am going home.", []),
    ]
    for inp, tgt, want in cases:
        out, got = latinize_input(inp, tgt)
        status = "ok" if all(w in got for w in want) and (want or not got) else "FAIL"
        print(status, got, "|", out)
