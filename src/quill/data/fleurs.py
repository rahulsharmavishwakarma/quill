"""Held-out test set from FLEURS dev and test (gold punctuated transcripts). Never used for training.

All languages come from FLEURS dev.tsv and test.tsv (text only, CC-BY-4.0). FLEURS repeats each sentence for
several speakers, so references are de-duplicated; dev = 50 dev.tsv sentences, test = the rest of dev.tsv + test.tsv.
Also writes eval/conventions.json (punctuation conventions measured on the gold references).
"""

import collections
import csv
import json
import random
import re
import unicodedata

from quill.check.guard import CJK_LANGS

FLEURS = {
    "hi": "hi_in",
    "bn": "bn_in",
    "gu": "gu_in",
    "kn": "kn_in",
    "ml": "ml_in",
    "mr": "mr_in",
    "or": "or_in",
    "pa": "pa_in",
    "ta": "ta_in",
    "te": "te_in",
    "ur": "ur_pk",
    "en": "en_us",
    "de": "de_de",
    "es": "es_419",
    "fr": "fr_fr",
    "it": "it_it",
    "pt": "pt_br",
    "nl": "nl_nl",
    "pl": "pl_pl",
    "ru": "ru_ru",
    "ja": "ja_jp",
}
STRIP = re.compile(r"[\"“”‘’'«»„¿¡()\[\]{},.?!।॥۔،؟:;—–…。、，「」『』？！：；（）・]|(?<!\w)-|-(?!\w)")
NUM = re.compile(r"(?<=\d)[,٬](?=\d{2,3}(?!\d))")
DEC = re.compile(r"(?<=\d)\.(?=\d)")
PER_LANG_DEV = 50


def speechify(raw, lang):
    t = NUM.sub("", raw)  # 7,000 -> 7000 (a recognizer writes digits without separators)
    t = DEC.sub("․", t)  # protect decimal points from punctuation stripping
    if lang in CJK_LANGS:  # keep Latin/digit runs apart ("12:00" -> "12 00", not "1200")
        t = re.sub(r"(?<=[A-Za-z0-9])(?:" + STRIP.pattern + r")+(?=[A-Za-z0-9])", " ", t)
    t = STRIP.sub("" if lang in CJK_LANGS else " ", t).replace("․", ".")
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower() if lang == "en" else t


def load():
    """lang -> split -> {reference: id}, de-duplicated within and across splits."""
    by = collections.defaultdict(lambda: {"dev": {}, "test": {}})
    for lang, code in FLEURS.items():
        for split in ("dev", "test"):
            path = f"raw/fleurs/data/{code}/{split}.tsv"
            for row in csv.reader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
                raw = unicodedata.normalize("NFC", row[2].strip())
                if raw and raw not in by[lang]["dev"] and raw not in by[lang]["test"]:
                    by[lang][split][raw] = f"fleurs/{lang}/{split}/{row[0]}"
    return by


def conventions(by):
    fr = list(by["fr"]["dev"]) + list(by["fr"]["test"])
    spaced = sum(len(re.findall(r"\s[?!:;]", t)) for t in fr)
    tight = sum(len(re.findall(r"\w[?!:;]", t)) for t in fr)
    return {"fr_space_before_question": spaced > tight, "fr_counts": {"spaced": spaced, "tight": tight}}


def main():
    random.seed(7)
    by = load()
    with open("eval/fleurs_dev.jsonl", "w") as dev, open("eval/fleurs_test.jsonl", "w") as test:
        for lang, splits in sorted(by.items()):
            items = {
                sp: [
                    {"id": k, "lang": lang, "source": f"fleurs-{sp}", "input": speechify(raw, lang), "reference": raw}
                    for raw, k in refs.items()
                ]
                for sp, refs in splits.items()
            }
            random.shuffle(items["dev"])
            dev_items, test_items = items["dev"][:PER_LANG_DEV], items["dev"][PER_LANG_DEV:] + items["test"]
            for it in dev_items:
                dev.write(json.dumps(it, ensure_ascii=False) + "\n")
            for it in test_items:
                test.write(json.dumps(it, ensure_ascii=False) + "\n")
            print(lang, "dev", len(dev_items), "test", len(test_items))
    conv = conventions(by)
    json.dump(conv, open("eval/conventions.json", "w"), indent=1)
    print(conv)


if __name__ == "__main__":
    main()
