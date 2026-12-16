"""Stage 2: language ID (GlotLID v3/v4, fastText) and fluency (mean token NLL under Gemma 3 1B base) per chunk.

Reads raw/chunks.jsonl; writes raw/chunks_lid.jsonl, then raw/chunks_scored.jsonl (appended as it goes, resumable).
Usage: uv run --with fasttext-numpy2-wheel --with torch --with transformers python -m quill.data.scoring [lid|nll|all]
"""

import json
import os
import re
import sys

GLOT = {
    "hi": "hin_Deva",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ur": "urd_Arab",
    "pa": "pan_Guru",
    "or": "ory_Orya",
    "en": "eng_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "ru": "rus_Cyrl",
    "ja": "jpn_Jpan",
    "hinglish": "hin_Latn",
    "tanglish": "tam_Latn",
}
GEMMA = "unsloth/gemma-3-1b-pt"
MAX_TOKENS, HEADROOM = 128, 1.35
COMMAS_ONLY = "--commas" in sys.argv
INDIC = {"hi", "mr", "bn", "gu", "kn", "ml", "ta", "te", "ur", "pa", "or"}


def lid(rows):
    import fasttext

    m = fasttext.load_model("models/glotlid/model.bin")
    labels, probs = m.predict([r["text"].replace("\n", " ") for r in rows], k=3)
    for r, ls, ps in zip(rows, labels, probs):
        ls = [label.replace("__label__", "") for label in ls]
        r["lid"], r["lid_p"], r["lid2"] = ls[0], round(float(ps[0]), 3), ls[:3]
        r["lid_want"] = GLOT[r["lang"]]


def lid_pass(r):
    if r["lang"] == "hinglish":
        return r["lid"] in ("hin_Latn", "hif_Latn", "urd_Latn") and r["lid_p"] >= 0.5
    return r["lid"] == r["lid_want"] and r["lid_p"] >= 0.5


def nll(rows, out_path, batch=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(GEMMA)
    model = AutoModelForCausalLM.from_pretrained(GEMMA, dtype=torch.bfloat16).to(dev).eval()
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["text"] for line in open(out_path)}
    out = open(out_path, "a", encoding="utf-8")
    for r in rows:  # language-ID failures are never used; record them without scoring
        if not lid_pass(r) and r["text"] not in done:
            out.write(json.dumps({**r, "nll": None}, ensure_ascii=False) + "\n")
            done.add(r["text"])
    # Score only as many chunks per language as the builder can use (quota x headroom), at random.
    import random

    from quill.data.rules import QUOTA

    rng = random.Random(5)
    have = {}
    for r in rows:
        if r["text"] in done and lid_pass(r):
            have[r["lang"]] = have.get(r["lang"], 0) + 1
    todo = [i for i, r in enumerate(rows) if lid_pass(r) and r["text"] not in done]
    if COMMAS_ONLY:  # top-up pass: every unscored Indic chunk that has a comma (targets were comma-poor)
        order = sorted(
            (i for i in todo if rows[i]["lang"] in INDIC and re.search(r"[,،]", rows[i]["text"])),
            key=lambda i: len(rows[i]["text"]),
        )
        todo = []
    rng.shuffle(todo)
    picked = []
    for i in todo:
        lang = rows[i]["lang"]
        if have.get(lang, 0) < QUOTA[lang] * HEADROOM:
            have[lang] = have.get(lang, 0) + 1
            picked.append(i)
    if not COMMAS_ONLY:
        order = sorted(picked, key=lambda i: len(rows[i]["text"]))
    print("to score", len(order), "already", len(done), flush=True)
    s = 0
    while s < len(order):
        idx = order[s : s + batch]  # small batches: the 262k-vocab logits dominate memory and large ones swap
        s += len(idx)
        enc = tok(
            [rows[i]["text"] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS
        )
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[:, :-1]
            tgt = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].float()
            lp = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none").float()
            vals = ((lp * mask).sum(1) / mask.sum(1)).tolist()
        for i, v in zip(idx, vals):
            out.write(json.dumps({**rows[i], "nll": round(v, 4)}, ensure_ascii=False) + "\n")
        if (s // batch) % 250 == 0:
            out.flush()
            print("nll", s, "/", len(order), flush=True)
    out.close()


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("lid", "all") or not os.path.exists("raw/chunks_lid.jsonl"):
        rows = [json.loads(line) for line in open("raw/chunks.jsonl")]
        lid(rows)
        with open("raw/chunks_lid.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("lid done", sum(map(lid_pass, rows)), "/", len(rows), "pass", flush=True)
    if what in ("nll", "all"):
        rows = [json.loads(line) for line in open("raw/chunks_lid.jsonl")]
        nll(rows, "raw/chunks_scored.jsonl")
    print("DONE")


if __name__ == "__main__":
    main()
