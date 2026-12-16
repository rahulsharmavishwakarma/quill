# Data

Every pair maps what a speech recognizer typed (`input`) to faithful written text (`target`) under one of two presets:

- **Minimal:** punctuation and capitalization only, every word kept.
- **Balanced:** also drops fillers, accidental repeats and clearly replaced false starts.

The published result is [vesper-quill-data](https://huggingface.co/datasets/rahulsharmavishwakarma/vesper-quill-data). This page describes how it is built. All commands run from the repo root; outputs go to `raw/`, `data/` and `eval/`, which are git-ignored.

## Record format

```json
{"lang": "hi", "source": "sangraha|yodas|fineweb2|teacher", "task": "punct_full|punct_partial|identity|fillers|teacher_minimal|teacher_written",
 "preset": "minimal|balanced", "intent": "verbatim|note|message|technical", "spellings": ["useEffect"],
 "input": "<what the recognizer typed>", "target": "<faithful written text>"}
```

`quill.prompts.to_messages(record)` turns a record into chat messages with the exact system prompt the Vesper app sends. That prompt has three parts:

- the preset instruction;
- the personalization context: the app's compact, key-sorted `{"examples":[],"spellings":[...]}` JSON;
- the embedded-prompt suffix.

The strings are vendored in `src/quill/prompts.json`. Refresh them with `python -m quill.prompts --refresh /path/to/vesper/crates`.

## Languages

| Group | Languages |
|---|---|
| Main | English |
| Indian (11) | hi, bn, ta, te, kn, ml, mr, gu, pa, or, ur |
| Full-size foreign | de, es, fr, it, pt |
| Half-size foreign | nl, pl, ru, ja |
| Code-mixed | Hinglish (Latin script); Indic sentences with English words in Latin script; Tanglish (teacher data only) |

The foreign languages are those supported by at least 4 of Vesper's speech models.

## Rule pairs (`data/rule`)

```bash
uv run python -m quill.data.sources.sangraha
uv run python -m quill.data.sources.foreign
uv run python -m quill.data.sources.romanized
uv run python -m quill.data.sources.yodas
uv run python -m quill.data.sources.yodas_filter $(ls raw/yodas/data)
uv run hf download google/fleurs --repo-type dataset --include "data/*/dev.tsv" "data/*/test.tsv" --local-dir raw/fleurs
uv run python -m quill.data.fleurs
uv run python -m quill.data.lexicon
uv run --group data python -m quill.data.chunks
uv run hf download cis-lmu/glotlid model.bin --local-dir models/glotlid   # language-ID model for scoring
uv run --group data python -m quill.data.scoring all
uv run --group data python -m quill.data.scoring nll --commas
uv run python -m quill.data.rules
```

**Sources:**

- [Sangraha Verified](https://huggingface.co/datasets/ai4bharat/sangraha) (CC BY 4.0): Indic and English.
- [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0): foreign languages and Hinglish, read one row group at a time.
- [YODAS](https://huggingface.co/datasets/espnet/yodas) manual captions (CC BY 4.0): real speech in every language, filtered per video. No audio is downloaded.

**Every target passes four stages:**

1. **Rules (`chunks`):**
   - Shape: chunks of 1–3 sentences and 5–60 words that end in a sentence mark.
   - Rejected outright: URLs, brackets, symbols, lists, boilerplate, adult content, machine-transliteration sites, Hindi damaged by legacy fonts, glued words, Title-Case SEO text, ALL-CAPS and repeated words.
   - Limits: at most 2 chunks share a 5-word opening, and at most 6 come from one document.
2. **Language ID (`scoring`):** GlotLID must agree with the expected language at 0.7 confidence or more (0.5 for code-mixed chunks).
3. **Fluency (`scoring`):** Gemma 3 1B base scores every chunk. The least fluent 12% and the most repetitive 2% of each language and source are dropped.
4. **Pairs (`rules`):**
   - More artifact filters: transliterated Hinglish, missing apostrophes, split numbers, web prefixes.
   - Comma balancing: Indic web text has about half the commas of careful writing, so comma-rich chunks are preferred until each Indic language reaches at least 75% of the FLEURS rate. Malayalam reaches only 53%.
   - Per-language mark conventions (। ۔ 。 and French spacing).
   - No 8-gram overlap with FLEURS.
   - Every pair passes the meaning check.

Inputs are made by `speechify`, which removes or partly removes punctuation and casing. For the `fillers` task, `add_disfluency` inserts fillers. For some Balanced pairs, `spoken_numbers` writes numbers as words in en, de, es, fr, it, pt, nl, pl and ru.

## Teacher pairs (`data/teacher`)

```bash
uv run python -m quill.data.teacher plan
TEACHER_API_KEY=... uv run python -m quill.data.teacher run --url https://<endpoint>/v1 --model <name> --workers 8   # resumable
uv run python -m quill.data.teacher topup ml ta or ru tanglish   # optional: more scenarios for thin languages, then run again
uv run python -m quill.data.teacher verify
```

**The grid:** 23 languages, 10 developer and 10 everyday settings, 4 speaker styles (clean, rambling, self-repair, terse) and 4 output forms. The teacher returns strict JSON with thinking off. It works with any OpenAI-compatible server; for LM Studio use `--no-template-kwargs --reasoning-none`. The key is read from `TEACHER_API_KEY` or `~/.config/vesper-teacher.key` and is never printed.

**`verify` rejects an item when:**

- letters from a script the language never uses appear;
- spoken operator words are glued into code form;
- romanized native words appear in native-script text;
- Minimal changes any word;
- the Balanced (`teacher_written`) version breaks the edit budget, numbers, negation or script;
- it contains markdown;
- a Latin identifier can't be traced to the spoken words, the term list or the `spellings`.

For Indic Balanced outputs, `quill.check.translit` first swaps native-script spans that sound like the Latin terms in the target ("कॉन्फ़िग" → "config"), so writing tech terms in Latin isn't counted as an edit.

Vesper Quill 0.8B used Qwen4-35B-A3B as the teacher. That gave 27,882 pairs: 27,326 train and 556 validation, split by dictation.

## Meaning check (`quill.check.guard`)

`check(raw, output, lang, preset)` returns the reasons an output is rejected:

| Reason | Rule |
|---|---|
| `words` | Minimal: exact words, ignoring case, punctuation and digit separators (Japanese by character) |
| `budget` | Balanced: at most 20% edits after fillers are dropped |
| `numbers` | Compared by value ("three thousand" = "3000"; English handles lakh and crore; de, es, fr, it, pt, nl, pl and ru via num2words; other languages keep their digits) |
| `negation` | Per-language markers, plus suffix markers for ta, te, kn, ml, ja and Tanglish |
| `script` | The dominant script must not change |
| `length` | No large growth or shrinkage |

`python -m quill.check.guard` runs its self-tests. It accepts all 9,799 FLEURS gold references.

## Eval sets (`eval/`)

- **`fleurs_test.jsonl` (8,749; exported as the `fleurs` split):** FLEURS dev and test sentences, de-duplicated across speakers, minus 50 dev sentences per language that go to `fleurs_dev.jsonl` (1,050) for tuning.
- **`heldout_web.jsonl` (1,127):** chunks from documents never used in training.

None of these are trained on.

## Export (`quill.data.export`)

`uv run python -m quill.data.export OUT_DIR` writes the Parquet dataset: `rule`, `teacher` and `eval` configs with stable ids. It leaves out web rows with phone-number-like digit runs or e-mail addresses.
