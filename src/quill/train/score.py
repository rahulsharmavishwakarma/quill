"""Score model outputs: meaning-check failures, punctuation F1 against gold, exact and unchanged rates.

    python -m quill.train.score --preds ROOT/preds --out ROOT/results [--pack pack]

For every system (<preds>/<name>.jsonl), set and language:
- `fail`: share of outputs the meaning check rejects (`guard.check` with the prompt's preset: Minimal must keep
  every word; Balanced keeps the edit budget, numbers, negation and script). For Indic Balanced prompts the
  input's native-script tech terms are swapped for the output's Latin ones first (`translit.latinize_input`),
  as in the teacher verify, so writing "config" for "कॉन्फ़िग" is not counted as an edit.
- `punct_f1` (and `.`, `,`, `?` separately): marks after each word (each character in Japanese), compared with
  the reference over aligned words; marks at unaligned words count as misses or false marks.
- `exact`: output equals the reference; `unchanged`: output equals the input (the model did nothing).
Writes <out>/<name>.json and <out>/summary.md.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import gzip
import json
from pathlib import Path

from quill.check.guard import check

INDIC = {"hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "ur"}
MARK = {
    ".": ".",
    "।": ".",
    "॥": ".",
    "۔": ".",
    "。": ".",
    "?": "?",
    "؟": "?",
    "？": "?",
    "!": "!",
    "！": "!",
    ",": ",",
    "،": ",",
    "、": ",",
    "，": ",",
    ";": ";",
    "؛": ";",
    ":": ":",
    "：": ":",
}
SKIP = set("\"'“”‘’«»„()[]{}「」『』-–—…")


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def units(text, lang):
    """[(unit, frozenset of marks after it)]: words, or characters for Japanese."""
    out = []
    if lang == "ja":
        for ch in text:
            if ch in MARK:
                if out:
                    out[-1][1].add(MARK[ch])
            elif not ch.isspace() and ch not in SKIP:
                out.append((ch, set()))
    else:
        for token in text.split():
            core = token.strip("".join(MARK) + "".join(SKIP))
            marks = {MARK[c] for c in token[len(token.rstrip("".join(MARK) + "".join(SKIP))) :] if c in MARK}
            if core:
                out.append((core.lower(), marks))
            elif out:
                out[-1][1].update(marks)
    return [(u, frozenset(m)) for u, m in out]


def punct_counts(ref, hyp, lang):
    r, h = units(ref, lang), units(hyp, lang)
    counts = collections.Counter()
    sm = difflib.SequenceMatcher(None, [u for u, _ in r], [u for u, _ in h], autojunk=False)
    matched_r, matched_h = set(), set()
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            i, j = block.a + k, block.b + k
            matched_r.add(i)
            matched_h.add(j)
            for m in r[i][1] | h[j][1]:
                key = "tp" if m in r[i][1] and m in h[j][1] else ("fn" if m in r[i][1] else "fp")
                counts[key] += 1
                counts[f"{m}{key}"] += 1
    for i, (_, ms) in enumerate(r):
        if i not in matched_r:
            for m in ms:
                counts["fn"] += 1
                counts[f"{m}fn"] += 1
    for j, (_, ms) in enumerate(h):
        if j not in matched_h:
            for m in ms:
                counts["fp"] += 1
                counts[f"{m}fp"] += 1
    return counts


def f1(c, prefix=""):
    tp, fp, fn = c[f"{prefix}tp"], c[f"{prefix}fp"], c[f"{prefix}fn"]
    return round(200 * tp / (2 * tp + fp + fn), 1) if tp + fp + fn else None


def fidelity(row, output):
    raw = row["input"]
    if row["preset"] == "balanced" and row["lang"] in INDIC:
        try:
            from quill.check.translit import latinize_input

            raw, _ = latinize_input(raw, output)
        except ImportError:
            pass
    return check(raw, output, row["lang"], row["preset"])


def score_file(path, prompts):
    groups = collections.defaultdict(
        lambda: {
            "n": 0,
            "fail": 0,
            "exact": 0,
            "unchanged": 0,
            "punct": collections.Counter(),
            "reasons": collections.Counter(),
        }
    )
    for line in path.open(encoding="utf-8"):
        p = json.loads(line)
        row = prompts.get(p["id"])
        if row is None:
            continue
        out = p["output"]
        reasons = fidelity(row, out)
        for key in ((row["set"], row["lang"]), (row["set"], "all")):
            g = groups[key]
            g["n"] += 1
            g["fail"] += bool(reasons)
            g["reasons"].update(reasons)
            g["exact"] += out.strip() == (row["reference"] or "").strip()
            g["unchanged"] += out.strip() == row["input"].strip()
            if row["reference"]:
                g["punct"] += punct_counts(row["reference"], out, row["lang"])
    result = collections.defaultdict(dict)
    for (s, lang), g in sorted(groups.items()):
        n = g["n"]
        result[s][lang] = {
            "n": n,
            "fail": round(100 * g["fail"] / n, 1),
            "exact": round(100 * g["exact"] / n, 1),
            "unchanged": round(100 * g["unchanged"] / n, 1),
            "punct_f1": f1(g["punct"]),
            "period_f1": f1(g["punct"], "."),
            "comma_f1": f1(g["punct"], ","),
            "question_f1": f1(g["punct"], "?"),
            "reasons": dict(g["reasons"].most_common(5)),
        }
    return result


def summary(results):
    sets = ["fleurs_test", "heldout_web", "rule_val", "teacher_val"]
    lines = ["| System | " + " | ".join(f"{s} fail % / punct F1" for s in sets) + " |", "|---" * (len(sets) + 1) + "|"]
    for name, res in results.items():
        cells = []
        for s in sets:
            g = res.get(s, {}).get("all")
            cells.append(f"{g['fail']} / {g['punct_f1']}" if g else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    langs = sorted({lang for res in results.values() for lang in res.get("fleurs_test", {}) if lang != "all"})
    lines += [
        "",
        "FLEURS held-out by language (fail % / punct F1 / comma F1):",
        "",
        "| Lang | " + " | ".join(results) + " |",
        "|---" * (len(results) + 1) + "|",
    ]
    for lang in langs:
        cells = []
        for res in results.values():
            g = res.get("fleurs_test", {}).get(lang)
            cells.append(f"{g['fail']} / {g['punct_f1']} / {g['comma_f1']}" if g else "-")
        lines.append(f"| {lang} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pack", default=Path("pack"), type=Path)
    a = ap.parse_args(argv)
    prompts = {r["id"]: r for r in read_gz(a.pack / "eval.jsonl.gz")}
    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for path in sorted(a.preds.glob("*.jsonl")):
        results[path.stem] = score_file(path, prompts)
        (a.out / f"{path.stem}.json").write_text(json.dumps(results[path.stem], indent=1, ensure_ascii=False))
    text = summary(results)
    (a.out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
