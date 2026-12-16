"""Build Vesper Quill Bench: every system's output on identical prompts, with per-item verdicts and scores.

    uv run python -m quill.bench OUT_DIR --pack pack --system NAME=PREDS.jsonl[:subset] ...

Writes Parquet tables to OUT_DIR/data/ and OUT_DIR/summary.json:
- `prompts`: one row per eval prompt (set, lang, preset, input, reference, in_subset).
- `predictions`: one row per (system, prompt): the output, the meaning-check verdict and reasons, exact,
  unchanged, and the punctuation counts that F1 is computed from.
- `scores`: per (system, set, lang) and per (system, set, "all"): n, fail %, punctuation F1 (all marks and
  `.`, `,`, `?`), exact %, unchanged %.

A system marked `:subset` was run only on the fixed subset (`generate --per-lang 40`); its scores cover just
those rows, and `scope` says so. Systems run on every prompt can be compared on the subset too
(`prompts.in_subset`).
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from quill.train.generate import subset
from quill.train.score import f1, fidelity, punct_counts, read_gz

SETS = ("fleurs_test", "heldout_web", "rule_val", "teacher_val")


def predictions(name, path, prompts):
    rows = []
    for line in open(path, encoding="utf-8"):
        p = json.loads(line)
        r = prompts.get(p["id"])
        if r is None:
            continue
        out = p["output"]
        reasons = fidelity(r, out)
        c = punct_counts(r["reference"], out, r["lang"]) if r["reference"] else collections.Counter()
        rows.append(
            {
                "system": name,
                "id": r["id"],
                "set": r["set"],
                "lang": r["lang"],
                "output": out,
                "fail": bool(reasons),
                "reasons": list(reasons),
                "exact": out.strip() == (r["reference"] or "").strip(),
                "unchanged": out.strip() == r["input"].strip(),
                **{f"punct_{k}": c[k] for k in ("tp", "fp", "fn")},
            }
        )
        for mark, label in ((".", "period"), (",", "comma"), ("?", "question")):
            for k in ("tp", "fp", "fn"):
                rows[-1][f"{label}_{k}"] = c[f"{mark}{k}"]
    return rows


def scores(name, scope, rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["set"], r["lang"])].append(r)
        groups[(r["set"], "all")].append(r)
    out = []
    for (s, lang), g in sorted(groups.items()):
        n = len(g)

        def counts(prefix, g=g):
            return collections.Counter({k: sum(r[f"{prefix}_{k}"] for r in g) for k in ("tp", "fp", "fn")})

        out.append(
            {
                "system": name,
                "scope": scope,
                "set": s,
                "lang": lang,
                "n": n,
                "fail": round(100 * sum(r["fail"] for r in g) / n, 2),
                "punct_f1": f1(counts("punct")),
                "period_f1": f1(counts("period")),
                "comma_f1": f1(counts("comma")),
                "question_f1": f1(counts("question")),
                "exact": round(100 * sum(r["exact"] for r in g) / n, 2),
                "unchanged": round(100 * sum(r["unchanged"] for r in g) / n, 2),
            }
        )
    return out


def write(out, name, rows):
    path = out / "data" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--pack", default=Path("pack"), type=Path)
    ap.add_argument("--per-lang", type=int, default=40, help="the fixed subset (generate --per-lang)")
    ap.add_argument("--system", action="append", required=True, help="NAME=PATH.jsonl, or NAME=PATH.jsonl:subset")
    a = ap.parse_args(argv)
    evals = read_gz(a.pack / "eval.jsonl.gz")
    prompts = {r["id"]: r for r in evals}
    in_subset = {r["id"] for r in subset(evals, a.per_lang)}
    write(
        a.out,
        "prompts",
        [
            {k: r[k] for k in ("id", "set", "lang", "preset", "input", "reference")}
            | {"in_subset": r["id"] in in_subset}
            for r in evals
        ],
    )
    all_preds, all_scores, summary = [], [], {}
    for spec in a.system:
        name, path = spec.split("=", 1)
        scope = "subset" if path.endswith(":subset") else "full"
        path = path.removesuffix(":subset")
        rows = predictions(name, path, prompts)
        all_preds += rows
        all_scores += scores(name, scope, rows)
        if scope == "full":  # also score full-run systems on the subset, for comparison with subset-only systems
            all_scores += scores(name, "subset", [r for r in rows if r["id"] in in_subset])
        summary[name] = {"scope": scope, "rows": len(rows)}
        print(f"{name}: {len(rows)} predictions ({scope})")
    write(a.out, "predictions", all_preds)
    write(a.out, "scores", all_scores)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
