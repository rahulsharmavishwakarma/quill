"""Render the training pairs and eval prompts with the app's exact prompts (Mac side).

`prompts.py` reads the prompt strings from the Vesper source, which the training VM does not have, so
everything is rendered here into `pack/`:

- `train.jsonl.gz`, `val.jsonl.gz`: rule + teacher pairs as chat messages (system, user, assistant),
  with a sampling weight `w` (teacher pairs 2 by default; quill.train.trainer does not use it yet, so every row is
  sampled once per epoch).
- `eval.jsonl.gz`: every eval prompt. `messages` (system, user) is the custom-model path a fine-tuned
  student is served with; `app_prompt` is the shipped built-in Qwen3.5 path (`nonthinking_prompt`), used
  for the baseline.

    python -m quill.train.pack [--teacher-weight 2]
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path

from quill.prompts import app_qwen_prompt, personalization, system_instruction, to_messages

DATA = Path(".")  # the work directory: data/, eval/ (run from the repo root)

OUT = Path("pack")
EVAL_SETS = {  # name -> (path, default preset, default intent)
    "fleurs_test": ("eval/fleurs_test.jsonl", "minimal", "verbatim"),
    "heldout_web": ("eval/heldout_web.jsonl", "minimal", "verbatim"),
    "teacher_val": ("data/teacher/val.jsonl", None, None),
    "rule_val": ("data/rule/val.jsonl", None, None),
}


def read(path):
    with open(DATA / path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_gz(name, rows):
    OUT.mkdir(exist_ok=True)
    tmp = OUT / (name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(OUT / name)
    return len(rows)


def pair_row(rec, weight, idx):
    return {
        "id": rec.get("id") or f"{rec['source']}-{idx}",
        "lang": rec["lang"],
        "source": rec["source"],
        "task": rec["task"],
        "preset": rec["preset"],
        "w": weight,
        "messages": to_messages(rec),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-weight", type=float, default=2.0)
    a = ap.parse_args(argv)
    counts = {}
    for split in ("train", "val"):
        rows = []
        for part in ("rule", "teacher"):
            w = a.teacher_weight if part == "teacher" and split == "train" else 1.0
            rows += [pair_row(r, w, i) for i, r in enumerate(read(f"data/{part}/{split}.jsonl"))]
        counts[split] = write_gz(f"{split}.jsonl.gz", rows)
    evals = []
    for name, (path, preset0, intent0) in EVAL_SETS.items():
        for i, r in enumerate(read(path)):
            preset, intent = r.get("preset") or preset0, r.get("intent") or intent0
            spellings = r.get("spellings", [])
            target = r.get("reference") or r.get("target")
            evals.append(
                {
                    "id": r.get("id") or f"{name}-{i}",
                    "set": name,
                    "lang": r["lang"],
                    "preset": preset,
                    "task": r.get("task", "punct_full"),
                    "input": r["input"],
                    "reference": target,
                    "messages": [
                        {"role": "system", "content": system_instruction(preset, personalization(intent, spellings))},
                        {"role": "user", "content": r["input"]},
                    ],
                    "app_prompt": app_qwen_prompt(r["input"], preset, personalization(intent, spellings)),
                }
            )
    counts["eval"] = write_gz("eval.jsonl.gz", evals)
    sets = collections.Counter(e["set"] for e in evals)
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.jsonl.gz"))}
    (OUT / "PACK.json").write_text(
        json.dumps(
            {"counts": counts, "eval_sets": sets, "teacher_weight": a.teacher_weight, "sha256": digest}, indent=2
        )
    )
    print(counts, dict(sets))


if __name__ == "__main__":
    main()
