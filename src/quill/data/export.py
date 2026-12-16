"""Build the public Vesper Quill dataset (Parquet) from the local training and eval data.

    uv run --with pyarrow python -m quill.data.export OUT_DIR

Configs and splits (each row keeps `source`, so its licence is traceable):
- `rule`:    train / validation   pairs made from punctuated web text and captions (Sangraha, FineWeb-2, YODAS)
- `teacher`: train / validation   dictations written by a teacher model, kept only when they pass the meaning check
- `eval`:    fleurs / fleurs_dev / heldout_web   gold-punctuated references and their spoken-style inputs

Web-derived rows (rule, heldout_web) whose text holds a phone-number-like digit run or an e-mail address are left
out of the release. They were public already, but a dictation dataset has no need for them. Teacher rows are
synthetic and kept as they are. Prints counts and writes `stats.json`.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(".")  # the work directory: data/, eval/ (run from the repo root)
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d -]{8,}\d)(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def row_id(r, prefix):
    key = "\0".join(
        [r["lang"], r.get("preset", ""), r.get("task", ""), r["input"], r.get("target", r.get("reference", ""))]
    )
    return prefix + hashlib.sha1(key.encode()).hexdigest()[:12]


def private_like(r):
    text = r["input"] + " " + r.get("target", r.get("reference", ""))
    return bool(PHONE.search(text) or EMAIL.search(text))


def write(out, config, split, records, fields):
    table = pa.Table.from_pylist([{k: r.get(k) for k in fields} for r in records])
    path = out / "data" / config / f"{split}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return len(records)


def main(out):
    out = Path(out)
    stats = collections.defaultdict(dict)
    rule_fields = ["id", "lang", "source", "task", "preset", "intent", "mixed", "spellings", "input", "target"]
    teacher_fields = [
        "id",
        "lang",
        "source",
        "kind",
        "style",
        "task",
        "preset",
        "intent",
        "spellings",
        "input",
        "target",
    ]
    eval_fields = ["id", "lang", "source", "input", "reference"]
    for split, name in (("train", "train"), ("val", "validation")):
        rule = rows(HERE / f"data/rule/{split}.jsonl")
        keep = [r for r in rule if not private_like(r)]
        for r in keep:
            r["id"] = row_id(r, "r")
        stats["rule"][name] = write(out, "rule", name, keep, rule_fields)
        stats["rule"][f"{name}_dropped_private_like"] = len(rule) - len(keep)
        teacher = rows(HERE / f"data/teacher/{split}.jsonl")
        for r in teacher:
            r["id"] = row_id(r, "t")
        stats["teacher"][name] = write(out, "teacher", name, teacher, teacher_fields)
    for split, file in (("fleurs", "fleurs_test"), ("fleurs_dev", "fleurs_dev"), ("heldout_web", "heldout_web")):
        ev = rows(HERE / f"eval/{file}.jsonl")
        keep = ev if split.startswith("fleurs") else [r for r in ev if not private_like(r)]
        stats["eval"][split] = write(out, "eval", split, keep, eval_fields)
        if len(keep) != len(ev):
            stats["eval"][f"{split}_dropped_private_like"] = len(ev) - len(keep)
    langs = collections.Counter()
    for config in ("rule", "teacher"):
        for r in rows(HERE / f"data/{config}/train.jsonl"):
            langs[r["lang"]] += 1
    stats["train_rows_by_lang"] = dict(sorted(langs.items()))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
