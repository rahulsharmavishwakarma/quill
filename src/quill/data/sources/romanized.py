"""Romanised Indic web text (Hinglish etc.) from FineWeb-2 (ODC-By 1.0). Single small shards; whole files."""

import json

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

WANT = {"hinglish": ("hin_Latn", 15000)}
for lang, (cfg, want) in WANT.items():
    p = hf_hub_download(
        "HuggingFaceFW/fineweb-2",
        f"data/{cfg}/train/000_00000.parquet",
        repo_type="dataset",
        local_dir="raw/fineweb2_src",
    )
    t = pq.read_table(p, columns=["text", "url", "language_score"]).to_pylist()
    t = [r for r in t if r["language_score"] >= 0.9][:want]
    with open(f"raw/fineweb2/{lang}.jsonl", "w", encoding="utf-8") as w:
        for r in t:
            w.write(json.dumps({"lang": lang, "url": r["url"], "text": r["text"]}, ensure_ascii=False) + "\n")
    print(lang, len(t), flush=True)
