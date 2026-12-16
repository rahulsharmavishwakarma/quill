"""Text for the foreign-language slice. Resumable; no audio is downloaded.

- FineWeb-2 (ODC-By 1.0): whole row groups (1,000 docs each) read remotely, so only a few MB per language.
- YODAS manual captions (CC-BY): first 3 text files of each missing shard.
- FLEURS transcripts (CC-BY-4.0): dev.tsv only, for the held-out test set.
"""

import json
import os
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

# Chosen from models/languages.json: supported by >=4 of Vesper's speech models.
FOREIGN = {  # lang: (FineWeb-2 config, docs to keep, FLEURS code, YODAS shard)
    "de": ("deu_Latn", 12000, "de_de", None),
    "es": ("spa_Latn", 12000, "es_419", None),
    "fr": ("fra_Latn", 12000, "fr_fr", None),
    "it": ("ita_Latn", 12000, "it_it", "it000"),
    "pt": ("por_Latn", 12000, "pt_br", "pt000"),
    "nl": ("nld_Latn", 6000, "nl_nl", "nl000"),
    "pl": ("pol_Latn", 6000, "pl_pl", "pl000"),
    "ru": ("rus_Cyrl", 6000, "ru_ru", "ru000"),
    "ja": ("jpn_Jpan", 6000, "ja_jp", None),
}
api, fs = HfApi(), HfFileSystem()
os.makedirs("raw/fineweb2", exist_ok=True)
os.makedirs("raw/fleurs", exist_ok=True)
only = set(sys.argv[1:])

for lang, (cfg, want, fleurs, yodas) in FOREIGN.items():
    if only and lang not in only:
        continue
    hf_hub_download("google/fleurs", f"data/{fleurs}/dev.tsv", repo_type="dataset", local_dir="raw/fleurs")
    if yodas:
        files = sorted(
            i.path for i in api.list_repo_tree("espnet/yodas", repo_type="dataset", path_in_repo=f"data/{yodas}/text")
        )
        for f in files[:3]:
            hf_hub_download("espnet/yodas", f, repo_type="dataset", local_dir="raw/yodas")
    out = f"raw/fineweb2/{lang}.jsonl"
    if os.path.exists(out) and sum(1 for _ in open(out)) >= want:
        print(lang, "already", flush=True)
        continue
    shards = sorted(
        f.path
        for f in api.list_repo_tree("HuggingFaceFW/fineweb-2", path_in_repo=f"data/{cfg}/train", repo_type="dataset")
    )
    kept = 0
    with open(out, "w", encoding="utf-8") as w:
        for shard in shards[:: max(1, len(shards) // 6)]:  # spread over several crawl shards
            p = pq.ParquetFile(fs.open(f"datasets/HuggingFaceFW/fineweb-2/{shard}", block_size=8 * 2**20))
            for rg in range(0, p.metadata.num_row_groups, max(1, p.metadata.num_row_groups // 4))[:4]:
                t = p.read_row_group(rg, columns=["text", "url", "language_score", "minhash_cluster_size"])
                for r in t.to_pylist():
                    if r["language_score"] >= 0.95:
                        w.write(
                            json.dumps({"lang": lang, "url": r["url"], "text": r["text"]}, ensure_ascii=False) + "\n"
                        )
                        kept += 1
                if kept >= want:
                    break
            if kept >= want:
                break
    print(lang, "fineweb2 docs", kept, flush=True)
print("DONE", flush=True)
