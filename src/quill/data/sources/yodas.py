"""Download only YODAS manual-caption text files (no audio). Resumable: skips files already present."""

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
indic = ["hi000", "ta000", "bn000", "ur000", "ml000", "mr000", "te000", "gu000", "kn000", "pa000", "or000"]
foreign = {"en000": 8, "de000": 3, "es000": 3, "fr000": 3, "ja000": 3}
plan = [(s, None) for s in indic] + list(foreign.items())
for shard, limit in plan:
    try:
        files = sorted(
            i.path for i in api.list_repo_tree("espnet/yodas", repo_type="dataset", path_in_repo=f"data/{shard}/text")
        )
    except Exception as e:
        print(shard, "ERR", e, flush=True)
        continue
    files = files[:limit] if limit else files
    for f in files:
        hf_hub_download("espnet/yodas", f, repo_type="dataset", local_dir="raw/yodas")
    print(shard, len(files), "files", flush=True)
print("DONE", flush=True)
