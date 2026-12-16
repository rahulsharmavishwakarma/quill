"""Download one (smallest) Sangraha Verified parquet per language. Resumable."""

from huggingface_hub import hf_hub_download

FILES = {
    "ben": 67,
    "eng": 1,
    "guj": 8,
    "hin": 31,
    "kan": 1,
    "mal": 1,
    "mar": 25,
    "ori": 4,
    "pan": 9,
    "tam": 41,
    "tel": 1,
    "urd": 16,
}
for lang, n in FILES.items():
    hf_hub_download(
        "ai4bharat/sangraha", f"verified/{lang}/data-{n}.parquet", repo_type="dataset", local_dir="raw/sangraha"
    )
    print(lang, "ok", flush=True)
print("DONE", flush=True)
