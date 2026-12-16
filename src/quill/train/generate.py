"""Greedy outputs of one writer on every eval prompt: resumable, length-batched, OOM-safe.

    python -m quill.train.generate --model RUNS/qwen/export --name qwen --out ROOT/preds          # a fine-tuned student
    python -m quill.train.generate --model Qwen/Qwen3.5-0.8B --mode app --name baseline --out ROOT/preds

Backends (`--backend`): `hf` (transformers, CUDA or MPS), `mlx` (mlx-lm on Apple silicon; `--model` an MLX
dir) and `llama` (a running llama-server at `--server`; `--model` is then only the tokenizer source, the HF or
MLX dir, used for prompt text and the new-token budget). All are greedy with the same prompts and budgets.
`--per-lang K` keeps a fixed subset (up to K rows per eval set and language, chosen by id hash) for comparing
quantizations quickly.

`--mode chat` serves the model with its own chat template and the app's custom-model system prompt (how a
fine-tuned student runs in Vesper); `--mode app` sends the shipped built-in Qwen3.5 prompt verbatim (the
baseline). Outputs are appended to <out>/<name>.jsonl per batch, so a rerun skips finished prompts;
<name>.done marks completion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from quill.runtime.batching import is_oom
from quill.runtime.gpu import empty_device_cache
from quill.train.data import prompt_text, read_gz

THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pack", default="pack", type=Path)
    ap.add_argument("--mode", choices=["chat", "app"], default="chat")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per set (smoke tests)")
    ap.add_argument("--batch-tokens", type=int, default=131072, help="prompt + new tokens per batch")
    ap.add_argument("--max-rows", type=int, default=384)
    ap.add_argument("--backend", choices=["hf", "mlx", "llama"], default="hf")
    ap.add_argument("--server", default="http://127.0.0.1:8090", help="llama-server URL (--backend llama)")
    ap.add_argument("--parallel", type=int, default=8, help="concurrent requests (--backend llama)")
    ap.add_argument("--per-lang", type=int, default=0, help="fixed subset: up to K rows per set and language")
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    rows = read_gz(a.pack / "eval.jsonl.gz")
    if a.sets:
        rows = [r for r in rows if r["set"] in a.sets]
    if a.limit:
        seen = {}
        rows = [r for r in rows if seen.setdefault(r["set"], []).append(1) or len(seen[r["set"]]) <= a.limit]
    if a.per_lang:
        rows = subset(rows, a.per_lang)
    a.out.mkdir(parents=True, exist_ok=True)
    out_path, done_path = a.out / f"{a.name}.jsonl", a.out / f"{a.name}.done"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.open() if line.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{a.name}: {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        done_path.write_text(str(len(done)))
        return
    tok = AutoTokenizer.from_pretrained(a.model)
    texts = [r["app_prompt"] if a.mode == "app" else prompt_text(tok, r["messages"]) for r in todo]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    budget = [min(1024, int(1.6 * len(tok(r["input"], add_special_tokens=False)["input_ids"])) + 24) for r in todo]
    if a.backend == "mlx":
        return run_mlx(a, todo, ids, budget, out_path, done_path, len(done))
    if a.backend == "llama":
        return run_llama(a, todo, texts, budget, out_path, done_path, len(done))
    from quill.train.trainer import load_model

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_model(a.model, device, "sdpa")
    model.to(torch.bfloat16).eval()
    eos = stop_ids(model, tok)
    print(f"stop tokens: {eos}", flush=True)
    order = sorted(range(len(todo)), key=lambda i: len(ids[i]) + budget[i], reverse=True)
    max_rows, start, pos = a.max_rows, time.time(), 0
    with out_path.open("a", encoding="utf-8") as out:
        while pos < len(order):
            longest = len(ids[order[pos]]) + budget[order[pos]]
            n = max(1, min(max_rows, a.batch_tokens // longest, len(order) - pos))
            batch = order[pos : pos + n]
            try:
                texts_out = run_batch(
                    model, tok, [ids[i] for i in batch], max(budget[i] for i in batch), pad_id, device, eos
                )
            except Exception as error:  # noqa: BLE001
                if not is_oom(error) or n == 1:
                    raise
                max_rows = max(1, n // 2)
                print(f"OOM at {n} rows; retrying with {max_rows}", flush=True)
                empty_device_cache()
                continue
            for i, text in zip(batch, texts_out):
                r = todo[i]
                out.write(
                    json.dumps({"id": r["id"], "set": r["set"], "lang": r["lang"], "output": text}, ensure_ascii=False)
                    + "\n"
                )
            out.flush()
            pos += n
            rate = pos / (time.time() - start)
            print(
                f"{a.name}: {pos}/{len(order)} ({rate:.1f}/s, eta {(len(order) - pos) / rate / 60:.0f} min)", flush=True
            )
    done_path.write_text(str(len(done) + len(order)))


def subset(rows, k):
    """Up to k rows per (set, language), the same rows every time: lowest sha1(id) first."""
    groups = {}
    for r in rows:
        groups.setdefault((r["set"], r["lang"]), []).append(r)
    keep = set()
    for g in groups.values():
        keep.update(r["id"] for r in sorted(g, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())[:k])
    return [r for r in rows if r["id"] in keep]


def write_rows(out, rows, texts):
    for r, text in zip(rows, texts):
        out.write(
            json.dumps(
                {"id": r["id"], "set": r["set"], "lang": r["lang"], "output": THINK.sub("", text).strip()},
                ensure_ascii=False,
            )
            + "\n"
        )
    out.flush()


def progress(name, pos, total, start):
    rate = pos / (time.time() - start)
    print(f"{name}: {pos}/{total} ({rate:.1f}/s, eta {(total - pos) / rate / 60:.0f} min)", flush=True)


def run_mlx(a, todo, ids, budget, out_path, done_path, n_done, chunk=32):
    """mlx-lm batch generation (greedy), chunks of similar length; stops on the model's eos ids."""
    from mlx_lm import batch_generate, load

    model, tok = load(str(a.model))
    print(f"mlx stop tokens: {sorted(tok.eos_token_ids)}", flush=True)
    order = sorted(range(len(todo)), key=lambda i: len(ids[i]), reverse=True)
    start = time.time()
    with out_path.open("a", encoding="utf-8") as out:
        for pos in range(0, len(order), chunk):
            batch = order[pos : pos + chunk]
            res = batch_generate(model, tok, [ids[i] for i in batch], max_tokens=[budget[i] for i in batch])
            write_rows(out, [todo[i] for i in batch], res.texts)
            progress(a.name, pos + len(batch), len(order), start)
    done_path.write_text(str(n_done + len(order)))


def run_llama(a, todo, texts, budget, out_path, done_path, n_done):
    """Greedy completions from a running llama-server (it stops on the GGUF's end-of-generation tokens)."""

    def complete(i):
        body = {"prompt": texts[i], "n_predict": budget[i], "temperature": 0.0, "top_k": 1, "cache_prompt": True}
        req = Request(
            a.server.rstrip("/") + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())["content"]

    start, chunk = time.time(), a.parallel * 8
    with out_path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(a.parallel) as ex:
        for pos in range(0, len(todo), chunk):
            idx = list(range(pos, min(pos + chunk, len(todo))))
            write_rows(out, [todo[i] for i in idx], list(ex.map(complete, idx)))
            progress(a.name, idx[-1] + 1, len(todo), start)
    done_path.write_text(str(n_done + len(todo)))


def stop_ids(model, tok):
    """Every end-of-turn id: the model's configured eos plus the chat template's turn end, so a model whose
    exported generation config lost <|im_end|> still stops after its answer."""
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, list) else [ids] if ids is not None else [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in ("<|im_end|>", "<end_of_turn>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return sorted(ids)


@torch.no_grad()
def run_batch(model, tok, seqs, new_tokens, pad_id, device, eos=None):
    longest = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for i, s in enumerate(seqs):
        input_ids[i, longest - len(s) :] = torch.tensor(s)
        mask[i, longest - len(s) :] = 1
    gen = model.generate(
        input_ids=input_ids.to(device),
        attention_mask=mask.to(device),
        max_new_tokens=new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=pad_id,
        eos_token_id=eos,
    )
    texts = tok.batch_decode(gen[:, longest:], skip_special_tokens=True)
    return [THINK.sub("", t).strip() for t in texts]


if __name__ == "__main__":
    main()
