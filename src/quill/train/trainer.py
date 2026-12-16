"""Full fine-tune of one student model on the rendered pairs: resumable, memory-autotuned, OOM-safe.

    python -m quill.train.trainer --model Qwen/Qwen3.5-0.8B --run-dir RUNS/qwen --lr 2e-5 --vram-share 0.38

Rerunning the same command resumes from the newest loadable checkpoint (model, optimizer, scheduler, RNG
and step; the batch schedule is a pure function of seed and step). Checkpoints are atomic, listed with
their sha256 in LATEST.json for the Mac puller (scripts/colab/sync_runs.sh), optionally mirrored to
--copy-dir (Drive), written every --ckpt-minutes and on SIGTERM/SIGINT.

- Batches: length-bucketed, `--batch-tokens` padded tokens per optimizer step (fixed, so the schedule
  does not depend on the GPU). Each step is split into micro-batches sized by a memory autotune against
  this job's `--vram-share` of the GPU; on CUDA OOM the split count doubles and the step is retried.
- Loss: answer tokens only (prompt masked), summed over the whole step and divided by its answer-token
  count, so micro-batch splitting does not change the gradient. The vocabulary projection runs only on
  answer positions (Gemma's and Qwen's ~250k vocabularies make full logits the largest tensor).
- Weights fp32, compute bf16 autocast, AdamW, linear warmup then cosine to `--min-lr-ratio`.
- Validation loss every `--val-every` steps; the best weights go to best-weights.safetensors (bf16). At
  the end the best weights are exported as a Hugging Face model directory (bf16) plus model.tar, and the
  run is marked DONE (FAILED with the traceback on an error).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from quill.runtime.batching import BucketFrameSampler, OomBackoff, StepSchedule, chunk_by_budget, vram_capacity
from quill.runtime.checkpoint import (
    CheckpointManager,
    StopFlag,
    atomic_write_text,
    config_hash,
    rng_state,
    set_rng_state,
)
from quill.runtime.gpu import empty_device_cache
from quill.train.data import collate, read_gz, tokenize_split


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--pack", default="pack", type=Path)
    ap.add_argument("--cache", default=None, type=Path, help="tokenized cache (default: run dir/../../cache)")
    ap.add_argument("--export-dir", default=None, type=Path, help="HF export (default: run dir/export)")
    ap.add_argument("--copy-dir", default=None, help="optional second copy of checkpoints (e.g. Drive)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--batch-tokens", type=int, default=65536, help="padded tokens per optimizer step")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--ckpt-minutes", type=float, default=30.0)
    ap.add_argument("--keep", type=int, default=1)
    ap.add_argument("--vram-share", type=float, default=1.0)
    ap.add_argument("--micro-tokens", type=int, default=0, help="fixed micro-batch tokens (0 = autotune)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training rows (smoke tests)")
    ap.add_argument("--val-limit", type=int, default=0, help="use only the first N validation rows (smoke tests)")
    ap.add_argument("--force-new-run", action="store_true")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


class Log:
    def __init__(self, path: Path):
        self.handle = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()


def load_model(name, device, attn):
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(name)
    arch = (cfg.architectures or [""])[0]
    cls = (
        transformers.AutoModelForCausalLM if arch.endswith("ForCausalLM") else transformers.AutoModelForImageTextToText
    )
    model = cls.from_pretrained(name, dtype=torch.float32, attn_implementation=attn)
    frozen = 0
    for pname, p in model.named_parameters():  # Qwen3.5 is a vision-language checkpoint: keep its vision tower as is
        if "visual" in pname or "vision" in pname:
            p.requires_grad_(False)
            frozen += p.numel()
    return model.to(device), frozen


def decoder_and_head(model):
    head = model.get_output_embeddings()
    inner = model.model
    softcap = getattr(getattr(model.config, "text_config", model.config), "final_logit_softcapping", None)
    return inner, head, softcap


def answer_loss_sum(model, batch, device):
    """Sum of answer-token cross-entropy and the answer-token count."""
    inner, head, softcap = decoder_and_head(model)
    ids, mask, labels = (batch[k].to(device, non_blocking=True) for k in ("input_ids", "attention_mask", "labels"))
    hidden = inner(input_ids=ids, attention_mask=mask).last_hidden_state
    target = labels[:, 1:]
    keep = target != -100
    h = hidden[:, :-1][keep]
    logits = head(h).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, target[keep], reduction="sum"), int(keep.sum())


def lr_lambda(total, warmup, floor):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def main(argv=None):
    a = parse(argv)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(a.run_dir / "train.log")
    device = torch.device(
        a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    )
    cache = a.cache or a.run_dir.parent.parent / "cache"
    export = a.export_dir or a.run_dir / "export"
    cfg = {
        k: v
        for k, v in vars(a).items()
        if k
        in (
            "model",
            "epochs",
            "lr",
            "min_lr_ratio",
            "warmup",
            "weight_decay",
            "clip",
            "batch_tokens",
            "max_len",
            "seed",
            "limit",
            "val_limit",
        )
    }
    pack_meta = (a.pack / "PACK.json").read_text()
    cfg["pack"] = config_hash({"pack": pack_meta})
    chash = config_hash(cfg)
    atomic_write_text(a.run_dir / "config.json", __import__("json").dumps({**cfg, "config_hash": chash}, indent=2))
    atomic_write_text(
        a.run_dir / "command.sh", " ".join([sys.executable, "-m", "quill.train.trainer", *sys.argv[1:]]) + "\n"
    )
    manager = CheckpointManager(
        a.run_dir, a.copy_dir, keep=a.keep, every_steps=10**9, every_seconds=a.ckpt_minutes * 60, log=log
    )
    stop = StopFlag(log)
    try:
        run(a, log, device, cache, export, cfg, chash, manager, stop)
    except Exception:
        detail = traceback.format_exc()
        log(detail)
        manager.mark("FAILED", detail)
        raise
    finally:
        stop.restore()


def run(a, log, device, cache, export, cfg, chash, manager, stop):
    import json

    from safetensors.torch import load_file, save_file

    if (a.run_dir / "DONE").exists():
        log("run already DONE; nothing to do")
        return
    state = manager.restore(chash, force_new_run=a.force_new_run)
    torch.manual_seed(a.seed)
    log(
        f"device {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else device.type}), torch {torch.__version__}, "
        f"config {chash}"
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_rows = read_gz(a.pack / "train.jsonl.gz")
    if a.limit:
        train_rows = train_rows[: a.limit]
    val_rows = read_gz(a.pack / "val.jsonl.gz")
    if a.val_limit:
        val_rows = val_rows[: a.val_limit]
    t0 = time.time()
    train = tokenize_split(a.model, train_rows, cache, "train")
    val = tokenize_split(a.model, val_rows, cache, "val")
    log(f"tokenized {len(train)} train / {len(val)} val in {time.time() - t0:.0f}s")
    keep = [i for i, (p, c) in enumerate(train) if len(p) + len(c) <= a.max_len]
    if len(keep) < len(train):
        log(f"dropped {len(train) - len(keep)} rows longer than {a.max_len} tokens")
    train = [train[i] for i in keep]
    weights = [train_rows[i]["w"] for i in keep]
    lengths = [len(p) + len(c) for p, c in train]
    val = [x for x in val if len(x[0]) + len(x[1]) <= a.max_len]

    model, frozen = load_model(a.model, device, a.attn)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    log(f"model {a.model}: {n_train / 1e6:.0f}M trainable, {frozen / 1e6:.0f}M frozen")
    opt = torch.optim.AdamW(
        params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=a.weight_decay, fused=device.type == "cuda"
    )
    sampler = BucketFrameSampler(lengths, a.batch_tokens, num_buckets=40, seed=a.seed, weights=weights)
    epochs = math.ceil(a.epochs)
    schedule_full = StepSchedule(sampler, epochs, 0)
    total = int(sum(schedule_full.epoch_sizes[: int(a.epochs)]) + (a.epochs % 1) * schedule_full.epoch_sizes[-1])
    if a.max_steps:
        total = min(total, a.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, a.warmup, a.min_lr_ratio))
    start = 0
    best = None
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        set_rng_state(state["rng"], log)
        start, best = state["step"], state.get("best_val")
        del state
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ("cuda", "mps"))
    splits = initial_splits(a, model, train, lengths, pad_id, device, opt, n_train, autocast, log)
    backoff = OomBackoff(splits=splits, log=log)
    log(
        f"{total} steps ({schedule_full.epoch_sizes[0]} per epoch), {a.batch_tokens} tokens per step, "
        f"{splits} micro-batches per step; starting at step {start}"
    )

    def save(step):
        manager.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "rng": rng_state(),
                "config_hash": chash,
                "best_val": best,
            },
            step,
        )

    def validate(step):
        nonlocal best
        model.eval()
        loss_sum, count = 0.0, 0
        order = sorted(range(len(val)), key=lambda i: len(val[i][0]) + len(val[i][1]))
        vlen = [len(p) + len(c) for p, c in val]
        with torch.no_grad(), autocast:
            for chunk in chunk_by_budget(order, vlen, max(4096, a.batch_tokens // max(1, backoff.splits))):
                s, n = answer_loss_sum(model, collate([val[i] for i in chunk], pad_id), device)
                loss_sum, count = loss_sum + float(s), count + n
        model.train()
        value = loss_sum / max(1, count)
        with open(a.run_dir / "val.csv", "a") as f:
            f.write(f"{step},{value:.5f}\n")
        if best is None or value < best:
            best = value
            tmp = a.run_dir / "best-weights.safetensors.tmp"
            save_file(
                {k: v.detach().to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()},
                str(tmp),
                metadata={"step": str(step), "val_loss": f"{value:.5f}"},
            )
            os.replace(tmp, a.run_dir / "best-weights.safetensors")
            manager.publish("best-weights.safetensors", "val.csv")
        log(f"step {step}: val loss {value:.4f} (best {best:.4f})")

    schedule = StepSchedule(sampler, epochs, start)
    loader = torch.utils.data.DataLoader(
        list(range(len(train))), batch_sampler=schedule, collate_fn=lambda idx: idx, num_workers=0
    )
    model.train()
    step, t_last, tok_last = start, time.time(), 0
    if start == 0 and not (a.run_dir / "val.csv").exists():
        validate(0)
    for batch_idx in loader:
        if step >= total or stop.stop:
            break
        answer_tokens = sum(len(train[i][1]) for i in batch_idx)
        stats = {"loss": 0.0}

        def micro(sub, _weight, answer_tokens=answer_tokens, stats=stats):
            with autocast:
                s, _ = answer_loss_sum(model, collate([train[i] for i in sub], pad_id), device)
            (s / answer_tokens).backward()
            stats["loss"] += float(s.detach()) / answer_tokens

        def retry(stats=stats):
            opt.zero_grad(set_to_none=True)
            stats["loss"] = 0.0

        backoff.run(batch_idx, micro, on_retry=retry)
        gnorm = torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_last += sum(lengths[i] for i in batch_idx)
        if step % 20 == 0 or step == total:
            dt = time.time() - t_last
            rate = tok_last / dt
            eta = (total - step) * dt / 20 / 60 if step % 20 == 0 else 0
            mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
            log(
                f"step {step}/{total} loss {stats['loss']:.4f} grad {float(gnorm):.2f} lr {sched.get_last_lr()[0]:.2e} "
                f"{rate:,.0f} tok/s peak {mem:.1f} GiB eta {eta:.0f} min"
            )
            t_last, tok_last = time.time(), 0
        if step % a.val_every == 0 or step == total:
            validate(step)
        if manager.due(step) or stop.stop:
            save(step)
    if stop.stop:
        save(step)
        log(f"stopped at step {step}; rerun the same command to resume")
        return
    save(step)
    # export the best weights as a Hugging Face model (bf16) and a single tar for the Mac pull
    model.load_state_dict(
        {k: v.to(torch.float32) for k, v in load_file(str(a.run_dir / "best-weights.safetensors")).items()}
    )
    model.to(torch.bfloat16)
    model.config.use_cache = True
    export.mkdir(parents=True, exist_ok=True)
    from quill.train.generate import (
        stop_ids,  # the chat turn end must stop generation (Qwen3.5 ships no generation config)
    )

    model.generation_config.eos_token_id = stop_ids(model, tok)
    model.save_pretrained(export)
    tok.save_pretrained(export)
    (export / "quill-train.json").write_text(
        json.dumps({**cfg, "config_hash": chash, "best_val_loss": best, "steps": step}, indent=2)
    )
    tmp = a.run_dir / "model.tar.tmp"
    with tarfile.open(tmp, "w") as tar:
        tar.add(export, arcname="model")
    os.replace(tmp, a.run_dir / "model.tar")
    manager.publish("model.tar", "val.csv")
    manager.mark("DONE", f"best val loss {best:.4f} at {step} steps")
    log(f"DONE: exported {export}")


def initial_splits(a, model, train, lengths, pad_id, device, opt, n_train, autocast, log):
    """Micro-batches per step: from --micro-tokens, or a memory autotune on the longest rows."""
    if a.micro_tokens:
        return max(1, math.ceil(a.batch_tokens / a.micro_tokens))
    if device.type != "cuda":
        return max(1, math.ceil(a.batch_tokens / 4096))
    capacity = vram_capacity(a.vram_share)
    optimizer_bytes = 0 if opt.state else 8 * n_train  # AdamW moments, allocated at the first step
    order = sorted(range(len(train)), key=lengths.__getitem__, reverse=True)
    best = 1024
    budget = 4096
    while budget <= a.batch_tokens:
        rows = chunk_by_budget(order, lengths, budget)[0]
        try:
            torch.cuda.reset_peak_memory_stats()
            with autocast:
                s, n = answer_loss_sum(model, collate([train[i] for i in rows], pad_id), device)
            (s / max(1, n)).backward()
            peak = torch.cuda.max_memory_allocated() + optimizer_bytes
        except torch.OutOfMemoryError:
            peak = float("inf")
        model.zero_grad(set_to_none=True)
        empty_device_cache()
        log(f"autotune: {budget} tokens -> {peak / 2**30:.1f} GiB of {capacity / 2**30:.1f} GiB")
        if peak > 0.85 * capacity:
            break
        best = budget
        budget *= 2
    return max(1, math.ceil(a.batch_tokens / best))


if __name__ == "__main__":
    main()
