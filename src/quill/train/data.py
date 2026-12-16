"""Tokenize rendered chat pairs for one student: prompt tokens are masked, the answer is the loss.

The prompt is the student's own chat template with the generation prompt (thinking off), exactly what it
is served with; the completion is whatever the template appends for the assistant turn (answer + end of
turn). Prompt and completion are tokenized separately, as at inference. The result is cached per tokenizer
(`<cache>/<slug>-<split>.pt`, atomic), so a resumed run does not tokenize again.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

_TOK = None


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def render(tok, messages):
    """(prompt text, completion text) for a chat whose last message is the assistant's."""
    kw = {"enable_thinking": False}
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(messages, tokenize=False, **kw)
    answer = messages[-1]["content"]
    if full.startswith(prompt) and answer in full[len(prompt) :]:
        return prompt, full[len(prompt) :]
    # templates that render the final assistant turn differently (Qwen's empty think block): answer + end of turn
    end = full[full.rindex(answer) + len(answer) :] if answer in full else (tok.eos_token or "")
    return prompt, answer + end


def prompt_text(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _init(name):
    global _TOK
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(name)


def _encode(row):
    prompt, completion = render(_TOK, row["messages"])
    p = _TOK(prompt, add_special_tokens=False)["input_ids"]
    c = _TOK(completion, add_special_tokens=False)["input_ids"]
    return p, c


def tokenize_split(name, rows, cache_dir, split, workers=None):
    """List of (prompt ids, completion ids) for `rows`, cached under cache_dir."""
    slug = name.replace("/", "--")
    key = hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"{slug}-{split}-{key}.pt"
    if path.exists():
        return torch.load(path)
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(name,)) as ex:
        out = list(ex.map(_encode, rows, chunksize=256))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(out, tmp)
    os.replace(tmp, path)
    return out


def collate(batch, pad_id):
    """batch: list of (prompt ids, completion ids) -> padded input_ids, attention_mask, labels (-100 on prompt)."""
    longest = max(len(p) + len(c) for p, c in batch)
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), longest), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), longest), dtype=torch.long)
    for i, (p, c) in enumerate(batch):
        seq = list(p) + list(c)
        ids[i, : len(seq)] = torch.tensor(seq)
        labels[i, len(p) : len(seq)] = torch.tensor(c)
        mask[i, : len(seq)] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}
