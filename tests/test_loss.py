"""answer_loss_sum (vocab projection on answer positions only) equals the library loss on the same labels.

Slow: downloads a small model and needs a pack (python -m quill.train.pack). Run with `pytest -m slow`.
"""

from pathlib import Path

import pytest
import torch

from quill.train.data import collate, read_gz, render
from quill.train.trainer import answer_loss_sum, load_model

PACK = Path("pack/val.jsonl.gz")


@pytest.mark.slow
@pytest.mark.skipif(not PACK.exists(), reason="no pack: run python -m quill.train.pack")
@pytest.mark.parametrize("name", ["unsloth/gemma-3-270m-it"])
def test_answer_loss_matches_library(name):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    batch = []
    for r in read_gz(PACK)[:4]:
        p, c = render(tok, r["messages"])
        batch.append((tok(p, add_special_tokens=False).input_ids, tok(c, add_special_tokens=False).input_ids))
    b = collate(batch, tok.pad_token_id)
    model, _ = load_model(name, torch.device("cpu"), "sdpa")
    model.eval()
    with torch.no_grad():
        s, n = answer_loss_sum(model, b, torch.device("cpu"))
        ref = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"]).loss
    assert abs(float(s) / n - float(ref)) < 1e-3
