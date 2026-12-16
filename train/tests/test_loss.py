"""answer_loss_sum (vocab projection on answer positions only) equals the library loss on the same labels."""
import sys

import torch

from writer.data import collate, read_gz, render
from writer.train import answer_loss_sum, load_model


def check(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    rows = read_gz("pack/val.jsonl.gz")[:4]
    batch = []
    for r in rows:
        p, c = render(tok, r["messages"])
        batch.append((tok(p, add_special_tokens=False).input_ids, tok(c, add_special_tokens=False).input_ids))
    b = collate(batch, tok.pad_token_id)
    model, frozen = load_model(name, torch.device("cpu"), "sdpa")
    model.eval()
    with torch.no_grad():
        s, n = answer_loss_sum(model, b, torch.device("cpu"))
        ref = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"]).loss
    print(name, f"ours {float(s) / n:.5f} library {float(ref):.5f} answer tokens {n} frozen {frozen / 1e6:.0f}M")
    assert abs(float(s) / n - float(ref)) < 1e-3


if __name__ == "__main__":
    for name in sys.argv[1:] or ["unsloth/gemma-3-270m-it", "Qwen/Qwen3.5-0.8B"]:
        check(name)
    print("ok")
