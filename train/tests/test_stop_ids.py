"""Generation must stop at the chat turn end even when a model's generation config lists only one eos
(Qwen3.5 ships no generation_config.json; an export rebuilt from the model config kept only
<|endoftext|>, and every output ran on into a new "user" turn)."""
from types import SimpleNamespace

from writer.generate import stop_ids


class Tok:
    unk_token_id = None
    eos_token_id = 248044
    vocab = {"<|im_end|>": 248046, "<|endoftext|>": 248044}

    def convert_tokens_to_ids(self, t):
        return self.vocab.get(t, self.unk_token_id)


def model(eos):
    return SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=eos))


def test_adds_turn_end_to_single_eos():
    assert stop_ids(model(248044), Tok()) == [248044, 248046]


def test_keeps_list_and_ignores_missing_tokens():
    tok = Tok()
    tok.vocab = {"<end_of_turn>": 106}
    tok.eos_token_id = 1
    assert stop_ids(model([1, 106]), tok) == [1, 106]


def test_no_configured_eos():
    assert stop_ids(model(None), Tok()) == [248044, 248046]
