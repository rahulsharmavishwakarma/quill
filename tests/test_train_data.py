"""Answer-only loss masks and chat rendering."""

from quill.train.data import collate, render


def test_collate_masks_prompt_and_padding():
    b = collate([([1, 2, 3], [4, 5]), ([6], [7])], pad_id=0)
    assert b["labels"].tolist() == [[-100, -100, -100, 4, 5], [-100, 7, -100, -100, -100]]
    assert b["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]
    assert b["input_ids"].tolist() == [[1, 2, 3, 4, 5], [6, 7, 0, 0, 0]]


class ChatTok:
    """Minimal chat template: <s>role: content</s> per turn, generation prompt '<s>assistant: '."""

    eos_token = "</s>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        text = "".join(f"<s>{m['role']}: {m['content']}</s>" for m in messages)
        return text + ("<s>assistant: " if add_generation_prompt else "")


def test_render_splits_prompt_and_answer():
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hi."},
    ]
    prompt, completion = render(ChatTok(), msgs)
    assert prompt.endswith("<s>user: hi</s><s>assistant: ")
    assert completion.startswith("Hi.") and completion.endswith("</s>")
