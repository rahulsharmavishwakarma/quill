"""Punctuation F1 and the per-system scoring."""

import json

from quill.train.score import f1, punct_counts, score_file, units


def test_gold_scores_100_and_unpunctuated_scores_0():
    assert f1(punct_counts("Hello, world.", "Hello, world.", "en")) == 100.0
    assert f1(punct_counts("Hello, world.", "Hello world", "en")) == 0.0


def test_marks_map_across_scripts():
    assert units("नमस्ते।", "hi") == [("नमस्ते", frozenset({"."}))]
    assert units("明日。", "ja") == [("明", frozenset()), ("日", frozenset({"."}))]


def test_score_file_counts_failures_exact_and_unchanged(tmp_path):
    prompts = {
        "a": {
            "id": "a",
            "set": "s",
            "lang": "en",
            "preset": "minimal",
            "input": "hello world",
            "reference": "Hello, world.",
        },
        "b": {
            "id": "b",
            "set": "s",
            "lang": "en",
            "preset": "minimal",
            "input": "i am here",
            "reference": "I am here.",
        },
    }
    preds = tmp_path / "sys.jsonl"
    preds.write_text(
        json.dumps({"id": "a", "output": "Hello, world."})
        + "\n"
        + json.dumps({"id": "b", "output": "I am not here."})
        + "\n"
    )
    g = score_file(preds, prompts)["s"]["all"]
    assert g["n"] == 2 and g["exact"] == 50.0 and g["fail"] == 50.0 and g["unchanged"] == 0.0
