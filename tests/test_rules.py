"""Rule-made pairs: dictation input from punctuated text."""

import random

from quill.data.rules import add_disfluency, speechify, spoken_numbers


def test_speechify_removes_punctuation_and_case():
    assert speechify("Hello, World! I have 3,000 rupees.", "en") == "hello world i have 3000 rupees"


def test_spoken_numbers_on_speechified_text():
    assert spoken_numbers(speechify("I have 3,000 rupees.", "en"), "en") == "i have three thousand rupees"


def test_disfluency_only_adds_words():
    random.seed(0)
    base = speechify("Send the report today.", "en")
    out = add_disfluency(base, "en")
    assert [w for w in out.split() if w in base.split()] == base.split()
