"""The meaning check: the gate for every training pair and the main test metric."""

import pytest

from quill.check.guard import SELF_TEST_CASES, check, negations, norm_words, numbers


@pytest.mark.parametrize(("raw", "out", "lang", "preset", "want"), SELF_TEST_CASES)
def test_self_test_cases(raw, out, lang, preset, want):
    assert check(raw, out, lang, preset) == want


def test_minimal_rejects_any_changed_word():
    assert "words" in check("send the report today", "Send the file today.", "en", "minimal")


def test_balanced_allows_dropping_fillers():
    assert check("um send the report today", "Send the report today.", "en", "balanced") == []


def test_numbers_compare_by_value_not_spelling():
    assert numbers("three thousand", "en") == numbers("3,000", "en")


def test_negation_markers_found():
    assert negations("I will not come", "en") and not negations("I will come", "en")


def test_norm_words_ignores_case_and_punctuation():
    assert norm_words("Hello, World!", "en") == norm_words("hello world", "en")
