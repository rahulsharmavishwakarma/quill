"""Native-script tech terms are swapped for the Latin terms the target uses, so they are not counted as edits."""

from quill.check.translit import latinize_input


def test_devanagari_tech_terms_become_latin():
    text, terms = latinize_input("ये कॉन्फ़िग फ़ाइल है", "Ye config file hai.")
    assert text == "ये config file है" and terms == ["config", "file"]


def test_romanized_target_words_match_their_native_form():
    _, terms = latinize_input("मैं कल आऊंगा", "Main kal aaunga.")
    assert "kal" in terms


def test_native_script_target_changes_nothing():
    text, terms = latinize_input("मैं कल आऊंगा", "मैं कल आऊंगा।")
    assert terms == [] and text == "मैं कल आऊंगा"
