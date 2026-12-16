"""The vendored app prompts: exact shape of what the app sends, so training matches serving."""

import json

from quill import prompts


def test_vendored_prompts_have_every_part():
    assert set(prompts._P) == {"minimal", "balanced", "nonthinking_template", "embedded_suffix", "intent_text"}
    assert set(prompts.INTENT_TEXT) == {"verbatim", "note", "message", "technical"}


def test_system_instruction_is_preset_plus_suffix():
    for preset, text in (("minimal", prompts.MINIMAL), ("balanced", prompts.BALANCED)):
        sys = prompts.system_instruction(preset)
        assert sys.startswith(text) and sys.endswith(prompts._P["embedded_suffix"])


def test_app_prompt_embeds_instruction_and_raw():
    out = prompts.app_qwen_prompt("can you check the build", "minimal")
    assert prompts.MINIMAL in out and "can you check the build" in out and "{raw}" not in out


def test_personalization_is_empty_for_plain_verbatim():
    assert prompts.personalization("verbatim", []) == ""


def test_personalization_carries_spellings_as_json():
    text = prompts.personalization("message", ["Priya", "Kubernetes"])
    payload = json.loads(text.strip().splitlines()[-1])
    assert payload == {"examples": [], "spellings": ["Priya", "Kubernetes"]}


def test_to_messages_roles():
    rec = {"preset": "minimal", "intent": "verbatim", "input": "hi there", "target": "Hi there."}
    msgs = prompts.to_messages(rec)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[1]["content"] == "hi there" and msgs[2]["content"] == "Hi there."
