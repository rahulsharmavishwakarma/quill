"""The published dataset: stable ids and the private-data filter."""

from quill.data.export import private_like, row_id


def test_phone_numbers_and_emails_are_flagged():
    assert private_like({"input": "call 514 644 4545 today", "target": "Call 514 644 4545 today."})
    assert private_like({"input": "mail me at a.b@example.com", "target": "Mail me at a.b@example.com."})
    assert not private_like({"input": "i have 3000 rupees", "target": "I have 3000 rupees."})


def test_row_id_depends_on_preset_and_task():
    r = {"lang": "en", "input": "hi", "target": "Hi.", "preset": "minimal", "task": "teacher_minimal"}
    assert row_id(r, "t") != row_id({**r, "preset": "balanced"}, "t") and row_id(r, "t") == row_id(dict(r), "t")
