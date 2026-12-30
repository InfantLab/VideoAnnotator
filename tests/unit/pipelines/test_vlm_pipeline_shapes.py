def test_label_only_from_a_one_word_answer():
    """UAT #83: a description containing "no" is text, not the answer NO."""
    from videoannotator.pipelines.vlm_annotation.vlm_pipeline import _parse_label

    assert _parse_label("TOUCH") == "TOUCH"
    assert _parse_label(" no_touch.\nThe hand is in front.") == "NO_TOUCH"
    description = "A living room. There is no adult in view; one infant, female."
    assert _parse_label(description) == description
    assert _parse_label("  ") == "EMPTY"
    for reply in ("Answer: TOUCH", "**Classification:** touch.", "Final answer: TOUCH"):
        assert _parse_label(reply) == "TOUCH"
    for text in ("No people are visible", "Answer: no people are visible", "Answer:"):
        assert _parse_label(text) == text
