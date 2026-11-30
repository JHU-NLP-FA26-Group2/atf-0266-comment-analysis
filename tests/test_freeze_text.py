import freeze_text as ft


def test_ligature_hash_becomes_ff_in_words_but_not_in_urls():
    """A # inside a word is restored to ff, but a # in a URL is left alone."""
    assert ft.fix_ligatures("O#ice and e#ects, see https://x.net/a#frag") == "Office and effects, see https://x.net/a#frag"


def test_attachment_that_repeats_the_body_is_detected_but_a_longer_document_is_not():
    """An attachment that repeats the body is detected; a much longer document is not."""
    body = "In Wisconsin firearms accounted for 743 deaths in 2023 and we have concerns"
    assert ft.repeats_body(body, body)
    assert not ft.repeats_body(body + " " + "more " * 300, body)


def test_only_character_identical_texts_share_a_group():
    """Two identical texts share a group; a missing full stop or a lowercase letter makes a text its own group."""
    groups = ft.group_exact({"a": "I oppose this rule.", "b": "I oppose this rule.",
                             "c": "I oppose this rule", "d": "i oppose this rule."})
    assert [(ids, text) for _, text, ids in groups] == [(["a", "b"], "I oppose this rule."), (["c"], "I oppose this rule"),
                                                        (["d"], "i oppose this rule.")]


def test_zero_width_characters_and_extra_whitespace_do_not_split_a_group():
    """A zero-width character, a newline and a non-breaking space all normalize to plain 'I oppose this rule'."""
    assert ft.normalize("I op​pose \n this\xa0rule") == "I oppose this rule"
