# tests/test_cleaning.py
"""
Tests for datacore/cleaning/{html,text,validation}.py — the text-normalization
and validation helpers that every generation tool runs LLM output through
before it ends up in a shipped dataset.

Run directly:  python tests/test_cleaning.py
Or via pytest: pytest tests/test_cleaning.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.cleaning.html import clean_html  # noqa: E402
from datacore.cleaning.text import (  # noqa: E402
    trim_after_eos,
    remove_bad_starts,
    remove_trailing_junk,
    remove_xml_tags,
    clean_answer,
    strip_quotation_marks,
    normalize_whitespace,
    strip_non_numeric,
)
from datacore.cleaning.validation import (  # noqa: E402
    is_complete_answer,
    starts_with_capital,
    contains_non_latin,
    contains_cyrillic,
    has_empty_code_blocks,
    is_emoji,
    has_quality_markers,
    has_bad_patterns,
    is_blank_response,
)


# ---------------------------------------------------------------------------
# validation.py — is_blank_response
# ---------------------------------------------------------------------------

def test_is_blank_response_none_empty_and_whitespace():
    assert is_blank_response(None)
    assert is_blank_response("")
    assert is_blank_response("   \n\t ")


def test_is_blank_response_real_content_is_not_blank():
    assert not is_blank_response("Use a stud finder first.")
    assert not is_blank_response("0")


def test_is_blank_response_reasoning_only_is_blank():
    assert is_blank_response("<think>Let me work this out...</think>")
    assert is_blank_response("<think>step one\nstep two</think>\n\n  ")


def test_is_blank_response_truncated_reasoning_is_blank():
    # Generation hit max_tokens mid-thought: no closing tag, no answer.
    assert is_blank_response("<think>Let me work this out and then")


def test_is_blank_response_reasoning_plus_answer_is_not_blank():
    assert not is_blank_response("<think>hmm</think>\nThe answer is 42.")


def test_is_blank_response_non_string_value_counts_as_content():
    assert not is_blank_response(0)
    assert not is_blank_response(["a"])


# ---------------------------------------------------------------------------
# html.py
# ---------------------------------------------------------------------------

def test_clean_html_strips_tags_and_collapses_whitespace():
    html = "<div>Hello   <b>world</b>\n\n<p>!</p></div>"
    assert clean_html(html) == "Hello world !"


def test_clean_html_empty_input():
    assert clean_html("") == ""


# ---------------------------------------------------------------------------
# text.py — trim_after_eos
# ---------------------------------------------------------------------------

def test_trim_after_eos_cuts_at_token():
    assert trim_after_eos("hello</s>garbage after", "</s>") == "hello"


def test_trim_after_eos_no_token_returns_unchanged():
    assert trim_after_eos("hello world") == "hello world"


# ---------------------------------------------------------------------------
# text.py — remove_bad_starts
# ---------------------------------------------------------------------------

def test_remove_bad_starts_strips_known_prefix():
    assert remove_bad_starts("Answer: the sky is blue") == "the sky is blue"


def test_remove_bad_starts_strips_layered_prefixes():
    # "Sure thing" then "answer:" stacked — loop must remove both.
    assert remove_bad_starts("Sure thing\nAnswer: it works") == "it works"


def test_remove_bad_starts_leaves_clean_text_untouched():
    assert remove_bad_starts("The sky is blue.") == "The sky is blue."


# ---------------------------------------------------------------------------
# text.py — remove_trailing_junk
# ---------------------------------------------------------------------------

def test_remove_trailing_junk_strips_trailing_dashes_and_newlines():
    assert remove_trailing_junk("some text---\n\n") == "some text"


def test_remove_trailing_junk_strips_trailing_html_break():
    assert remove_trailing_junk("some text<br>") == "some text"


def test_remove_trailing_junk_preserves_valid_sentence_ending():
    assert remove_trailing_junk("This is a sentence.") == "This is a sentence."


def test_remove_trailing_junk_strips_dangling_punctuation():
    assert remove_trailing_junk("incomplete thought,,,") == "incomplete thought"


# ---------------------------------------------------------------------------
# text.py — remove_xml_tags
# ---------------------------------------------------------------------------

def test_remove_xml_tags_strips_tags_outside_code_blocks():
    assert remove_xml_tags("<think>reasoning</think>the answer") == "reasoningthe answer"


def test_remove_xml_tags_preserves_code_block_contents():
    text = "before ```<tag>kept literally</tag>``` <strip>me</strip>"
    result = remove_xml_tags(text, preserve_code_blocks=True)
    assert "<tag>kept literally</tag>" in result
    assert "<strip>" not in result


def test_remove_xml_tags_without_preservation_strips_everything():
    text = "```<tag>not kept</tag>```"
    result = remove_xml_tags(text, preserve_code_blocks=False)
    assert "<tag>" not in result


# ---------------------------------------------------------------------------
# text.py — clean_answer (composition of the above)
# ---------------------------------------------------------------------------

def test_clean_answer_full_pipeline():
    raw = "Sure thing\nAnswer: The result is 42.</s>trailing garbage"
    assert clean_answer(raw) == "The result is 42."


# ---------------------------------------------------------------------------
# text.py — strip_quotation_marks / normalize_whitespace / strip_non_numeric
# ---------------------------------------------------------------------------

def test_strip_quotation_marks_double_and_single():
    assert strip_quotation_marks('"quoted text"') == "quoted text"
    assert strip_quotation_marks("'quoted text'") == "quoted text"


def test_strip_quotation_marks_strips_any_quote_pair_even_mismatched_types():
    # The implementation only checks that each end is *a* quote character,
    # not that both ends match — "..." and '...' and "...' are all stripped.
    assert strip_quotation_marks('"mismatched\'') == "mismatched"


def test_normalize_whitespace_collapses_spaces_and_newlines():
    assert normalize_whitespace("a    b\n\n\n\nc") == "a b\n\nc"


def test_strip_non_numeric_keeps_digits_and_dots():
    assert strip_non_numeric("Score: 0.95 out of 1.0!") == "0.951.0"


# ---------------------------------------------------------------------------
# validation.py — is_complete_answer
# ---------------------------------------------------------------------------

def test_is_complete_answer_valid_endings():
    for text in ["Done.", "Really?", "Wow!", "```", "> quoted", "a list item-", "bold**"]:
        assert is_complete_answer(text), f"expected complete: {text!r}"


def test_is_complete_answer_word_char_ending_counts_as_complete():
    assert is_complete_answer("this trails off without punctuation")


def test_is_complete_answer_empty_string_is_incomplete():
    assert not is_complete_answer("")


# ---------------------------------------------------------------------------
# validation.py — starts_with_capital
# ---------------------------------------------------------------------------

def test_starts_with_capital_true_case():
    assert starts_with_capital("Hello") == (True, True)


def test_starts_with_capital_lowercase():
    assert starts_with_capital("hello") == (True, False)


def test_starts_with_capital_markdown_formatting_allowed():
    assert starts_with_capital("**bold start", allow_formatting=True) == (True, True)


def test_starts_with_capital_empty_string():
    assert starts_with_capital("") == (False, False)


# ---------------------------------------------------------------------------
# validation.py — contains_non_latin / contains_cyrillic
# ---------------------------------------------------------------------------

def test_contains_non_latin_pure_ascii():
    assert contains_non_latin("Hello, world!") == (False, 0)


def test_contains_non_latin_detects_and_counts():
    has_non_latin, count = contains_non_latin("héllo")
    # 'é' (U+00E9) is within the Latin-1 supplement range (<=0x024F) per the
    # implementation's own definition, so it's NOT flagged — only genuinely
    # non-Latin scripts (CJK, Cyrillic, etc.) should be.
    assert has_non_latin is False and count == 0


def test_contains_non_latin_detects_cjk():
    has_non_latin, count = contains_non_latin("hello 世界")
    assert has_non_latin is True and count == 2


def test_contains_cyrillic_detects_script():
    assert contains_cyrillic("Привет") is True
    assert contains_cyrillic("Hello") is False


# ---------------------------------------------------------------------------
# validation.py — has_empty_code_blocks / is_emoji / quality markers / bad patterns
# ---------------------------------------------------------------------------

def test_has_empty_code_blocks_detects_empty_fence():
    assert has_empty_code_blocks("```\n```") is True
    assert has_empty_code_blocks("```python\ncode here\n```") is False


def test_is_emoji_true_and_false():
    assert is_emoji("😀") is True
    assert is_emoji("a") is False


def test_has_quality_markers_counts_explanatory_language():
    assert has_quality_markers("this works because it handles edge cases") is True
    assert has_quality_markers("a flat statement with nothing extra") is False


def test_has_quality_markers_respects_required_count():
    text = "this works because of x, for example y"
    assert has_quality_markers(text, require_count=2) is True
    assert has_quality_markers(text, require_count=5) is False


def test_has_bad_patterns_detects_boilerplate():
    assert has_bad_patterns("Please click here to continue") is True
    assert has_bad_patterns("A genuinely useful answer.") is False


if __name__ == "__main__":
    import inspect
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL  {name}: {e}")
    print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
    sys.exit(1 if failures else 0)
