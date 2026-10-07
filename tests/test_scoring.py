# tests/test_scoring.py
"""
Tests for the pure (non-LLM) scoring heuristics in datacore/scoring.py,
plus the weighted-aggregation logic in calculate_overall_score exercised
against a stub LLM client (no network required).

llm_scoring itself isn't tested here since it's a thin LLM-call wrapper —
its parsing robustness now lives in LLMClient.call_structured, already
covered by the client-level fallback tests introduced during the
concurrency work.

Run directly:  python tests/test_scoring.py
Or via pytest: pytest tests/test_scoring.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.scoring import (  # noqa: E402
    calculate_cosine_similarity,
    calculate_length_difference_score,
    calculate_repetition_score,
    calculate_persona_score,
    check_for_non_latin,
    calc_bad_words_score,
    calculate_number_consistency_score,
    flag_for_human_review,
    calculate_overall_score,
)


# ---------------------------------------------------------------------------
# calculate_cosine_similarity
# ---------------------------------------------------------------------------

def test_cosine_similarity_empty_inputs_score_zero():
    assert calculate_cosine_similarity("", "something") == 0.0
    assert calculate_cosine_similarity("something", "") == 0.0
    assert calculate_cosine_similarity("", "") == 0.0


def test_cosine_similarity_outside_target_band_is_zero():
    # Wildly different texts fall well outside the 0.75-0.95 "good rewrite" band.
    assert calculate_cosine_similarity("apples and oranges", "quantum physics lecture notes") == 0.0


# ---------------------------------------------------------------------------
# calculate_length_difference_score
# ---------------------------------------------------------------------------

def test_length_difference_zero_original_is_zero():
    assert calculate_length_difference_score(0, 10) == 0.0


def test_length_difference_similar_lengths_scores_highest():
    assert calculate_length_difference_score(100, 100) == 1.5
    assert calculate_length_difference_score(100, 110) == 1.5  # within 0.85-1.15 band


def test_length_difference_far_outside_band_is_zero():
    assert calculate_length_difference_score(100, 300) == 0.0


# ---------------------------------------------------------------------------
# calculate_repetition_score
# ---------------------------------------------------------------------------

def test_repetition_score_no_repeats_is_perfect():
    assert calculate_repetition_score("the quick brown fox jumps over the lazy dog") <= 1.0
    assert calculate_repetition_score("a b c d e f g h") == 1.0


def test_repetition_score_penalizes_repeated_phrases():
    repetitive = "this is great this is great this is great"
    assert calculate_repetition_score(repetitive) < 1.0


def test_repetition_score_short_text_is_perfect():
    assert calculate_repetition_score("hi") == 1.0


# ---------------------------------------------------------------------------
# calculate_persona_score
# ---------------------------------------------------------------------------

def test_persona_score_penalizes_lazy_openers():
    lazy = calculate_persona_score("Sure thing, here's the answer.", "The original answer.")
    direct = calculate_persona_score("The answer is direct.", "The original answer.")
    assert lazy < direct


def test_persona_score_no_extra_penalty_when_original_also_lazy():
    # If the original text itself started with a lazy opener, the rewrite
    # doing the same isn't an additional (new) failure.
    score = calculate_persona_score("Sure thing, here's the answer.", "Sure thing, that's correct.")
    assert score == -0.125  # base lazy penalty only, no "introduced by rewrite" penalty


# ---------------------------------------------------------------------------
# check_for_non_latin
# ---------------------------------------------------------------------------

def test_non_latin_pure_ascii_is_perfect():
    assert check_for_non_latin("Hello, world! 123") == 1.0


def test_non_latin_penalizes_foreign_characters():
    score = check_for_non_latin("こんにちは")
    assert score < 0


def test_non_latin_score_floor_is_negative_two():
    score = check_for_non_latin("こんにちは" * 10)
    assert score == -2.0


# ---------------------------------------------------------------------------
# calc_bad_words_score
# ---------------------------------------------------------------------------

def test_bad_words_default_list_matches_case_insensitively():
    score = calc_bad_words_score("Check out this NFT collection", ai_role=None)
    assert score == -0.25


def test_bad_words_no_matches_is_zero():
    score = calc_bad_words_score("A perfectly normal sentence.", ai_role=None)
    assert score == 0.0


def test_bad_words_custom_persona_list():
    ai_role = {"bad_words": ["banana"]}
    assert calc_bad_words_score("I like banana bread", ai_role) == -0.25
    assert calc_bad_words_score("NFT and blockchain are fine here", ai_role) == 0.0  # not in custom list


# ---------------------------------------------------------------------------
# calculate_number_consistency_score
# ---------------------------------------------------------------------------

def test_number_consistency_matching_numbers_is_perfect():
    score = calculate_number_consistency_score("There are 5 apples and 3 oranges.",
                                                 "There are 5 apples and 3 oranges.")
    assert score == 1.0


def test_number_consistency_no_numbers_in_either_is_neutral():
    assert calculate_number_consistency_score("no numbers here", "still none here") == 0.0


def test_number_consistency_mismatched_count_penalized():
    score = calculate_number_consistency_score("5 apples", "5 apples and 3 oranges")
    assert score < 1.0


def test_number_consistency_changed_value_penalized():
    score = calculate_number_consistency_score("5 apples", "7 apples")
    assert score < 1.0


# ---------------------------------------------------------------------------
# flag_for_human_review
# ---------------------------------------------------------------------------

def test_flag_review_out_of_range_scores():
    assert flag_for_human_review(1.5, 0.5) is True
    assert flag_for_human_review(0.5, -0.5) is True


def test_flag_review_near_identical_scores():
    assert flag_for_human_review(0.700, 0.7005) is True


def test_flag_review_normal_distinct_scores_not_flagged():
    assert flag_for_human_review(0.8, 0.3) is False


# ---------------------------------------------------------------------------
# calculate_overall_score — weighted aggregation, via a stub LLM client
# ---------------------------------------------------------------------------

class _StubClient:
    """Returns a fixed LLM-judge score, no network involved."""
    def __init__(self, score="0.9000"):
        self.score = score

    def call(self, prompt, **kwargs):
        return self.score


def test_calculate_overall_score_is_deterministic_given_fixed_llm_score():
    client = _StubClient("1.0000")
    text = "The quick brown fox jumps over the lazy dog in the morning sun today"
    score_a = calculate_overall_score(client, text, text, ai_role={})
    score_b = calculate_overall_score(client, text, text, ai_role={})
    assert score_a == score_b


def test_calculate_overall_score_penalizes_bad_words_via_persona():
    client = _StubClient("1.0000")
    ai_role = {"bad_words": ["forbidden"]}
    clean = calculate_overall_score(client, "a normal answer here", "a normal answer here", ai_role)
    with_bad_word = calculate_overall_score(client, "a normal answer here", "a forbidden answer here", ai_role)
    assert with_bad_word < clean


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
