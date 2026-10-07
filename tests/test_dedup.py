# tests/test_dedup.py
"""
Tests for datacore/cleaning/dedup.py — dataset-level exact and near-duplicate
removal, run once over the full accumulated output right before the eval
split (see docs discussion in datacore/io/split.py).

Run directly:  python tests/test_dedup.py
Or via pytest: pytest tests/test_dedup.py
"""

import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.cleaning.dedup import exact_dedup, near_dedup, MAX_NEAR_DEDUP_ITEMS  # noqa: E402


# ---------------------------------------------------------------------------
# exact_dedup
# ---------------------------------------------------------------------------

def test_exact_dedup_removes_case_insensitive_duplicate():
    data = [
        {"question": "What is X?", "answer": "It is Y."},
        {"question": "what is x?", "answer": "it is y."},
        {"question": "What is Z?", "answer": "It is W."},
    ]
    result = exact_dedup(data, key_fn=lambda e: (e["question"].strip().lower(), e["answer"].strip().lower()))
    assert len(result) == 2


def test_exact_dedup_keeps_first_occurrence():
    data = [
        {"question": "Q", "answer": "first"},
        {"question": "Q", "answer": "first"},
    ]
    result = exact_dedup(data, key_fn=lambda e: e["question"])
    assert result == [{"question": "Q", "answer": "first"}]


def test_exact_dedup_no_duplicates_returns_all():
    data = [{"question": f"Q{i}", "answer": "A"} for i in range(5)]
    result = exact_dedup(data, key_fn=lambda e: e["question"])
    assert len(result) == 5


def test_exact_dedup_empty_input():
    assert exact_dedup([], key_fn=lambda e: e) == []


# ---------------------------------------------------------------------------
# near_dedup
# ---------------------------------------------------------------------------

def test_near_dedup_collapses_similar_texts():
    data = [
        {"question": "How do I bake sourdough bread at home?"},
        {"question": "How can I bake sourdough bread at home?"},  # near-duplicate
        {"question": "What is the capital of France?"},
    ]
    result = near_dedup(data, text_fn=lambda e: e["question"], threshold=0.7)
    assert len(result) == 2


def test_near_dedup_below_threshold_keeps_all():
    data = [
        {"question": "How do I bake sourdough bread at home?"},
        {"question": "What is the capital of France?"},
    ]
    result = near_dedup(data, text_fn=lambda e: e["question"], threshold=0.99)
    assert len(result) == 2


def test_near_dedup_single_or_empty_input_short_circuits():
    assert near_dedup([], text_fn=lambda e: "") == []
    one = [{"question": "solo"}]
    assert near_dedup(one, text_fn=lambda e: e["question"]) == one


def test_near_dedup_skips_when_over_safety_cap():
    # Above max_items, near_dedup should bail out and return the data
    # unmodified rather than attempting an O(n^2) similarity matrix.
    data = [{"question": f"unique question number {i}"} for i in range(5)]
    result = near_dedup(data, text_fn=lambda e: e["question"], max_items=3)
    assert result == data


def test_near_dedup_handles_all_empty_texts_gracefully():
    # TfidfVectorizer raises ValueError on an empty vocabulary — near_dedup
    # must catch that and return the data unchanged rather than crashing.
    data = [{"question": ""}, {"question": ""}]
    result = near_dedup(data, text_fn=lambda e: e["question"])
    assert result == data


# ---------------------------------------------------------------------------
# exact_dedup — blank-response removal (required_fn)
# ---------------------------------------------------------------------------

def _qa_key(e):
    return (e["question"].strip().lower(), e["answer"].strip().lower())


def test_exact_dedup_required_fn_drops_blank_responses():
    data = [
        {"question": "Q1", "answer": "Real answer."},
        {"question": "Q2", "answer": ""},
        {"question": "Q3", "answer": "   \n"},
        {"question": "Q4", "answer": None},
        {"question": "Q5", "answer": "<think>no answer given</think>"},
    ]
    result = exact_dedup(data, key_fn=lambda e: e["question"], required_fn=lambda e: [e["answer"]])
    assert result == [{"question": "Q1", "answer": "Real answer."}]


def test_exact_dedup_required_fn_removes_blanks_and_duplicates_in_one_pass():
    data = [
        {"question": "Q", "answer": "A"},
        {"question": "q", "answer": "a"},   # duplicate of the first
        {"question": "Q2", "answer": ""},   # blank
        {"question": "Q3", "answer": "B"},
    ]
    result = exact_dedup(data, key_fn=_qa_key, required_fn=lambda e: [e["answer"]])
    assert [e["question"] for e in result] == ["Q", "Q3"]


def test_exact_dedup_required_fn_checks_every_value():
    # e.g. a multi-turn conversation: any blank turn drops the whole entry.
    good = {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello!"}]}
    bad = {"conversations": [{"from": "human", "value": "Hi again"}, {"from": "gpt", "value": " "}]}
    result = exact_dedup(
        [good, bad],
        key_fn=lambda e: tuple((t["from"], t["value"].strip().lower()) for t in e["conversations"]),
        required_fn=lambda e: [t["value"] for t in e["conversations"]],
    )
    assert result == [good]


def test_exact_dedup_required_fn_runs_before_key_fn():
    # A None answer would crash a key_fn that calls .strip(); it must never get there.
    data = [{"question": "Q", "answer": None}, {"question": "Q2", "answer": "A"}]
    result = exact_dedup(data, key_fn=_qa_key, required_fn=lambda e: [e["answer"]])
    assert result == [{"question": "Q2", "answer": "A"}]


def test_exact_dedup_without_required_fn_keeps_blanks():
    # Opt-in: the default behaviour is unchanged for existing callers.
    data = [{"question": "Q", "answer": ""}]
    assert exact_dedup(data, key_fn=lambda e: e["question"]) == data


def test_exact_dedup_required_fn_reports_blank_and_duplicate_counts():
    data = [
        {"question": "Q", "answer": "A"},
        {"question": "Q", "answer": "A"},
        {"question": "Q2", "answer": ""},
    ]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exact_dedup(data, key_fn=_qa_key, required_fn=lambda e: [e["answer"]])
    out = buf.getvalue()
    assert "Removed 1 entry with a blank response" in out
    assert "Removed 1 exact duplicate" in out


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
