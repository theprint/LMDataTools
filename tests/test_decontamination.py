# tests/test_decontamination.py
"""
Tests for datacore/cleaning/decontamination.py's shingling and overlap
logic. load_benchmark_shingles() itself (which downloads real benchmark
datasets) is intentionally NOT exercised here — these tests build a
synthetic benchmark shingle set instead, so the suite stays fast and
network-free while still covering the actual contamination-detection logic.

Run directly:  python tests/test_decontamination.py
Or via pytest: pytest tests/test_decontamination.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.cleaning.decontamination import (  # noqa: E402
    _shingles,
    check_contamination,
    maybe_decontaminate,
    NGRAM_SIZE,
)


# ---------------------------------------------------------------------------
# _shingles
# ---------------------------------------------------------------------------

def test_shingles_short_text_returns_whole_text_as_one_shingle():
    result = _shingles("short text here")
    assert result == {"short text here"}


def test_shingles_empty_text_returns_empty_set():
    assert _shingles("") == set()


def test_shingles_long_text_produces_multiple_ngrams():
    words = [f"word{i}" for i in range(20)]
    text = " ".join(words)
    result = _shingles(text, n=13)
    assert len(result) == 20 - 13 + 1


def test_shingles_case_insensitive():
    a = _shingles("Hello World " * 3)
    b = _shingles("hello world " * 3)
    assert a == b


# ---------------------------------------------------------------------------
# check_contamination
# ---------------------------------------------------------------------------

_BENCHMARK_QUESTION = (
    "What is the primary function of mitochondria in a eukaryotic cell "
    "and how does it relate to cellular respiration"
)


def test_check_contamination_removes_verbatim_overlap():
    benchmark_shingles = _shingles(_BENCHMARK_QUESTION, n=NGRAM_SIZE)
    data = [
        {"text": _BENCHMARK_QUESTION},  # exact match with the benchmark
        {"text": "How do I bake sourdough bread at home from scratch"},
    ]
    clean, removed = check_contamination(data, text_fn=lambda e: e["text"], benchmark_shingles=benchmark_shingles)
    assert removed == 1
    assert len(clean) == 1
    assert clean[0]["text"] == "How do I bake sourdough bread at home from scratch"


def test_check_contamination_no_overlap_keeps_everything():
    benchmark_shingles = _shingles(_BENCHMARK_QUESTION, n=NGRAM_SIZE)
    data = [{"text": "A completely unrelated sentence about JavaScript closures and scope"}]
    clean, removed = check_contamination(data, text_fn=lambda e: e["text"], benchmark_shingles=benchmark_shingles)
    assert removed == 0
    assert clean == data


def test_check_contamination_empty_benchmark_shingles_is_noop():
    data = [{"text": "anything at all"}]
    clean, removed = check_contamination(data, text_fn=lambda e: e["text"], benchmark_shingles=set())
    assert removed == 0
    assert clean == data


def test_check_contamination_empty_data_is_noop():
    benchmark_shingles = _shingles(_BENCHMARK_QUESTION, n=NGRAM_SIZE)
    clean, removed = check_contamination([], text_fn=lambda e: e, benchmark_shingles=benchmark_shingles)
    assert clean == [] and removed == 0


def test_check_contamination_respects_overlap_threshold():
    benchmark_shingles = _shingles(_BENCHMARK_QUESTION, n=NGRAM_SIZE)
    # Shares exactly one 13-gram with the benchmark, embedded in otherwise novel text.
    data = [{"text": _BENCHMARK_QUESTION + " and this sentence continues on with new content"}]
    _, removed_low_threshold = check_contamination(
        data, text_fn=lambda e: e["text"], benchmark_shingles=benchmark_shingles, overlap_threshold=1
    )
    _, removed_high_threshold = check_contamination(
        data, text_fn=lambda e: e["text"], benchmark_shingles=benchmark_shingles, overlap_threshold=1000
    )
    assert removed_low_threshold == 1
    assert removed_high_threshold == 0


# ---------------------------------------------------------------------------
# maybe_decontaminate — the tool-facing entry point
# ---------------------------------------------------------------------------

def test_maybe_decontaminate_disabled_is_true_noop_no_network_call():
    """When disabled, this must not even attempt to load the benchmark corpus
    (which would require network access) — verified by monkeypatching the
    loader to raise if called."""
    import datacore.cleaning.decontamination as decon_module

    original_loader = decon_module.load_benchmark_shingles
    original_cache = decon_module._shingle_cache
    decon_module._shingle_cache = None

    def _boom(*a, **k):
        raise AssertionError("load_benchmark_shingles should not be called when disabled")

    decon_module.load_benchmark_shingles = _boom
    try:
        data = [{"text": "anything"}]
        result = maybe_decontaminate(data, text_fn=lambda e: e["text"], enabled=False)
        assert result == data
    finally:
        decon_module.load_benchmark_shingles = original_loader
        decon_module._shingle_cache = original_cache


def test_maybe_decontaminate_empty_data_short_circuits():
    result = maybe_decontaminate([], text_fn=lambda e: e, enabled=True)
    assert result == []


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
