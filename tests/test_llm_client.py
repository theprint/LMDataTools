# tests/test_llm_client.py
"""
Tests for datacore/llm/client.py's non-network pieces: run_concurrent's
ordering/thread-safety contract, and call_structured's tolerant parsing
chain (JSON -> embedded-{...} extraction -> bare-value fallback).

The bare-value fallback tests lock in a real production regression: a
provider (OpenRouter's free router, observed in practice) that ignores
response_format and answers in free text like "0.96" or "**Rating: 0.8**"
instead of JSON — call_structured must still recover a usable value in
that case, not just when the provider cooperates.

Run directly:  python tests/test_llm_client.py
Or via pytest: pytest tests/test_llm_client.py
"""

import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.llm.client import run_concurrent, _extract_bare_value  # noqa: E402


# ---------------------------------------------------------------------------
# run_concurrent
# ---------------------------------------------------------------------------

def test_run_concurrent_preserves_input_order():
    items = list(range(20))
    results = run_concurrent(items, lambda x: x * 2, max_workers=5)
    assert results == [x * 2 for x in items]


def test_run_concurrent_on_result_runs_single_threaded():
    items = list(range(20))
    seen_threads = set()
    lock = threading.Lock()

    def on_result(i, item, result):
        with lock:
            seen_threads.add(threading.current_thread().ident)

    run_concurrent(items, lambda x: x, max_workers=5, on_result=on_result)
    assert len(seen_threads) == 1  # on_result never runs from a worker thread


def test_run_concurrent_sequential_path_matches_concurrent_path():
    items = list(range(10))
    seq = run_concurrent(items, lambda x: x * 3, max_workers=1)
    conc = run_concurrent(items, lambda x: x * 3, max_workers=4)
    assert seq == conc == [x * 3 for x in items]


def test_run_concurrent_empty_input():
    assert run_concurrent([], lambda x: x) == []


def test_run_concurrent_actually_overlaps_in_time():
    """Sanity check that max_workers>1 really runs concurrently, not just
    sequentially with extra bookkeeping — otherwise every test above would
    also pass for a broken, purely-sequential implementation."""
    def slow(x):
        time.sleep(0.05)
        return x

    start = time.monotonic()
    run_concurrent(list(range(8)), slow, max_workers=8)
    elapsed = time.monotonic() - start
    # 8 items * 0.05s would be 0.4s sequential; concurrent should be well under that.
    assert elapsed < 0.3, f"took {elapsed:.2f}s — doesn't look concurrent"


# ---------------------------------------------------------------------------
# call_structured's parsing chain (replicated here since the real chain is a
# closure inside the method — this exercises the exact extraction logic in
# the same order call_structured applies it: json.loads -> {...} regex ->
# _extract_bare_value)
# ---------------------------------------------------------------------------

_CONFIDENCE_SCHEMA = {
    "type": "object",
    "properties": {"confidence": {"type": "number"}},
    "required": ["confidence"],
    "additionalProperties": False,
}


def _extract(raw, schema):
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return _extract_bare_value(raw, schema)


def test_extract_well_formed_json():
    assert _extract('{"confidence": 0.42}', _CONFIDENCE_SCHEMA) == {"confidence": 0.42}


def test_extract_json_wrapped_in_markdown_fences():
    raw = '```json\n{"confidence": 0.77}\n```'
    assert _extract(raw, _CONFIDENCE_SCHEMA) == {"confidence": 0.77}


def test_extract_json_with_trailing_commentary():
    raw = '{"confidence": 0.9}\nHope that helps!'
    assert _extract(raw, _CONFIDENCE_SCHEMA) == {"confidence": 0.9}


def test_extract_bare_number_no_json_at_all():
    """The exact regression: a model that ignores response_format entirely
    and just answers with a bare number."""
    assert _extract("0.96", _CONFIDENCE_SCHEMA) == {"confidence": 0.96}


def test_extract_bare_number_embedded_in_prose():
    assert _extract("**Rating: 0.8**", _CONFIDENCE_SCHEMA) == {"confidence": 0.8}


def test_extract_long_prose_with_embedded_score():
    raw = ("# Quality Rating: 0.82\n\n## Strengths\n\nComprehensive coverage "
           "(0.9/1.0): the answer addresses nearly every consideration")
    result = _extract(raw, _CONFIDENCE_SCHEMA)
    assert result is not None
    assert result["confidence"] == 0.82  # first number in the text wins


def test_extract_bare_json_scalar_is_not_mistaken_for_object():
    """json.loads("0.95") succeeds and returns a bare float — that must NOT
    be returned as-is (callers expect a dict), it should fall through to the
    bare-value fallback and come back correctly wrapped."""
    assert _extract("0.95", _CONFIDENCE_SCHEMA) == {"confidence": 0.95}


def test_extract_no_signal_returns_none():
    assert _extract("User Safety: safe", _CONFIDENCE_SCHEMA) is None
    assert _extract("", _CONFIDENCE_SCHEMA) is None


def test_extract_bare_value_boolean_schema():
    schema = {"type": "object", "properties": {"flag": {"type": "boolean"}}, "required": ["flag"]}
    assert _extract_bare_value("The answer is true.", schema) == {"flag": True}
    assert _extract_bare_value("false, definitely not", schema) == {"flag": False}


def test_extract_bare_value_refuses_multi_field_schema():
    """No reliable way to map a bare value to one of several fields — must
    return None rather than guessing."""
    schema = {
        "type": "object",
        "properties": {"score": {"type": "number"}, "reason": {"type": "string"}},
        "required": ["score", "reason"],
    }
    assert _extract_bare_value("0.9", schema) is None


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
