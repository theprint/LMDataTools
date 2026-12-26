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
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.llm.client import (  # noqa: E402
    LLMAPIError,
    LLMClient,
    NO_THINK_EXTRA_BODY,
    _TRANSPORT_RETRYABLE_ERRORS,
    _build_timeout,
    _extract_bare_value,
    _extract_structured,
    _is_retryable,
    run_concurrent,
)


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
# call_structured's parsing chain (_extract_structured)
# ---------------------------------------------------------------------------

_CONFIDENCE_SCHEMA = {
    "type": "object",
    "properties": {"confidence": {"type": "number"}},
    "required": ["confidence"],
    "additionalProperties": False,
}


_extract = _extract_structured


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


# ---------------------------------------------------------------------------
# Reasoning-model quirks & DataQA calculate_confidence
# ---------------------------------------------------------------------------

def test_extract_strips_completed_think_block_before_json():
    raw = '<think>Scale is 0.0 to 1.0. Very clear answer.</think>\n{"confidence": 0.87}'
    assert _extract_structured(raw, _CONFIDENCE_SCHEMA) == {"confidence": 0.87}


def test_extract_strips_think_block_with_braces_before_json():
    raw = '<think>Checking schema {"foo": 1} and code {x: 0.0}</think>\n{"confidence": 0.91}'
    assert _extract_structured(raw, _CONFIDENCE_SCHEMA) == {"confidence": 0.91}


def test_extract_strips_think_block_before_bare_number():
    raw = "<think>Scale is 0.0 to 1.0, looks solid.</think>\n0.84"
    assert _extract_structured(raw, _CONFIDENCE_SCHEMA) == {"confidence": 0.84}


def test_extract_discards_unclosed_think_block():
    raw = "<think>Rate on a scale of 0.0 to 1.0. Considering accuracy..."
    assert _extract_structured(raw, _CONFIDENCE_SCHEMA) is None


def test_extract_handles_multiple_brace_snippets():
    raw = 'For context {"note": "ok"} -> final {"confidence": 0.79}'
    assert _extract_structured(raw, _CONFIDENCE_SCHEMA) == {"confidence": 0.79}


def test_call_structured_does_not_leak_reasoning_content():
    client = LLMClient(api_key="test", max_retries=0)

    def fake_create(**kwargs):
        msg = SimpleNamespace(content="", reasoning_content="Scale 0.0 to 1.0, thinking...")
        choice = SimpleNamespace(message=msg)
        return SimpleNamespace(choices=[choice], model="mock-reasoner", usage=None)

    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    try:
        client.call_structured("Rate this", _CONFIDENCE_SCHEMA, max_tokens=4096)
        raise AssertionError("Expected LLMAPIError when content is empty and only reasoning_content exists")
    except LLMAPIError:
        pass


def test_call_structured_retries_without_extra_body_on_rejection():
    client = LLMClient(api_key="test", max_retries=0)
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if kwargs.get("extra_body") is not None:
            raise ValueError("400 Bad Request: unknown field chat_template_kwargs")
        msg = SimpleNamespace(content='{"confidence": 0.88}', reasoning_content=None)
        choice = SimpleNamespace(message=msg)
        return SimpleNamespace(choices=[choice], model="mock-strict", usage=None)

    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    result = client.call_structured(
        "Rate this",
        _CONFIDENCE_SCHEMA,
        max_tokens=4096,
        extra_body=NO_THINK_EXTRA_BODY,
    )
    assert result == {"confidence": 0.88}
    assert len(calls) == 3
    assert calls[2].get("extra_body") is None
    assert "response_format" not in calls[2]


def test_dataqa_calculate_confidence_retries_clamps_and_flags_failure():
    import dataqa

    seen_kwargs = []

    class StubClient:
        def __init__(self, outcomes):
            self._outcomes = list(outcomes)

        def call_structured(self, **kwargs):
            seen_kwargs.append(kwargs)
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    # Retries once, passes NO_THINK_EXTRA_BODY and generous max_tokens, clamps >1.0
    stub = StubClient([LLMAPIError("empty"), {"confidence": 1.4}])
    score = dataqa.calculate_confidence(stub, "Q?", "A.")
    assert score == 1.0
    assert len(seen_kwargs) == 2
    assert seen_kwargs[0]["extra_body"] == NO_THINK_EXTRA_BODY
    assert seen_kwargs[0]["max_tokens"] >= 2048

    # Returns -1.0 after 3 consecutive failures
    failing = StubClient([LLMAPIError("1"), LLMAPIError("2"), LLMAPIError("3")])
    assert dataqa.calculate_confidence(failing, "Q?", "A.") == -1.0

    # Non-finite score fails and retries
    non_finite = StubClient([{"confidence": float("nan")}, {"confidence": 0.72}])
    assert dataqa.calculate_confidence(non_finite, "Q?", "A.") == 0.72


# ---------------------------------------------------------------------------
# Timeout construction & retryable transport errors (httpx / httpx2)
# ---------------------------------------------------------------------------

def test_build_timeout_accepted_by_llm_client():
    timeout = _build_timeout(60.0, connect=5.0)
    assert timeout is not None
    client = LLMClient(api_key="test", timeout=60.0)
    assert client.client.timeout is not None


def test_is_retryable_handles_transport_errors_and_messages():
    assert len(_TRANSPORT_RETRYABLE_ERRORS) > 0
    for exc_cls in _TRANSPORT_RETRYABLE_ERRORS:
        exc = exc_cls("boom")
        assert _is_retryable(exc) is True, f"Expected {exc_cls} to be retryable"

    assert _is_retryable(RuntimeError("Request timed out waiting for server")) is True
    assert _is_retryable(RuntimeError("connection reset by peer")) is True
    assert _is_retryable(ValueError("bad input")) is False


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
