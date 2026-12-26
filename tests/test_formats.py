# tests/test_formats.py
"""
Round-trip / correctness tests for datacore/io/formats.py.

This is the code most likely to silently corrupt a dataset — it converts
between Alpaca, ShareGPT, ChatML, and Q&A on every tool's final save, so a
regression here doesn't crash anything, it just quietly produces a wrong
file. Covers each converter directly, the _conversations fast-path used by
tool-calling-trace-bearing entries, provenance passthrough, and detect_format
precedence.

Run directly:  python tests/test_formats.py
Or via pytest: pytest tests/test_formats.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.io.formats import (  # noqa: E402
    to_alpaca,
    to_sharegpt,
    from_alpaca,
    to_chatml,
    apply_output_format,
    extract_first_turn,
    detect_format,
    is_tool_bearing,
    has_tool_calls,
)


# ---------------------------------------------------------------------------
# to_alpaca
# ---------------------------------------------------------------------------

def test_to_alpaca_basic():
    data = [{"question": "Q1", "answer": "A1"}]
    result = to_alpaca(data)
    assert result == [{"instruction": "Q1", "input": "", "output": "A1"}]


def test_to_alpaca_with_input_key():
    data = [{"question": "Q1", "answer": "A1", "context": "C1"}]
    result = to_alpaca(data, input_key="context")
    assert result[0]["input"] == "C1"


def test_to_alpaca_preserves_provenance():
    data = [{"question": "Q1", "answer": "A1", "_tool": "databird", "_version": "2.0"}]
    result = to_alpaca(data)
    assert result[0]["_tool"] == "databird"
    assert result[0]["_version"] == "2.0"


# ---------------------------------------------------------------------------
# to_sharegpt
# ---------------------------------------------------------------------------

def test_to_sharegpt_basic():
    data = [{"question": "Q1", "answer": "A1"}]
    result = to_sharegpt(data)
    assert result == [{"conversations": [
        {"from": "human", "value": "Q1"},
        {"from": "gpt", "value": "A1"},
    ]}]


def test_to_sharegpt_with_system_prompt():
    data = [{"question": "Q1", "answer": "A1"}]
    result = to_sharegpt(data, system_prompt="Be helpful.")
    convs = result[0]["conversations"]
    assert convs[0] == {"from": "system", "value": "Be helpful."}
    assert convs[1]["from"] == "human"


def test_to_sharegpt_input_key_merged_into_question():
    data = [{"question": "Q1", "answer": "A1", "input": "extra context"}]
    result = to_sharegpt(data, input_key="input")
    human_value = result[0]["conversations"][0]["value"]
    assert "Q1" in human_value and "extra context" in human_value


def test_to_sharegpt_conversations_fast_path_preserves_full_trace():
    """A pre-built multi-turn (or tool-calling) trace passes through untouched
    rather than being flattened to a single Q/A pair."""
    full_trace = [
        {"from": "system", "value": "sys"},
        {"from": "human", "value": "h1"},
        {"from": "gpt", "value": "g1"},
        {"from": "human", "value": "h2"},
        {"from": "gpt", "value": "g2"},
    ]
    data = [{"_conversations": full_trace, "_tool": "dataconvo", "_version": "2.0"}]
    result = to_sharegpt(data)
    assert result[0]["conversations"] == full_trace
    assert result[0]["_tool"] == "dataconvo"
    assert "_conversations" not in result[0]  # internal marker isn't leaked into output


# ---------------------------------------------------------------------------
# from_alpaca
# ---------------------------------------------------------------------------

def test_from_alpaca_basic():
    data = [{"instruction": "Q1", "input": "", "output": "A1"}]
    result = from_alpaca(data)
    assert result == [{"question": "Q1", "answer": "A1"}]


def test_from_alpaca_keeps_nonempty_input():
    data = [{"instruction": "Q1", "input": "ctx", "output": "A1"}]
    result = from_alpaca(data)
    assert result[0]["input"] == "ctx"


# ---------------------------------------------------------------------------
# to_chatml
# ---------------------------------------------------------------------------

def test_to_chatml_basic():
    data = [{"question": "Q1", "answer": "A1"}]
    result = to_chatml(data)
    assert result == [{"messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
    ]}]


def test_to_chatml_with_system_prompt():
    data = [{"question": "Q1", "answer": "A1"}]
    result = to_chatml(data, system_prompt="Be helpful.")
    assert result[0]["messages"][0] == {"role": "system", "content": "Be helpful."}


def test_to_chatml_conversations_fast_path_maps_roles():
    data = [{"_conversations": [
        {"from": "system", "value": "sys"},
        {"from": "human", "value": "h1"},
        {"from": "gpt", "value": "g1"},
    ]}]
    result = to_chatml(data)
    roles = [m["role"] for m in result[0]["messages"]]
    assert roles == ["system", "user", "assistant"]


# ---------------------------------------------------------------------------
# apply_output_format
# ---------------------------------------------------------------------------

def test_apply_output_format_routes_each_format():
    data = [{"instruction": "Q1", "output": "A1"}]
    for fmt, suffix in [("sharegpt", "sharegpt"), ("chatml", "chatml"), ("qa", "qa"), ("alpaca", "alpaca")]:
        converted, returned_suffix = apply_output_format(data, fmt)
        assert returned_suffix == suffix
        assert isinstance(converted, list) and len(converted) == 1


def test_apply_output_format_unknown_falls_back_to_alpaca():
    data = [{"instruction": "Q1", "output": "A1"}]
    converted, suffix = apply_output_format(data, "not-a-real-format")
    assert suffix == "alpaca"
    assert converted[0]["instruction"] == "Q1"


def test_apply_output_format_qa_passthrough_when_already_qa():
    data = [{"question": "Q1", "answer": "A1"}]
    converted, suffix = apply_output_format(data, "qa", instruction_key="instruction", output_key="output")
    assert suffix == "qa"
    assert converted[0] == {"question": "Q1", "answer": "A1"}


# ---------------------------------------------------------------------------
# extract_first_turn
# ---------------------------------------------------------------------------

def test_extract_first_turn_sharegpt():
    entry = {"conversations": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]}
    assert extract_first_turn(entry) == ("Q", "A")


def test_extract_first_turn_chatml():
    entry = {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}
    assert extract_first_turn(entry) == ("Q", "A")


def test_extract_first_turn_alpaca():
    entry = {"instruction": "Q", "output": "A"}
    assert extract_first_turn(entry) == ("Q", "A")


def test_extract_first_turn_qa():
    entry = {"question": "Q", "answer": "A"}
    assert extract_first_turn(entry) == ("Q", "A")


def test_extract_first_turn_missing_pair_returns_none():
    entry = {"conversations": [{"from": "human", "value": "Q"}]}  # no gpt turn
    user, assistant = extract_first_turn(entry)
    assert user == "Q" and assistant is None


def test_extract_first_turn_multiturn_sharegpt_stops_at_second_human():
    entry = {
        "conversations": [
            {"from": "human", "value": "Q1"},
            {"from": "gpt", "value": "A1"},
            {"from": "human", "value": "Q2"},
            {"from": "gpt", "value": "A2"},
            {"from": "human", "value": "Q3"},
            {"from": "gpt", "value": "A3"},
        ]
    }
    assert extract_first_turn(entry) == ("Q1", "A1")

    tool_entry = {
        "conversations": [
            {"from": "human", "value": "Q1"},
            {"from": "gpt", "value": "Let me look that up."},
            {"from": "function_call", "value": '{"name": "kb_search", "arguments": {"query": "x"}}'},
            {"from": "observation", "value": "hit"},
            {"from": "gpt", "value": "A1"},
            {"from": "human", "value": "Q2"},
            {"from": "gpt", "value": "A2"},
        ]
    }
    assert extract_first_turn(tool_entry) == ("Q1", "A1")


def test_extract_first_turn_multiturn_chatml_stops_at_second_user():
    entry = {
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
    }
    assert extract_first_turn(entry) == ("Q1", "A1")

    tool_entry = {
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "Thinking...", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "hit"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
    }
    assert extract_first_turn(tool_entry) == ("Q1", "A1")


# ---------------------------------------------------------------------------
# detect_format
# ---------------------------------------------------------------------------

def test_detect_format_alpaca():
    assert detect_format([{"instruction": "Q", "input": "", "output": "A"}]) == "alpaca"


def test_detect_format_sharegpt():
    assert detect_format([{"conversations": [{"from": "human", "value": "Q"}]}]) == "sharegpt"


def test_detect_format_chatml():
    assert detect_format([{"messages": [{"role": "user", "content": "Q"}]}]) == "chatml"


def test_detect_format_qa():
    assert detect_format([{"question": "Q", "answer": "A"}]) == "qa"


def test_detect_format_unknown():
    assert detect_format([{"foo": "bar"}]) == "unknown"


def test_detect_format_empty_data():
    assert detect_format([]) == "unknown"


# ---------------------------------------------------------------------------
# Tool-calling trace support
# ---------------------------------------------------------------------------

def _make_sample_trace():
    from datacore.tools import Trace, get_tool
    tools = [get_tool("web_search")]
    messages = [
        {"role": "user", "content": "What is new in Python?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "name": "web_search", "arguments": {"query": "Python release notes"}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "Python 3.13 released."},
        {"role": "assistant", "content": "Python 3.13 was released."},
    ]
    return Trace(messages=messages, tools=tools, metadata={"_tool": "datacall", "_version": "2.0"})


def test_is_tool_bearing_and_has_tool_calls():
    trace = _make_sample_trace()
    assert is_tool_bearing({"_trace": trace}) is True
    assert is_tool_bearing({"question": "Q", "answer": "A"}) is False
    chatml_entry = {"messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
    ]}
    assert is_tool_bearing(chatml_entry) is True
    sg_entry = {"conversations": [
        {"from": "human", "value": "Hi"},
        {"from": "function_call", "value": "{}"},
    ]}
    assert is_tool_bearing(sg_entry) is True
    assert has_tool_calls([{"question": "Q", "answer": "A"}, chatml_entry]) is True
    assert has_tool_calls([{"question": "Q", "answer": "A"}]) is False


def test_apply_output_format_refuses_tool_traces_for_alpaca_and_qa():
    trace = _make_sample_trace()
    for bad_fmt in ("alpaca", "qa"):
        try:
            apply_output_format([{"_trace": trace}], bad_fmt)
            raise AssertionError(f"Expected ValueError for format '{bad_fmt}'")
        except ValueError:
            pass

    chatml_out, suffix = apply_output_format([{"_trace": trace, "_extra": 1}], "chatml")
    assert suffix == "chatml"
    assert "messages" in chatml_out[0] and "tools" in chatml_out[0]
    assert chatml_out[0]["_extra"] == 1
    assert "_trace" not in chatml_out[0]

    sg_out, suffix = apply_output_format([{"_trace": trace}], "sharegpt")
    assert suffix == "sharegpt"
    assert "conversations" in sg_out[0] and "tools" in sg_out[0]
    assert any(t["from"] == "function_call" for t in sg_out[0]["conversations"])


def test_tool_bearing_passthrough_and_extract_first_turn():
    trace = _make_sample_trace()
    chatml_out, _ = apply_output_format([{"_trace": trace}], "chatml")
    assert detect_format(chatml_out) == "chatml"
    # Passing already-serialized tool-bearing chatml back through preserves tools & messages
    chatml_again = to_chatml(chatml_out)
    assert chatml_again[0]["tools"] == chatml_out[0]["tools"]
    assert len(chatml_again[0]["messages"]) == 4

    q, a = extract_first_turn(chatml_out[0])
    assert q == "What is new in Python?"
    assert a == "Python 3.13 was released."

    # ShareGPT with function_call / observation turns
    sg_out, _ = apply_output_format([{"_trace": trace}], "sharegpt")
    sg_q, sg_a = extract_first_turn(sg_out[0])
    assert sg_q == "What is new in Python?"
    assert sg_a == "Python 3.13 was released."

    # ChatML whose first message lacks 'content' (tool_calls only) still detects as chatml
    assert detect_format([{"messages": [{"role": "assistant", "tool_calls": []}]}]) == "chatml"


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
