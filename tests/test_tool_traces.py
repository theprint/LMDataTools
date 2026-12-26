# tests/test_tool_traces.py
"""
Vertical-slice test for the tool-calling trace engine (datacore/tools).

Exercises the full Phase-1 contract end to end:
  * registry load from tools.json
  * a PARALLEL trace (3 tool calls in one assistant turn)
  * a MULTI-HOP trace (web_search -> fetch_url -> answer)
  * structural validation (positive + negative cases)
  * serialization to ChatML and ShareGPT

Run directly:  python tests/test_tool_traces.py
Or via pytest: pytest tests/test_tool_traces.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.tools import (  # noqa: E402
    Trace,
    get_tool,
    list_tools,
    validate_trace,
    to_chatml_entry,
    to_sharegpt_entry,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _parallel_trace() -> Trace:
    """Three tools fired in one assistant turn, then a synthesizing answer."""
    tools = [get_tool("web_search"), get_tool("kb_search"), get_tool("search_files")]
    messages = [
        {"role": "user", "content": "How does our retry logic compare to current best practices?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "web_search",
                 "arguments": {"query": "LLM client retry backoff best practices", "num_results": 5}},
                {"id": "c2", "name": "kb_search",
                 "arguments": {"query": "retry policy internal guidelines"}},
                {"id": "c3", "name": "search_files",
                 "arguments": {"pattern": "max_retries", "path": "datacore/llm"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "web_search",
         "content": "[1] Exponential backoff with jitter is recommended..."},
        {"role": "tool", "tool_call_id": "c2", "name": "kb_search",
         "content": "KB#42: internal standard is 3 retries, base 1s."},
        {"role": "tool", "tool_call_id": "c3", "name": "search_files",
         "content": "datacore/llm/client.py:73: max_retries = int(os.getenv(...))"},
        {"role": "assistant",
         "content": "Your client already matches best practice: 3 retries with jittered exponential backoff."},
    ]
    return Trace(messages=messages, tools=tools,
                 metadata={"_tool": "datacall", "_version": "2.0", "_pattern": "parallel"})


def _multihop_trace() -> Trace:
    """Sequential dependency: search, then fetch the top result, then answer."""
    tools = [get_tool("web_search"), get_tool("fetch_url")]
    messages = [
        {"role": "user", "content": "What's the headline feature in the latest OpenClaw release?"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "h1", "name": "web_search",
                         "arguments": {"query": "OpenClaw latest release notes"}}]},
        {"role": "tool", "tool_call_id": "h1", "name": "web_search",
         "content": "[1] OpenClaw v2 — https://docs.openclaw.ai/changelog"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "h2", "name": "fetch_url",
                         "arguments": {"url": "https://docs.openclaw.ai/changelog"}}]},
        {"role": "tool", "tool_call_id": "h2", "name": "fetch_url",
         "content": "v2 adds Tool Search for large tool catalogs."},
        {"role": "assistant",
         "content": "The headline feature is Tool Search, for discovering tools in large catalogs."},
    ]
    return Trace(messages=messages, tools=tools,
                 metadata={"_tool": "datacall", "_version": "2.0", "_pattern": "multi_hop"})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_registry_loads():
    names = {t.name for t in list_tools()}
    assert {"web_search", "fetch_url", "kb_search", "search_files", "calculator"} <= names
    web = get_tool("web_search")
    assert web.domain == "web"
    assert "query" in web.parameters["properties"]


def test_standard_catalog_has_all_19_tools():
    expected = {
        # Read / retrieve (7)
        "web_search",
        "fetch_url",
        "kb_search",
        "get_document",
        "search_files",
        "read_file",
        "query_database",
        # Compute (3)
        "execute_python",
        "run_shell",
        "calculator",
        # Mutate (2)
        "write_file",
        "edit_file",
        # Async / long-running (3)
        "start_process",
        "check_process",
        "sleep",
        # Manage / schedule / delegate (2)
        "manage_cron",
        "delegate_task",
        # Ground / external API (2)
        "get_current_datetime",
        "get_weather",
    }
    tools = list_tools()
    actual = {t.name for t in tools}
    assert actual == expected, f"missing={expected - actual} extra={actual - expected}"
    assert len(tools) == 19
    for tool in tools:
        assert tool.description.strip(), f"{tool.name}: empty description"
        assert tool.domain.strip(), f"{tool.name}: empty domain"
        params = tool.parameters
        assert params.get("type") == "object", f"{tool.name}: parameters.type must be 'object'"
        props = params.get("properties")
        assert isinstance(props, dict), f"{tool.name}: parameters.properties must be a dict"
        required = params.get("required", [])
        assert isinstance(required, list), f"{tool.name}: parameters.required must be a list"
        for req in required:
            assert req in props, f"{tool.name}: required arg '{req}' not declared in properties"


def test_parallel_validates():
    ok, errors = validate_trace(_parallel_trace())
    assert ok, errors


def test_multihop_validates():
    ok, errors = validate_trace(_multihop_trace())
    assert ok, errors


def test_validation_catches_missing_result():
    bad = _parallel_trace()
    # Drop the observation for call c2 -> unanswered tool_call
    bad.messages = [m for m in bad.messages if m.get("tool_call_id") != "c2"]
    ok, errors = validate_trace(bad)
    assert not ok
    assert any("c2" in e for e in errors), errors


def test_validation_catches_bad_argument_type():
    bad = _parallel_trace()
    bad.messages[1]["tool_calls"][0]["arguments"]["num_results"] = "five"  # should be integer
    ok, errors = validate_trace(bad)
    assert not ok
    assert any("num_results" in e for e in errors), errors


def test_validation_catches_undeclared_tool():
    bad = _multihop_trace()
    bad.tools = [get_tool("web_search")]  # fetch_url no longer declared
    ok, errors = validate_trace(bad)
    assert not ok
    assert any("fetch_url" in e for e in errors), errors


def test_chatml_serialization():
    entry = to_chatml_entry(_parallel_trace())
    assert "messages" in entry and "tools" in entry
    assert len(entry["tools"]) == 3
    assert entry["_tool"] == "datacall"  # provenance carried

    call_turn = entry["messages"][1]
    assert call_turn["role"] == "assistant"
    assert call_turn["content"] is None
    assert len(call_turn["tool_calls"]) == 3
    # arguments must be a DICT (HuggingFace/unsloth convention), not a JSON string
    args = call_turn["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, dict), f"expected dict arguments for HF chat templates, got {type(args)}"
    assert args["query"]

    tool_turn = entry["messages"][2]
    assert tool_turn["role"] == "tool" and tool_turn["tool_call_id"] == "c1"


def test_sharegpt_flattens_parallel():
    entry = to_sharegpt_entry(_parallel_trace())
    convs = entry["conversations"]
    froms = [c["from"] for c in convs]
    # 3 parallel calls -> 3 function_call + 3 observation pairs, interleaved
    assert froms.count("function_call") == 3
    assert froms.count("observation") == 3
    # each function_call is immediately followed by its observation
    for i, f in enumerate(froms):
        if f == "function_call":
            assert froms[i + 1] == "observation", froms
    # tools catalog serialized as a JSON string
    assert isinstance(entry["tools"], str)
    assert len(json.loads(entry["tools"])) == 3


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print("-" * 60)
    print(f"{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
