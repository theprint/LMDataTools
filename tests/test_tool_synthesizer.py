# tests/test_tool_synthesizer.py
"""
Offline unit tests for the Phase 2 tool-calling trace synthesizer
(datacore/tools/synthesizer.py).

Run directly:  python tests/test_tool_synthesizer.py
Or via pytest: pytest tests/test_tool_synthesizer.py
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.tools import (  # noqa: E402
    PATTERNS,
    TraceSynthesizer,
    check_pattern_conformance,
    get_tool,
    list_tools,
    plan_to_trace,
    select_tools_for_prompt,
    synthesize_toolset,
    to_chatml_entry,
    to_sharegpt_entry,
    validate_trace,
)


class _StubClient:
    """Offline stub mimicking LLMClient.call_structured()."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def call_structured(self, **kwargs):
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _sample_plan(pattern):
    if pattern == "no_tool":
        return {"steps": [], "final_answer": "HTTP 404 means the requested resource was not found."}
    if pattern == "single":
        return {
            "steps": [{
                "thought": "",
                "calls": [{
                    "name": "calculator",
                    "arguments": {"expression": "(1280 * 0.18) + 42"},
                    "result": "272.4",
                }],
            }],
            "final_answer": "The total is 272.4.",
        }
    if pattern == "parallel":
        return {
            "steps": [{
                "thought": "",
                "calls": [
                    {
                        "name": "web_search",
                        "arguments": {"query": "Python asyncio timeout", "num_results": 3},
                        "result": "[1] asyncio.wait_for docs...",
                    },
                    {
                        "name": "kb_search",
                        "arguments": {"query": "internal timeout policy"},
                        "result": "KB#12: default read timeout is 120s.",
                    },
                ],
            }],
            "final_answer": "Docs recommend wait_for; our internal default is 120s.",
        }
    if pattern == "multi_hop":
        return {
            "steps": [
                {
                    "thought": "",
                    "calls": [{
                        "name": "web_search",
                        "arguments": {"query": "OpenClaw changelog"},
                        "result": "[1] https://docs.openclaw.ai/changelog",
                    }],
                },
                {
                    "thought": "",
                    "calls": [{
                        "name": "fetch_url",
                        "arguments": {"url": "https://docs.openclaw.ai/changelog"},
                        "result": "v2 adds Tool Search.",
                    }],
                },
            ],
            "final_answer": "The latest release adds Tool Search.",
        }
    if pattern == "error_recovery":
        return {
            "steps": [
                {
                    "thought": "",
                    "calls": [{
                        "name": "read_file",
                        "arguments": {"path": "config/missing.yml"},
                        "result": "Error: FileNotFoundError: config/missing.yml",
                    }],
                },
                {
                    "thought": "",
                    "calls": [{
                        "name": "search_files",
                        "arguments": {"pattern": "timeout"},
                        "result": "datacore/llm/client.py:122: LLM_TIMEOUT",
                    }],
                },
            ],
            "final_answer": "That file does not exist; timeout is configured in datacore/llm/client.py.",
        }
    raise ValueError(pattern)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_select_tools_includes_hop_partner_and_distractors():
    catalog = list_tools()
    selected = select_tools_for_prompt(
        "search the web for release notes",
        catalog,
        pattern="multi_hop",
        min_tools=5,
        max_tools=7,
        rng=random.Random(42),
    )
    assert 5 <= len(selected) <= 7
    names = {t.name for t in selected}
    assert "web_search" in names
    assert "fetch_url" in names  # hop partner pulled in automatically
    assert len(names) > 2  # unused distractors present

    # Deterministic with the same seed
    selected_again = select_tools_for_prompt(
        "search the web for release notes",
        catalog,
        pattern="multi_hop",
        min_tools=5,
        max_tools=7,
        rng=random.Random(42),
    )
    assert [t.name for t in selected] == [t.name for t in selected_again]


def test_plan_to_trace_normalizes_args_and_results():
    tools = [get_tool("web_search"), get_tool("calculator")]
    plan = {
        "steps": [{
            "thought": "Need both search and math.",
            "calls": [
                {
                    "name": "web_search",
                    "arguments": json.dumps({"query": "test", "num_results": 2}),
                    "result": {"hits": ["a", "b"]},
                },
                {
                    "name": "calculator",
                    "arguments": {"expression": "2 + 2"},
                    "result": 4,
                },
            ],
        }],
        "final_answer": "Done.",
    }
    trace = plan_to_trace("Do both", plan, tools, system_prompt="Be concise.")
    ok, errors = validate_trace(trace)
    assert ok, errors

    assert trace.messages[0]["role"] == "system"
    call_turn = trace.messages[2]
    assert [c["id"] for c in call_turn["tool_calls"]] == ["call_1", "call_2"]
    assert call_turn["tool_calls"][0]["arguments"] == {"query": "test", "num_results": 2}
    assert trace.messages[3]["content"] == '{"hits": ["a", "b"]}'
    assert trace.messages[4]["content"] == "4"


def test_check_pattern_conformance():
    tools = [get_tool("web_search"), get_tool("fetch_url"), get_tool("kb_search"),
             get_tool("calculator"), get_tool("read_file"), get_tool("search_files")]
    for pat in PATTERNS:
        trace = plan_to_trace("Prompt", _sample_plan(pat), tools)
        assert check_pattern_conformance(trace, pat) == [], f"Failed for {pat}"

    # Mismatches must be flagged
    single_trace = plan_to_trace("Prompt", _sample_plan("single"), tools)
    assert check_pattern_conformance(single_trace, "parallel")
    assert check_pattern_conformance(single_trace, "multi_hop")
    assert check_pattern_conformance(single_trace, "no_tool")

    no_tool_trace = plan_to_trace("Prompt", {"steps": [], "final_answer": ""}, tools)
    assert check_pattern_conformance(no_tool_trace, "no_tool")  # empty final answer


def test_synthesize_trace_all_patterns():
    tools = [get_tool("web_search"), get_tool("fetch_url"), get_tool("kb_search"),
             get_tool("calculator"), get_tool("read_file"), get_tool("search_files")]
    for pat in PATTERNS:
        stub = _StubClient([_sample_plan(pat)])
        synth = TraceSynthesizer(client=stub, catalog=tools, seed=7)
        trace = synth.synthesize_trace("Test prompt", pattern=pat, tools=tools)
        assert trace is not None, f"Returned None for {pat}"
        ok, errors = validate_trace(trace)
        assert ok, errors
        assert trace.metadata["_pattern"] == pat
        assert trace.metadata["_tool"] == "datacall"

        chatml = to_chatml_entry(trace)
        assert "messages" in chatml and "tools" in chatml
        sharegpt = to_sharegpt_entry(trace)
        assert "conversations" in sharegpt and "tools" in sharegpt


def test_synthesize_trace_retries_with_validation_feedback():
    tools = [get_tool("web_search"), get_tool("fetch_url")]
    bad_plan = {
        "steps": [{
            "calls": [{
                "name": "web_search",
                "arguments": {"query": "test", "num_results": "five"},  # wrong type
                "result": "results",
            }]
        }],
        "final_answer": "Answer.",
    }
    good_plan = {
        "steps": [{
            "calls": [{
                "name": "web_search",
                "arguments": {"query": "test", "num_results": 5},
                "result": "[1] ok",
            }]
        }],
        "final_answer": "Answer.",
    }
    stub = _StubClient([bad_plan, good_plan])
    synth = TraceSynthesizer(client=stub, catalog=tools, max_attempts=3)
    trace = synth.synthesize_trace("Find test docs", pattern="single", tools=tools)
    assert trace is not None
    assert len(stub.calls) == 2
    assert "num_results" in stub.calls[1]["prompt"]


def test_synthesize_trace_returns_none_after_max_attempts():
    tools = [get_tool("web_search")]
    bad = {"steps": [], "final_answer": "No tool used."}  # violates 'single'
    stub = _StubClient([bad, bad])
    synth = TraceSynthesizer(client=stub, catalog=tools, max_attempts=2)
    assert synth.synthesize_trace("Search for X", pattern="single", tools=tools) is None
    assert len(stub.calls) == 2


def test_synthesize_batch_preserves_order_and_calls_on_result():
    tools = [get_tool("web_search"), get_tool("fetch_url"), get_tool("calculator")]
    items = [
        {"user_prompt": "q1", "pattern": "single", "tools": tools},
        {"user_prompt": "q2", "pattern": "no_tool", "tools": tools},
    ]
    stub = _StubClient([_sample_plan("single"), _sample_plan("no_tool")])
    synth = TraceSynthesizer(client=stub, catalog=tools, seed=1)
    seen = []
    results = synth.synthesize_batch(items, max_workers=1, on_result=lambda i, it, r: seen.append((i, r is not None)))
    assert len(results) == 2
    assert all(r is not None for r in results)
    assert seen == [(0, True), (1, True)]
    assert results[0].metadata["_pattern"] == "single"
    assert results[1].metadata["_pattern"] == "no_tool"


def test_synthesize_toolset_validates_and_deduplicates():
    stub = _StubClient([{
        "tools": [
            {
                "name": "lookup_recipe",
                "description": "Search recipes by ingredient.",
                "domain": "cooking",
                "tags": ["search", "read"],
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
            {
                "name": "lookup_recipe",  # duplicate — skipped
                "description": "Duplicate entry.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "Bad Name!",  # invalid snake_case — skipped
                "description": "Invalid name.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "scale_ingredients",
                "description": "Scale ingredient quantities by factor.",
                "parameters": "not-a-schema",  # malformed — skipped
            },
        ]
    }])
    tools = synthesize_toolset(stub, ["home cooking", "baking"], count=4)
    assert [t.name for t in tools] == ["lookup_recipe"]
    assert tools[0].domain == "cooking"


def test_datacall_helpers():
    import shutil
    import tempfile
    import datacall

    assert datacall.validate_output_format("chatml") == "chatml"
    assert datacall.validate_output_format("ShareGPT") == "sharegpt"
    for bad in ("alpaca", "qa", ""):
        try:
            datacall.validate_output_format(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    source = [
        {"instruction": "Q1", "input": "", "output": "A1"},
        {"messages": [
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "res"},
            {"role": "assistant", "content": "A2"},
        ]},
        {"question": "", "answer": "skip me"},
    ]
    pairs = datacall.extract_source_pairs(source)
    assert pairs == [
        {"question": "Q1", "answer": "A1"},
        {"question": "Q2", "answer": "A2"},
    ]

    # builtin catalog
    assert len(datacall.resolve_catalog("builtin")) == 19

    tmpdir = tempfile.mkdtemp()
    try:
        # custom catalog
        custom_path = os.path.join(tmpdir, "custom_tools.json")
        with open(custom_path, "w", encoding="utf-8") as f:
            json.dump({
                "ping": {
                    "description": "Ping a host.",
                    "domain": "net",
                    "tags": ["read"],
                    "parameters": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]},
                }
            }, f)
        loaded = datacall.resolve_catalog("custom", import_path=tmpdir, custom_tools_file="custom_tools.json")
        assert [t.name for t in loaded] == ["ping"]

        # synthesize catalog persists {dataset_name}-tools.json
        stub = _StubClient([{
            "tools": [{
                "name": "lookup_part",
                "description": "Find a part by SKU.",
                "domain": "inventory",
                "tags": ["search"],
                "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]},
            }]
        }])
        synth_tools = datacall.resolve_catalog(
            "synthesize",
            client=stub,
            sample_prompts=["Find part SKU-42"],
            synthesize_count=1,
            output_path=tmpdir,
            dataset_name="inv-test",
        )
        assert [t.name for t in synth_tools] == ["lookup_part"]
        assert os.path.exists(os.path.join(tmpdir, "inv-test-tools.json"))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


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
