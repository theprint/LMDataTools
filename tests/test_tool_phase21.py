# tests/test_tool_phase21.py
"""
Offline unit tests for Phase 2.1 (Quality, Telemetry & Verification):
  * enum & array items JSON-Schema validation in schema.py
  * simulated-error detection & ToolMetrics accounting in metrics.py
  * error_recovery conformance, anti-echo/anti-leak/duplicate-call quality
    guards, and coverage-balanced selection in synthesizer.py
  * README tool_stats section rendering in datacore/io/readme.py
  * dataset/template verifier & model eval harness in verify.py

Run directly:  python tests/test_tool_phase21.py
Or via pytest: pytest tests/test_tool_phase21.py
"""

import json
import os
import random
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.io.readme import generate_standard_readme  # noqa: E402
from datacore.tools import (  # noqa: E402
    ToolDefinition,
    ToolMetrics,
    Trace,
    TraceSynthesizer,
    check_dataset,
    check_pattern_conformance,
    check_trace_quality,
    eval_model_on_dataset,
    format_tool_stats_line,
    get_tool,
    is_simulated_error_result,
    list_tools,
    parse_tool_stats_line,
    plan_to_trace,
    select_tools_for_prompt,
    to_chatml_entry,
    to_sharegpt_entry,
)
from datacore.tools.schema import validate_arguments  # noqa: E402


class _StubClient:
    """Offline stub mimicking LLMClient.call_structured()."""

    def __init__(self, responses):
        self._responses = list(responses)
        self._lock = threading.Lock()
        self.calls = []

    def call_structured(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---------------------------------------------------------------------------
# 1. Schema validation: enum & array items
# ---------------------------------------------------------------------------

def test_validate_arguments_enum_and_array_items():
    cron = get_tool("manage_cron")
    assert validate_arguments({"action": "create"}, cron) == []
    errs = validate_arguments({"action": "destroy"}, cron)
    assert errs and "enum" in errs[0]

    custom = ToolDefinition(
        name="tag_items",
        description="Apply tags and ids.",
        parameters={
            "type": "object",
            "properties": {
                "ids": {"type": "array", "items": {"type": "integer"}},
                "modes": {"type": "array", "items": {"type": "string", "enum": ["fast", "safe"]}},
            },
            "required": ["ids"],
        },
    )
    assert validate_arguments({"ids": [1, 2, 3], "modes": ["fast", "safe"]}, custom) == []

    bad_type = validate_arguments({"ids": [1, "two", True]}, custom)
    assert len(bad_type) == 2
    assert "ids[1]" in bad_type[0]
    assert "ids[2]" in bad_type[1]

    bad_enum = validate_arguments({"ids": [1], "modes": ["fast", "turbo"]}, custom)
    assert len(bad_enum) == 1
    assert "modes[1]" in bad_enum[0] and "enum" in bad_enum[0]


# ---------------------------------------------------------------------------
# 2. Simulated error detection
# ---------------------------------------------------------------------------

def test_is_simulated_error_result_positives_and_negatives():
    positives = [
        "",
        "   ",
        "[]",
        "{}",
        "Error: FileNotFoundError: missing.yml",
        "HTTP 404 Not Found",
        "Permission denied when reading /etc/shadow",
        "No results found for query",
        "Command exited with exit_code=1",
        "Invalid syntax near SELECT",
        json.dumps({"error": "timeout exceeded"}),
        json.dumps({"ok": False, "message": "boom"}),
        json.dumps({"success": False}),
        json.dumps({"status": "not_found"}),
        json.dumps({"exit_code": 2, "stderr": "oops"}),
        json.dumps({"results": []}),
        json.dumps({"matches": []}),
    ]
    for sample in positives:
        assert is_simulated_error_result(sample), f"Expected error=True for {sample!r}"

    negatives = [
        "KB#12: default read timeout is 120s.",
        "datacore/llm/client.py:122: LLM_TIMEOUT",
        "[1] asyncio.wait_for documentation",
        "272.4",
        json.dumps({"ok": True, "exit_code": 0, "results": [{"id": 1}]}),
        json.dumps({"status": "completed", "message": "ok"}),
        "The user requested a timeout policy summary.",
    ]
    for sample in negatives:
        assert not is_simulated_error_result(sample), f"Expected error=False for {sample!r}"


# ---------------------------------------------------------------------------
# 3. ToolMetrics accounting, checkpoint roundtrip, protocol, thread-safety
# ---------------------------------------------------------------------------

def test_tool_metrics_accounting_and_invariants():
    tools = [get_tool("web_search"), get_tool("fetch_url"), get_tool("calculator")]
    metrics = ToolMetrics(catalog=tools)

    # Bad attempt: undeclared tool + wrong type on web_search
    bad_trace = Trace(
        messages=[
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "web_search", "arguments": {"query": "x", "num_results": "five"}},
                    {"id": "c2", "name": "ghost_tool", "arguments": {}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "ok"},
            {"role": "tool", "tool_call_id": "c2", "name": "ghost_tool", "content": "nope"},
            {"role": "assistant", "content": "done"},
        ],
        tools=tools,
    )
    metrics.record_attempt_failure(
        bad_trace,
        schema_errors=[
            "web_search: argument 'num_results' expected integer, got str",
            "msg[1]: tool 'ghost_tool' not declared in trace.tools",
        ],
        pattern_errors=[],
        quality_errors=[],
    )
    metrics.record_attempt_failure(None, [], [], [], llm_error=True)

    # Good error_recovery trace on attempt 3
    good_trace = plan_to_trace(
        "Find changelog",
        {
            "steps": [
                {"calls": [{"name": "fetch_url", "arguments": {"url": "https://x.test/old"}, "result": "HTTP 404 Not Found"}]},
                {"calls": [{"name": "web_search", "arguments": {"query": "changelog"}, "result": "[1] v2 released"}]},
            ],
            "final_answer": "v2 was released.",
        },
        tools,
    )
    metrics.record_entry_outcome(tools, good_trace, "error_recovery", attempts_used=3)

    # Failed entry (exhausted retries)
    metrics.record_entry_outcome(tools, None, "single", attempts_used=2)

    stats = metrics.to_dict()
    assert stats["entries"]["attempted"] == 2
    assert stats["entries"]["succeeded"] == 1
    assert stats["entries"]["failed"] == 1
    assert stats["entries"]["success_rate"] == 0.5
    assert stats["entries"]["first_try_pass_rate"] == 0.0
    assert stats["entries"]["total_retries"] == 3
    assert stats["entries"]["failure_reasons"]["schema_error"] == 1
    assert stats["entries"]["failure_reasons"]["llm_error"] == 1

    assert stats["calls"]["succeeded"] == 2
    assert stats["calls"]["failed"] == 2
    assert stats["calls"]["success_failure_ratio"] == "2:2"
    assert sum(t["failed"] for t in stats["per_tool"].values()) == stats["calls"]["failed"]

    # Intentional simulated error on fetch_url is tracked separately from validator failures
    assert stats["per_tool"]["fetch_url"]["simulated_errors"] == 1
    assert stats["per_tool"]["fetch_url"]["failed"] == 0
    assert stats["per_tool"]["web_search"]["failed"] == 1
    assert stats["per_tool"]["ghost_tool"]["failed"] == 1

    assert stats["coverage"]["catalog_size"] == 3
    assert stats["coverage"]["tools_used"] == 2
    assert stats["coverage"]["tools_unused"] == ["calculator"]
    assert round(stats["coverage"]["distractor_ignore_rate"], 4) == round(1 / 3, 4)

    # Checkpoint state roundtrip
    restored = ToolMetrics(catalog=tools)
    restored.load_state(metrics.to_state())
    assert restored.to_dict() == stats

    # Stdout protocol roundtrip
    line = format_tool_stats_line(stats)
    assert line.startswith("TOOL_STATS ")
    assert parse_tool_stats_line(line) == stats
    assert parse_tool_stats_line("TOKENS 10/20") is None
    assert parse_tool_stats_line("TOOL_STATS {not-json") is None


def test_tool_metrics_thread_safety():
    tools = [get_tool("web_search"), get_tool("calculator")]
    metrics = ToolMetrics(catalog=tools)

    def _worker():
        for _ in range(50):
            trace = plan_to_trace(
                "calc",
                {
                    "steps": [{"calls": [{"name": "calculator", "arguments": {"expression": "1+1"}, "result": "2"}]}],
                    "final_answer": "2.",
                },
                tools,
            )
            metrics.record_entry_outcome(tools, trace, "single", attempts_used=1)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    stats = metrics.to_dict()
    assert stats["entries"]["attempted"] == 200
    assert stats["entries"]["succeeded"] == 200
    assert stats["calls"]["succeeded"] == 200
    assert stats["per_tool"]["calculator"]["called"] == 200


# ---------------------------------------------------------------------------
# 4. Conformance & Quality guards
# ---------------------------------------------------------------------------

def test_error_recovery_conformance_requires_error_and_recovery():
    tools = [get_tool("read_file"), get_tool("search_files")]

    happy = plan_to_trace(
        "Find timeout",
        {
            "steps": [
                {"calls": [{"name": "read_file", "arguments": {"path": "a.py"}, "result": "ok: timeout=30"}]},
                {"calls": [{"name": "search_files", "arguments": {"pattern": "timeout"}, "result": "a.py:1"}]},
            ],
            "final_answer": "Found timeout=30 in a.py.",
        },
        tools,
    )
    assert any("step-1" in e for e in check_pattern_conformance(happy, "error_recovery"))

    all_errors = plan_to_trace(
        "Find timeout",
        {
            "steps": [
                {"calls": [{"name": "read_file", "arguments": {"path": "missing.py"}, "result": "Error: FileNotFoundError"}]},
                {"calls": [{"name": "search_files", "arguments": {"pattern": "timeout"}, "result": "No matches found"}]},
            ],
            "final_answer": "Could not locate timeout.",
        },
        tools,
    )
    assert any("recover" in e for e in check_pattern_conformance(all_errors, "error_recovery"))

    valid = plan_to_trace(
        "Find timeout",
        {
            "steps": [
                {"calls": [{"name": "read_file", "arguments": {"path": "missing.py"}, "result": "Error: FileNotFoundError"}]},
                {"calls": [{"name": "search_files", "arguments": {"pattern": "timeout"}, "result": "config.py:9: TIMEOUT=30"}]},
            ],
            "final_answer": "The timeout is set to 30 in config.py.",
        },
        tools,
    )
    assert check_pattern_conformance(valid, "error_recovery") == []


def test_check_trace_quality_guards():
    tools = [get_tool("web_search"), get_tool("kb_search")]

    # Duplicate parallel calls
    dup = plan_to_trace(
        "Search",
        {
            "steps": [{
                "calls": [
                    {"name": "web_search", "arguments": {"query": "q", "num_results": 3}, "result": "a"},
                    {"name": "web_search", "arguments": {"num_results": 3, "query": "q"}, "result": "b"},
                ]
            }],
            "final_answer": "Summary of results.",
        },
        tools,
    )
    assert any("duplicate" in e for e in check_trace_quality(dup))

    # Verbatim echo from tool result into final answer
    long_text = (
        "Python asyncio provides structured concurrency primitives and timeout helpers "
        "such as wait_for to cancel coroutines cleanly when deadlines expire."
    )
    echo = plan_to_trace(
        "Explain asyncio timeout",
        {
            "steps": [{"calls": [{"name": "web_search", "arguments": {"query": "asyncio timeout"}, "result": long_text}]}],
            "final_answer": long_text,
        },
        tools,
    )
    assert any("echo" in e for e in check_trace_quality(echo))

    # Meta-leakage phrase
    leak = plan_to_trace(
        "Explain HTTP 404",
        {
            "steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "404"}, "result": "HTTP 404 = not found"}]}],
            "final_answer": "According to the reference answer, HTTP 404 means not found.",
        },
        tools,
    )
    assert any("meta-instructions" in e for e in check_trace_quality(leak))

    # Clean trace passes
    clean = plan_to_trace(
        "Compare asyncio timeout",
        {
            "steps": [{
                "calls": [
                    {"name": "web_search", "arguments": {"query": "asyncio wait_for"}, "result": "wait_for wraps coroutines"},
                    {"name": "kb_search", "arguments": {"query": "timeout policy"}, "result": "default is 120 seconds"},
                ]
            }],
            "final_answer": "Use asyncio.wait_for; our internal default timeout is 120 seconds.",
        },
        tools,
    )
    assert check_trace_quality(clean) == []


# ---------------------------------------------------------------------------
# 5. Coverage-balanced tool selection
# ---------------------------------------------------------------------------

def test_select_tools_coverage_balancing_improves_spread():
    catalog = list_tools()
    # Neutral prompts with no repeated lexical hits across the catalog
    prompts = [f"alpha beta gamma item {i}" for i in range(20)]

    balanced_rng = random.Random(123)
    balanced_usage = {}
    for p in prompts:
        selected = select_tools_for_prompt(
            p, catalog, pattern="single", min_tools=4, max_tools=4,
            rng=balanced_rng, usage_counts=balanced_usage,
        )
        for t in selected:
            balanced_usage[t.name] = balanced_usage.get(t.name, 0) + 1

    # With 20 * 4 = 80 slots across 19 tools, balanced selection covers all 19 evenly.
    assert len(balanced_usage) == len(catalog)
    assert max(balanced_usage.values()) - min(balanced_usage.values()) <= 3

    # Genuine lexical match must still be selected even when heavily penalized
    heavily_used = {t.name: 0 for t in catalog}
    heavily_used["delegate_task"] = 100
    selected = select_tools_for_prompt(
        "delegate this task to a sub-agent", catalog, pattern="single",
        min_tools=4, max_tools=4, rng=random.Random(7), usage_counts=heavily_used,
    )
    assert "delegate_task" in {t.name for t in selected}


# ---------------------------------------------------------------------------
# 6. TraceSynthesizer end-to-end metrics collection
# ---------------------------------------------------------------------------

def test_synthesizer_collects_metrics_across_retries_and_batch():
    tools = [get_tool("web_search"), get_tool("calculator")]
    bad_plan = {
        "steps": [{
            "calls": [
                {"name": "web_search", "arguments": {"query": "x"}, "result": "r1"},
                {"name": "web_search", "arguments": {"query": "x"}, "result": "r2"},
            ]
        }],
        "final_answer": "Duplicate calls should fail quality check.",
    }
    good_plan = {
        "steps": [{"calls": [{"name": "calculator", "arguments": {"expression": "6 * 7"}, "result": "42"}]}],
        "final_answer": "The answer is 42.",
    }
    no_tool_plan = {"steps": [], "final_answer": "No tool needed here."}

    stub = _StubClient([bad_plan, good_plan, no_tool_plan])
    synth = TraceSynthesizer(client=stub, catalog=tools, max_attempts=2, seed=5)
    results = synth.synthesize_batch(
        [
            {"user_prompt": "6*7", "pattern": "single", "tools": tools},
            {"user_prompt": "hi", "pattern": "no_tool", "tools": tools},
        ],
        max_workers=1,
    )
    assert len(results) == 2 and all(r is not None for r in results)

    stats = synth.metrics.to_dict()
    assert stats["entries"]["attempted"] == 2
    assert stats["entries"]["succeeded"] == 2
    assert stats["entries"]["total_retries"] == 1
    assert stats["entries"]["first_try_pass_rate"] == 0.5
    assert stats["entries"]["failure_reasons"]["quality_error"] == 1
    assert stats["calls"]["succeeded"] == 1
    assert stats["calls"]["failed"] == 2
    assert stats["calls"]["success_failure_ratio"] == "1:2"


# ---------------------------------------------------------------------------
# 7. README tool_stats section rendering
# ---------------------------------------------------------------------------

def test_readme_renders_tool_stats_section_when_present():
    sample_data = {"out.json": [{"messages": [], "tools": []}]}
    base_meta = {"created_at": "2026-12-25T16:00:00", "config": {"dataset_name": "tc"}}

    plain_md = generate_standard_readme("datacall", "tc", sample_data, base_meta)
    assert "## Tool-Calling Quality & Coverage" not in plain_md

    meta_with_stats = dict(base_meta)
    meta_with_stats["tool_stats"] = {
        "entries": {
            "attempted": 10,
            "succeeded": 9,
            "failed": 1,
            "success_rate": 0.9,
            "first_try_pass_rate": 0.8,
            "total_retries": 3,
            "failure_reasons": {"schema_error": 2, "pattern_mismatch": 1},
        },
        "calls": {"succeeded": 15, "failed": 2, "success_failure_ratio": "15:2", "success_rate": 0.8824},
        "per_tool": {
            "web_search": {
                "offered": 6,
                "called": 5,
                "succeeded": 5,
                "failed": 1,
                "success_failure_ratio": "5:1",
                "success_rate": 0.8333,
                "simulated_errors": 1,
            }
        },
        "patterns": {"single": 4, "parallel": 3, "multi_hop": 2, "error_recovery": 0, "no_tool": 0},
        "coverage": {
            "catalog_size": 19,
            "tools_used": 1,
            "tools_unused": ["calculator"],
            "avg_tools_offered": 5.0,
            "avg_calls_per_trace": 1.67,
            "distractor_ignore_rate": 0.7,
        },
    }
    md = generate_standard_readme("datacall", "tc", sample_data, meta_with_stats)
    assert "## Tool-Calling Quality & Coverage" in md
    assert "`15:2`" in md
    assert "### Pattern Distribution" in md
    assert "### Per-Tool Breakdown" in md
    assert "`web_search`" in md
    assert "`calculator`" in md


# ---------------------------------------------------------------------------
# 8. verify.check_dataset & mock tokenizer dry-run
# ---------------------------------------------------------------------------

class _GoodTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=False):
        parts = [json.dumps(tools or [])]
        for m in messages:
            parts.append(str(m.get("role", "")))
            parts.append(str(m.get("content") or ""))
            for tc in m.get("tool_calls") or []:
                parts.append(tc["function"]["name"])
        return "\n".join(parts)


class _DroppingTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=False):
        return "user: hi\nassistant: done"


def test_check_dataset_chatml_sharegpt_and_template_dry_run():
    tools = [get_tool("web_search"), get_tool("manage_cron")]
    trace = plan_to_trace(
        "Search docs",
        {"steps": [{"calls": [{"name": "web_search", "arguments": {"query": "docs"}, "result": "doc result text"}]}],
         "final_answer": "Here are the docs."},
        tools,
        metadata={"_pattern": "single"},
    )
    chatml_ok = to_chatml_entry(trace)
    sharegpt_ok = to_sharegpt_entry(trace)

    # Valid ChatML + passing mock tokenizer
    rep_ok = check_dataset([chatml_ok], tokenizer=_GoodTokenizer())
    assert rep_ok["valid_entries"] == 1
    assert rep_ok["invalid_entries"] == 0
    assert rep_ok["template_check"]["passed"] == 1
    assert rep_ok["template_check"]["failed"] == 0

    # Silent template drop caught
    rep_drop = check_dataset([chatml_ok], tokenizer=_DroppingTokenizer())
    assert rep_drop["template_check"]["failed"] == 1
    assert rep_drop["template_check"]["errors"]

    # Valid ShareGPT
    rep_sg = check_dataset([sharegpt_ok])
    assert rep_sg["valid_entries"] == 1

    # Stringified arguments, missing tools[], bad enum, duplicate parallel calls
    bad_str_args = json.loads(json.dumps(chatml_ok))
    bad_str_args["messages"][1]["tool_calls"][0]["function"]["arguments"] = '{"query": "docs"}'

    bad_no_tools = json.loads(json.dumps(chatml_ok))
    bad_no_tools["tools"] = []

    bad_enum = to_chatml_entry(plan_to_trace(
        "Schedule job",
        {"steps": [{"calls": [{"name": "manage_cron", "arguments": {"action": "explode"}, "result": "err"}]}],
         "final_answer": "Failed."},
        tools,
    ))

    bad_dup = to_chatml_entry(plan_to_trace(
        "Search twice",
        {"steps": [{"calls": [
            {"name": "web_search", "arguments": {"query": "x"}, "result": "r1"},
            {"name": "web_search", "arguments": {"query": "x"}, "result": "r2"},
        ]}], "final_answer": "Done."},
        tools,
    ))

    rep_bad = check_dataset([bad_str_args, bad_no_tools, bad_enum, bad_dup])
    assert rep_bad["invalid_entries"] == 4
    joined = [" ".join(r["errors"]) for r in rep_bad["errors"]]
    assert "dict" in joined[0]
    assert "tools" in joined[1]
    assert "enum" in joined[2]
    assert "duplicate" in joined[3]


# ---------------------------------------------------------------------------
# 9. verify.eval_model_on_dataset
# ---------------------------------------------------------------------------

def test_eval_model_on_dataset_scoring():
    tools = [get_tool("web_search"), get_tool("calculator"), get_tool("kb_search")]

    # Case 0: single -> exact match, valid args (TP)
    e0 = to_chatml_entry(plan_to_trace(
        "calc",
        {"steps": [{"calls": [{"name": "calculator", "arguments": {"expression": "2+2"}, "result": "4"}]}],
         "final_answer": "4."},
        tools,
    ))
    # Case 1: parallel (web_search + kb_search) -> model calls both, one with bad arg type (TP)
    e1 = to_chatml_entry(plan_to_trace(
        "compare",
        {"steps": [{"calls": [
            {"name": "web_search", "arguments": {"query": "a"}, "result": "r1"},
            {"name": "kb_search", "arguments": {"query": "b"}, "result": "r2"},
        ]}], "final_answer": "Both."},
        tools,
    ))
    # Case 2: no_tool -> model declines (TN)
    e2 = to_chatml_entry(plan_to_trace(
        "greet",
        {"steps": [], "final_answer": "Hello!"},
        tools,
    ))
    # Case 3: no_tool -> model wrongly calls calculator (FP)
    e3 = to_chatml_entry(plan_to_trace(
        "joke",
        {"steps": [], "final_answer": "Why did the..."},
        tools,
    ))

    preds_by_prompt = {
        "calc": [{"name": "calculator", "arguments": {"expression": "2+2"}}],
        "compare": [
            {"name": "web_search", "arguments": {"query": "a", "num_results": "three"}},  # invalid type
            {"name": "kb_search", "arguments": {"query": "b"}},
        ],
        "greet": [],
        "joke": [{"name": "calculator", "arguments": {"expression": "1"}}],
    }

    def _stub_call(messages, raw_tools):
        user_text = next(m["content"] for m in messages if m["role"] == "user")
        return preds_by_prompt[user_text]

    report = eval_model_on_dataset([e0, e1, e2, e3], call_fn=_stub_call, concurrency=1)
    assert report["total_evaluated"] == 4
    assert report["api_errors"] == 0

    cvd = report["call_vs_decline"]
    assert (cvd["tp"], cvd["fp"], cvd["tn"], cvd["fn"]) == (2, 1, 1, 0)
    assert cvd["recall"] == 1.0
    assert cvd["precision"] == round(2 / 3, 4)

    sel = report["tool_selection"]
    assert sel["evaluated"] == 2
    assert sel["exact_match"] == 2
    assert sel["exact_match_rate"] == 1.0

    par = report["parallel"]
    assert par["evaluated"] == 1
    assert par["parallel_triggered"] == 1
    assert par["exact_parallel_match"] == 1

    arg = report["arguments"]
    assert arg["total_predicted_calls"] == 4
    assert arg["valid_calls"] == 3
    assert arg["invalid_calls"] == 1
    assert arg["schema_valid_rate"] == 0.75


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
