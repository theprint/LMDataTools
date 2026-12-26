# tests/test_phase3b_dataconvo.py
"""
Offline unit and subprocess E2E tests for Phase 3B:
  * Causal forward-reference guard in check_trace_quality()
  * TraceSynthesizer.synthesize_turn() with globally unique call IDs & metrics
  * dataconvo.extract_initial_history() and dataconvo.expand_conversation()
    (plain + tool-bearing inputs, USE_TOOLS on/off, ChatML & ShareGPT)
  * dataconvo.py subprocess E2E with USE_TOOLS=True against an in-process
    local mock OpenAI HTTP server (zero Docker / GPU load)

Run directly:  python tests/test_phase3b_dataconvo.py
Or via pytest: pytest tests/test_phase3b_dataconvo.py
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dataconvo  # noqa: E402
from datacore.tools import (  # noqa: E402
    TraceSynthesizer,
    check_dataset,
    check_trace_quality,
    get_tool,
    parse_tool_stats_line,
    plan_to_trace,
    to_chatml_entry,
    validate_trace,
)
from datacore.tools.schema import Trace  # noqa: E402


class _StubClient:
    """Offline stub mimicking LLMClient.call() and call_structured()."""

    def __init__(self, text_replies=None, structured_replies=None, structured_fn=None):
        self._text = list(text_replies or [])
        self._struct = list(structured_replies or [])
        self._struct_fn = structured_fn
        self.text_calls = []
        self.struct_calls = []

    def call(self, **kwargs):
        self.text_calls.append(kwargs)
        return self._text.pop(0) if self._text else "Follow-up reply."

    def call_structured(self, **kwargs):
        self.struct_calls.append(kwargs)
        if self._struct_fn is not None:
            return self._struct_fn(kwargs.get("prompt", ""))
        return self._struct.pop(0)


def _pattern_aware_plan(prompt):
    pat_m = re.search(r"Pattern:\s*([^\n.]+)", prompt)
    pat = pat_m.group(1).lower() if pat_m else "single"
    if "parallel" in pat:
        return {
            "steps": [{"calls": [
                {"name": "kb_search", "arguments": {"query": "timeout"}, "result": "KB: timeout 120s."},
                {"name": "web_search", "arguments": {"query": "retry timeout"}, "result": "Web: use 120s."},
            ]}],
            "final_answer": "Both internal docs and web guidance use a 120s timeout.",
        }
    if "multi-hop" in pat:
        return {
            "steps": [
                {"calls": [{"name": "kb_search", "arguments": {"query": "timeout"}, "result": "See doc_9."}]},
                {"calls": [{"name": "web_search", "arguments": {"query": "doc_9 timeout"}, "result": "Default 120s."}]},
            ],
            "final_answer": "Default timeout is 120 seconds.",
        }
    if "error recovery" in pat:
        return {
            "steps": [
                {"calls": [{"name": "kb_search", "arguments": {"query": "missing"}, "result": "Error: not found"}]},
                {"calls": [{"name": "web_search", "arguments": {"query": "timeout"}, "result": "Default 120s."}]},
            ],
            "final_answer": "Recovered: default timeout is 120 seconds.",
        }
    return {
        "steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "timeout"}, "result": "Default timeout 120s."}]}],
        "final_answer": "The default timeout is 120 seconds.",
    }


# ---------------------------------------------------------------------------
# 1. Causal forward-reference guard
# ---------------------------------------------------------------------------

def test_causal_forward_reference_guard():
    tools = [get_tool("kb_search"), get_tool("get_document")]

    # Bad parallel turn: get_document uses doc_8492 which only appears in kb_search's result
    bad_parallel = plan_to_trace(
        "Find agency notes.",
        {
            "steps": [{
                "calls": [
                    {
                        "name": "kb_search",
                        "arguments": {"query": "character agency"},
                        "result": '{"results": [{"doc_id": "doc_8492", "title": "Agency"}]}',
                    },
                    {
                        "name": "get_document",
                        "arguments": {"doc_id": "doc_8492"},
                        "result": '{"doc_id": "doc_8492", "content": "Details about agency."}',
                    },
                ]
            }],
            "final_answer": "Agency relies on meaningful choices.",
        },
        tools,
    )
    errs = check_trace_quality(bad_parallel)
    assert any("only appears in another call's result" in e for e in errs), errs

    # Legitimate sequential multi_hop passes
    good_multihop = plan_to_trace(
        "Find agency notes.",
        {
            "steps": [
                {
                    "calls": [{
                        "name": "kb_search",
                        "arguments": {"query": "character agency"},
                        "result": '{"results": [{"doc_id": "doc_8492", "title": "Agency"}]}',
                    }]
                },
                {
                    "calls": [{
                        "name": "get_document",
                        "arguments": {"doc_id": "doc_8492"},
                        "result": '{"doc_id": "doc_8492", "content": "Details about agency."}',
                    }]
                },
            ],
            "final_answer": "Agency relies on meaningful choices.",
        },
        tools,
    )
    assert check_trace_quality(good_multihop) == []

    # Parallel turn referencing an ID already present in prior_messages passes
    ok_from_prior = check_trace_quality(
        bad_parallel,
        prior_messages=[{"role": "assistant", "content": "Earlier we saw doc_8492 in the index."}],
    )
    assert ok_from_prior == [], ok_from_prior


# ---------------------------------------------------------------------------
# 2. TraceSynthesizer.synthesize_turn()
# ---------------------------------------------------------------------------

def test_synthesize_turn_unique_call_ids_and_metrics():
    tools = [get_tool("kb_search"), get_tool("get_document")]
    turn1 = plan_to_trace(
        "What is our retry policy?",
        {
            "steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "retry"}, "result": "doc_11: 3 retries"}]}],
            "final_answer": "Default is 3 retries.",
        },
        tools,
    )
    prior = turn1.messages

    stub = _StubClient(
        structured_replies=[{
            "steps": [{"calls": [{"name": "get_document", "arguments": {"doc_id": "doc_11"}, "result": "doc_11 full: base 1s jitter"}]}],
            "final_answer": "Doc 11 specifies base 1s exponential backoff with jitter.",
        }]
    )
    synth = TraceSynthesizer(client=stub, catalog=tools, include_assistant_thought=False, seed=1)
    new_msgs = synth.synthesize_turn(
        prior_messages=prior,
        user_prompt="Can you open doc_11 for the backoff details?",
        tools=tools,
        pattern="single",
    )
    assert new_msgs is not None
    # New call ID must not collide with Turn 1's call_1
    new_call_id = new_msgs[0]["tool_calls"][0]["id"]
    assert new_call_id == "call_2", new_call_id

    full_trace = Trace(
        messages=prior + [{"role": "user", "content": "Can you open doc_11 for the backoff details?"}] + new_msgs,
        tools=tools,
    )
    ok, errs = validate_trace(full_trace)
    assert ok, errs
    stats = synth.metrics.to_dict()
    assert stats["entries"]["succeeded"] == 1
    assert stats["calls"]["succeeded"] == 1


# ---------------------------------------------------------------------------
# 3. dataconvo helpers (plain + tool-bearing inputs, USE_TOOLS on/off)
# ---------------------------------------------------------------------------

def test_dataconvo_expand_plain_and_tool_bearing_inputs():
    tools = [get_tool("kb_search"), get_tool("web_search")]

    # Plain source + USE_TOOLS=True -> ChatML with valid multi-turn tools
    plain_src = {"question": "How do I configure retries?", "answer": "Set MAX_RETRIES=3."}
    stub1 = _StubClient(
        text_replies=["What about timeouts?"],
        structured_fn=_pattern_aware_plan,
    )
    synth1 = TraceSynthesizer(client=stub1, catalog=tools, seed=1)
    out_cm = dataconvo.expand_conversation(
        entry=plain_src,
        client=stub1,
        round_choices=[1],
        assistant_system_prompt="Be helpful.",
        output_format="chatml",
        use_tools=True,
        synthesizer=synth1,
        offered_tools=tools,
        tool_turn_probability=1.0,
        rng=random.Random(2),
    )
    assert out_cm is not None
    assert "messages" in out_cm and len(out_cm["tools"]) == 2
    assert any(m.get("tool_calls") for m in out_cm["messages"])
    assert check_dataset([out_cm])["invalid_entries"] == 0

    # ShareGPT output from same plain source
    stub1b = _StubClient(
        text_replies=["What about timeouts?"],
        structured_fn=_pattern_aware_plan,
    )
    synth1b = TraceSynthesizer(client=stub1b, catalog=tools, seed=1)
    out_sg = dataconvo.expand_conversation(
        entry=plain_src,
        client=stub1b,
        round_choices=[1],
        assistant_system_prompt="Be helpful.",
        output_format="sharegpt",
        use_tools=True,
        synthesizer=synth1b,
        offered_tools=tools,
        tool_turn_probability=1.0,
        rng=random.Random(2),
    )
    assert out_sg is not None and "conversations" in out_sg and isinstance(out_sg["tools"], str)
    assert check_dataset([out_sg])["invalid_entries"] == 0

    # Tool-bearing DataCall input + USE_TOOLS=True preserves Turn 1 calls & tools
    dc_entry = to_chatml_entry(plan_to_trace(
        "Find retry docs.",
        {
            "steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "retry"}, "result": "3 retries."}]}],
            "final_answer": "Default is 3 retries.",
        },
        tools,
    ))
    stub2 = _StubClient(
        text_replies=["Check web best practices too."],
        structured_fn=_pattern_aware_plan,
    )
    synth2 = TraceSynthesizer(client=stub2, catalog=tools, seed=3)
    out_multi = dataconvo.expand_conversation(
        entry=dc_entry,
        client=stub2,
        round_choices=[1],
        assistant_system_prompt="Be helpful.",
        output_format="chatml",
        use_tools=True,
        synthesizer=synth2,
        offered_tools=[get_tool("calculator")],  # ignored because input already has tools
        tool_turn_probability=1.0,
        rng=random.Random(4),
    )
    assert out_multi is not None
    assert {t["function"]["name"] for t in out_multi["tools"]} == {"kb_search", "web_search"}
    call_ids = [
        tc["id"]
        for m in out_multi["messages"]
        for tc in (m.get("tool_calls") or [])
    ]
    assert len(call_ids) >= 2 and len(set(call_ids)) == len(call_ids)
    assert check_dataset([out_multi])["invalid_entries"] == 0

    # USE_TOOLS=False backwards-compatible in both sharegpt and chatml
    stub3 = _StubClient(text_replies=["Tell me more.", "Sure, here are more details."])
    plain_sg = dataconvo.expand_conversation(
        entry=plain_src,
        client=stub3,
        round_choices=[1],
        assistant_system_prompt="Be helpful.",
        output_format="sharegpt",
        use_tools=False,
        rng=random.Random(5),
    )
    assert "conversations" in plain_sg and "tools" not in plain_sg and len(plain_sg["conversations"]) == 4

    stub4 = _StubClient(text_replies=["Tell me more.", "Sure, here are more details."])
    plain_cm = dataconvo.expand_conversation(
        entry=plain_src,
        client=stub4,
        round_choices=[1],
        assistant_system_prompt="Be helpful.",
        output_format="chatml",
        use_tools=False,
        rng=random.Random(5),
    )
    assert "messages" in plain_cm and "tools" not in plain_cm and len(plain_cm["messages"]) == 4


# ---------------------------------------------------------------------------
# 4. dataconvo.py subprocess E2E with USE_TOOLS=True against mock OpenAI HTTP
# ---------------------------------------------------------------------------

def _make_mock_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            rf = body.get("response_format") or {}
            messages = body.get("messages") or []
            user_prompt = next(
                (str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            if rf.get("type") == "json_schema" or "Available tools:\n" in user_prompt:
                # Pick offered tools cleanly so schema/pattern always matches
                m = re.search(r"Available tools:\n(\[.*)", user_prompt, re.DOTALL)
                offered = []
                if m:
                    try:
                        offered, _ = json.JSONDecoder().raw_decode(m.group(1))
                    except json.JSONDecodeError:
                        offered = []
                t0 = offered[0]["function"] if offered else {"name": "kb_search", "parameters": {"required": ["query"]}}
                t1 = offered[1]["function"] if len(offered) > 1 else t0

                def _args(fn, idx):
                    out = {}
                    props = (fn.get("parameters") or {}).get("properties") or {}
                    for r in (fn.get("parameters") or {}).get("required") or []:
                        spec = props.get(r, {"type": "string"})
                        if spec.get("enum"):
                            out[r] = spec["enum"][0]
                        elif spec.get("type") == "integer":
                            out[r] = 3 + idx
                        elif spec.get("type") == "number":
                            out[r] = 2.0 + idx
                        else:
                            out[r] = f"mock {r} {idx}"
                    return out

                pat_m = re.search(r"Pattern:\s*([^\n.]+)", user_prompt)
                pat = pat_m.group(1).lower() if pat_m else "single"
                if "parallel" in pat:
                    plan = {
                        "steps": [{"thought": "", "calls": [
                            {"name": t0["name"], "arguments": _args(t0, 0), "result": '{"ok": true, "v": 1}'},
                            {"name": t1["name"], "arguments": _args(t1, 1), "result": '{"ok": true, "v": 2}'},
                        ]}],
                        "final_answer": "Combined both tool findings clearly.",
                    }
                elif "multi-hop" in pat:
                    plan = {
                        "steps": [
                            {"thought": "", "calls": [{"name": t0["name"], "arguments": _args(t0, 0), "result": '{"ok": true, "next": "a"}'}]},
                            {"thought": "", "calls": [{"name": t1["name"], "arguments": _args(t1, 2), "result": '{"ok": true, "detail": "b"}'}]},
                        ],
                        "final_answer": "Followed up across both steps.",
                    }
                elif "error recovery" in pat:
                    plan = {
                        "steps": [
                            {"thought": "", "calls": [{"name": t0["name"], "arguments": _args(t0, 0), "result": "Error: FileNotFoundError: missing"}]},
                            {"thought": "", "calls": [{"name": t1["name"], "arguments": _args(t1, 3), "result": '{"ok": true, "recovered": true}'}]},
                        ],
                        "final_answer": "Recovered after the initial miss.",
                    }
                else:
                    plan = {
                        "steps": [{"thought": "", "calls": [{"name": t0["name"], "arguments": _args(t0, 0), "result": '{"ok": true}'}]}],
                        "final_answer": "Here is the answer based on the lookup.",
                    }
                content = json.dumps(plan)
            elif "Your Reply (as the user):" in user_prompt:
                content = "Can you verify that with the latest docs?"
            else:
                content = "Sure, here is a concise follow-up answer."

            resp = json.dumps({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    return Handler


def test_dataconvo_subprocess_e2e_with_use_tools():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    tmpdir = tempfile.mkdtemp(prefix="lmdt_convo_e2e_")
    try:
        import_dir = os.path.join(tmpdir, "import")
        os.makedirs(import_dir)
        with open(os.path.join(import_dir, "src.json"), "w", encoding="utf-8") as f:
            json.dump([
                {"question": "How do I design resilient retries?", "answer": "Use exponential backoff."},
                {"question": "How should I structure checkpoints?", "answer": "Save JSON periodically."},
            ], f)
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "DATASET_NAME": "convo-tools-e2e",
                "OUTPUT_FORMAT": "chatml",
                "USE_TOOLS": True,
                "TOOLSET_MODE": "builtin",
                "MIN_TOOLS": 4,
                "MAX_TOOLS": 6,
                "TOOL_TURN_PROBABILITY": 1.0,
                "INCLUDE_THOUGHT": False,
                "ROUND_WEIGHTS": {"rounds_1": 100, "rounds_2": 0, "rounds_3": 0},
                "LLM_CONCURRENCY": 2,
                "LLM_SETTINGS": {"base_url": f"http://127.0.0.1:{port}/v1", "llm_model": "mock"},
            }, f)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["LLM_PROVIDER"] = "other"
        env["LLM_API_KEY_OTHER"] = "mock-key"
        env["LLM_BASE_URL_OTHER"] = f"http://127.0.0.1:{port}/v1"
        env["LLM_MODEL_NAME"] = "mock"

        proc = subprocess.run(
            [sys.executable, os.path.join(repo_root, "dataconvo.py")],
            cwd=tmpdir, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        assert re.search(r"TOKENS \d+/\d+", proc.stdout)
        stats_line = next((l for l in proc.stdout.splitlines() if l.startswith("TOOL_STATS ")), None)
        assert stats_line is not None, proc.stdout
        stats = parse_tool_stats_line(stats_line)
        assert stats["entries"]["succeeded"] == 2, stats

        assert not os.path.exists(os.path.join(tmpdir, "convo-tools-e2e-checkpoint.json"))
        with open(os.path.join(tmpdir, "convo-tools-e2e.json"), encoding="utf-8") as f:
            out = json.load(f)
        assert len(out) == 2
        assert check_dataset(out)["invalid_entries"] == 0
    finally:
        server.shutdown()
        server.server_close()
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
