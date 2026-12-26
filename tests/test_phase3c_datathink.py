# tests/test_phase3c_datathink.py
"""
Offline unit and subprocess E2E tests for Phase 3C — DataThink inline
``<think>...</think>`` enrichment and ``USE_TOOLS`` synthesis:
  * extract_query_and_response() on ChatML (multi-turn + tool-bearing)
  * insert_reasoning_into_tool_trace() (ChatML, ShareGPT, no double-wrap)
  * synthesize_thinking_tool_trace() with metrics collection
  * datathink.py subprocess E2E against an in-process mock OpenAI HTTP server
    (Path 1: insert_reasoning on DataCall ChatML; Path 2: regenerate + USE_TOOLS)

Run directly:  python tests/test_phase3c_datathink.py
Or via pytest: pytest tests/test_phase3c_datathink.py
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import datathink  # noqa: E402
from datacore.tools import (  # noqa: E402
    TraceSynthesizer,
    check_dataset,
    get_tool,
    parse_tool_stats_line,
    plan_to_trace,
    to_chatml_entry,
    to_sharegpt_entry,
)


class _StubClient:
    def __init__(self, text_replies=None, structured_replies=None):
        self._text = list(text_replies or [])
        self._struct = list(structured_replies or [])
        self.text_calls = []
        self.struct_calls = []

    def call(self, **kwargs):
        self.text_calls.append(kwargs)
        return self._text.pop(0) if self._text else "Reasoning step."

    def call_structured(self, **kwargs):
        self.struct_calls.append(kwargs)
        return self._struct.pop(0)


# ---------------------------------------------------------------------------
# 1. extract_query_and_response on ChatML
# ---------------------------------------------------------------------------

def test_extract_query_and_response_chatml():
    mt_entry = {
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
    }
    assert datathink.extract_query_and_response(mt_entry, "chatml") == ("Q1", "A1")

    tools = [get_tool("kb_search")]
    tb = to_chatml_entry(plan_to_trace(
        "What is the retry limit?",
        {"steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "retry"}, "result": "3"}]}],
         "final_answer": "The retry limit is 3."},
        tools,
    ))
    assert datathink.extract_query_and_response(tb, "chatml") == (
        "What is the retry limit?",
        "The retry limit is 3.",
    )


# ---------------------------------------------------------------------------
# 2. insert_reasoning_into_tool_trace
# ---------------------------------------------------------------------------

def test_insert_reasoning_into_tool_trace_chatml_sharegpt_and_idempotence():
    tools = [get_tool("kb_search"), get_tool("get_document")]
    trace = plan_to_trace(
        "Look up timeout docs.",
        {
            "steps": [{
                "calls": [{
                    "name": "kb_search",
                    "arguments": {"query": "timeout policy"},
                    "result": "KB-12: default read timeout is 120s.",
                }]
            }],
            "final_answer": "Our default read timeout is 120 seconds.",
        },
        tools,
        metadata={"_pattern": "single"},
    )
    cm = to_chatml_entry(trace)
    sg = to_sharegpt_entry(trace)

    # ChatML input -> ChatML output
    stub1 = _StubClient(text_replies=[
        "<think>I should query the KB for timeout policy.</think>",  # test tag stripping
        "The KB returned 120s, so I can answer directly.",
    ])
    out_cm = datathink.insert_reasoning_into_tool_trace(
        stub1, cm, level="low", temperature=0.5, output_format="chatml"
    )
    assert out_cm["_tool"] == "datathink"
    assert out_cm["_thinking_injected"] is True
    assert out_cm["_pattern"] == "single"
    assert len(out_cm["tools"]) == 2

    call_msg = out_cm["messages"][1]
    assert call_msg["content"].startswith("<think>\n")
    assert call_msg["content"].endswith("\n</think>")
    assert "<think><think>" not in call_msg["content"]
    assert isinstance(call_msg["tool_calls"][0]["function"]["arguments"], dict)

    final_msg = out_cm["messages"][-1]
    assert final_msg["content"].startswith("<think>\n")
    assert final_msg["content"].endswith("Our default read timeout is 120 seconds.")
    assert check_dataset([out_cm])["invalid_entries"] == 0

    # Idempotence: running again does not double-wrap or call LLM again
    stub_noop = _StubClient()
    out_again = datathink.insert_reasoning_into_tool_trace(
        stub_noop, out_cm, level="low", temperature=0.5, output_format="chatml"
    )
    assert len(stub_noop.text_calls) == 0
    assert out_again["messages"][1]["content"] == call_msg["content"]
    assert out_again["messages"][-1]["content"] == final_msg["content"]

    # ShareGPT input -> ShareGPT output
    stub2 = _StubClient(text_replies=["Check KB first.", "Synthesize 120s result."])
    out_sg = datathink.insert_reasoning_into_tool_trace(
        stub2, sg, level="low", temperature=0.5, output_format="sharegpt"
    )
    assert "conversations" in out_sg and isinstance(out_sg["tools"], str)
    assert any(t["from"] == "gpt" and "<think>" in t["value"] for t in out_sg["conversations"])
    assert check_dataset([out_sg])["invalid_entries"] == 0


# ---------------------------------------------------------------------------
# 3. synthesize_thinking_tool_trace
# ---------------------------------------------------------------------------

def test_synthesize_thinking_tool_trace_with_metrics():
    tools = [get_tool("calculator"), get_tool("kb_search")]
    stub = _StubClient(
        structured_replies=[{
            "steps": [{"calls": [{"name": "calculator", "arguments": {"expression": "12 * 8"}, "result": "96"}]}],
            "final_answer": "12 times 8 equals 96.",
        }],
        text_replies=["Use calculator for exact arithmetic.", "Report 96 directly."],
    )
    synth = TraceSynthesizer(client=stub, catalog=tools, include_assistant_thought=False, seed=1)
    out = datathink.synthesize_thinking_tool_trace(
        client=stub,
        synthesizer=synth,
        query="What is 12 times 8?",
        original_answer="",
        offered_tools=tools,
        think_mode="generate_new",
        level="low",
        thinking_temp=0.4,
        pattern_mode="single",
        output_format="chatml",
    )
    assert out is not None
    assert out["_thinking_injected"] is True
    assert out["messages"][1]["content"].startswith("<think>\n")
    assert out["messages"][-1]["content"].startswith("<think>\n")
    assert check_dataset([out])["invalid_entries"] == 0
    assert synth.metrics.to_dict()["entries"]["succeeded"] == 1


# ---------------------------------------------------------------------------
# 4. datathink.py subprocess E2E against local mock OpenAI HTTP server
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
                m = re.search(r"Available tools:\n(\[.*)", user_prompt, re.DOTALL)
                offered = []
                if m:
                    try:
                        offered, _ = json.JSONDecoder().raw_decode(m.group(1))
                    except json.JSONDecodeError:
                        offered = []
                fn = offered[0]["function"] if offered else {"name": "kb_search", "parameters": {"required": ["query"]}}
                args = {}
                props = (fn.get("parameters") or {}).get("properties") or {}
                for r in (fn.get("parameters") or {}).get("required") or []:
                    spec = props.get(r, {"type": "string"})
                    if spec.get("enum"):
                        args[r] = spec["enum"][0]
                    elif spec.get("type") == "integer":
                        args[r] = 3
                    elif spec.get("type") == "number":
                        args[r] = 2.5
                    else:
                        args[r] = f"mock {r}"
                content = json.dumps({
                    "steps": [{"thought": "", "calls": [{"name": fn["name"], "arguments": args, "result": '{"ok": true, "val": 42}'}]}],
                    "final_answer": "The lookup returned value 42.",
                })
            elif "Planned tool calls:" in user_prompt:
                content = "This tool directly answers the query while unrelated distractors are ignored."
            elif "Final response:" in user_prompt:
                content = "The tool result confirms the key fact needed to formulate the final answer."
            else:
                content = "Concise reasoning."

            resp = json.dumps({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    return Handler


def test_datathink_subprocess_e2e_enrich_and_synthesize():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    tmpdir = tempfile.mkdtemp(prefix="lmdt_think_e2e_")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["LLM_PROVIDER"] = "other"
    env["LLM_API_KEY_OTHER"] = "mock-key"
    env["LLM_BASE_URL_OTHER"] = f"http://127.0.0.1:{port}/v1"
    env["LLM_MODEL_NAME"] = "mock"

    try:
        # Path 1: insert_reasoning on existing tool-bearing DataCall ChatML file
        job1 = os.path.join(tmpdir, "job1")
        os.makedirs(os.path.join(job1, "import"))
        tools = [get_tool("kb_search"), get_tool("calculator")]
        dc_entry = to_chatml_entry(plan_to_trace(
            "What is our timeout policy?",
            {"steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "timeout"}, "result": "120s default"}]}],
             "final_answer": "The default timeout is 120 seconds."},
            tools,
            metadata={"_pattern": "single"},
        ))
        with open(os.path.join(job1, "import", "in.json"), "w", encoding="utf-8") as f:
            json.dump([dc_entry], f)
        with open(os.path.join(job1, "config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "DATASET_NAME": "think-enrich",
                "THINK_MODE": "insert_reasoning",
                "REASONING_LEVEL": "low",
                "OUTPUT_FORMAT": "chatml",
                "USE_TOOLS": False,
                "LLM_CONCURRENCY": 1,
                "LLM_SETTINGS": {"base_url": f"http://127.0.0.1:{port}/v1", "llm_model": "mock"},
            }, f)

        p1 = subprocess.run(
            [sys.executable, os.path.join(repo_root, "datathink.py")],
            cwd=job1, env=env, capture_output=True, text=True, timeout=60,
        )
        assert p1.returncode == 0, p1.stdout + "\n" + p1.stderr
        with open(os.path.join(job1, "think-enrich.json"), encoding="utf-8") as f:
            out1 = json.load(f)
        assert len(out1) == 1
        assert out1[0]["messages"][1]["content"].startswith("<think>\n")
        assert out1[0]["messages"][-1]["content"].startswith("<think>\n")
        assert check_dataset(out1)["invalid_entries"] == 0

        # Path 2: regenerate + USE_TOOLS=True on flat Q&A
        job2 = os.path.join(tmpdir, "job2")
        os.makedirs(os.path.join(job2, "import"))
        with open(os.path.join(job2, "import", "qa.json"), "w", encoding="utf-8") as f:
            json.dump([{"question": "Look up value X.", "answer": "Old answer."}], f)
        with open(os.path.join(job2, "config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "DATASET_NAME": "think-tools",
                "THINK_MODE": "regenerate",
                "REASONING_LEVEL": "low",
                "OUTPUT_FORMAT": "chatml",
                "USE_TOOLS": True,
                "TOOLSET_MODE": "builtin",
                "PATTERN_MODE": "single",
                "MIN_TOOLS": 4,
                "MAX_TOOLS": 6,
                "LLM_CONCURRENCY": 1,
                "LLM_SETTINGS": {"base_url": f"http://127.0.0.1:{port}/v1", "llm_model": "mock"},
            }, f)

        p2 = subprocess.run(
            [sys.executable, os.path.join(repo_root, "datathink.py")],
            cwd=job2, env=env, capture_output=True, text=True, timeout=60,
        )
        assert p2.returncode == 0, p2.stdout + "\n" + p2.stderr
        assert re.search(r"TOKENS \d+/\d+", p2.stdout)
        stats_line = next((l for l in p2.stdout.splitlines() if l.startswith("TOOL_STATS ")), None)
        assert stats_line is not None, p2.stdout
        assert parse_tool_stats_line(stats_line)["entries"]["succeeded"] == 1
        with open(os.path.join(job2, "think-tools.json"), encoding="utf-8") as f:
            out2 = json.load(f)
        assert len(out2) == 1
        assert out2[0]["messages"][1]["content"].startswith("<think>\n")
        assert out2[0]["messages"][-1]["content"].startswith("<think>\n")
        assert check_dataset(out2)["invalid_entries"] == 0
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
