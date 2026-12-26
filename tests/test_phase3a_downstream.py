# tests/test_phase3a_downstream.py
"""
Offline unit and subprocess tests for Phase 3A — tool-safe downstream pipeline:
  * chatml_entry_to_sharegpt / sharegpt_entry_to_chatml in schema.py
  * cross-format tool conversions in datacore/io/formats.py
  * tool-aware DatasetFormatter in datacore/io/json_ops.py
  * reformat.py subprocess (ChatML -> ShareGPT succeeds, ChatML -> Alpaca refused)
  * datamix.py build_mixed_row / normalize_mixed_output (tool-bearing + plain mixing)

Run directly:  python tests/test_phase3a_downstream.py
Or via pytest: pytest tests/test_phase3a_downstream.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import datamix  # noqa: E402
from datacore.io.formats import apply_output_format  # noqa: E402
from datacore.io.json_ops import DatasetFormatter  # noqa: E402
from datacore.tools import (  # noqa: E402
    chatml_entry_to_sharegpt,
    check_dataset,
    get_tool,
    plan_to_trace,
    sharegpt_entry_to_chatml,
    to_chatml_entry,
    to_sharegpt_entry,
)


def _parallel_chatml_entry():
    tools = [get_tool("web_search"), get_tool("kb_search")]
    trace = plan_to_trace(
        "Compare our internal retry policy with asyncio best practices.",
        {
            "steps": [{
                "thought": "I will search both external docs and the internal knowledge base.",
                "calls": [
                    {
                        "name": "web_search",
                        "arguments": {"query": "python asyncio retry backoff", "num_results": 3},
                        "result": "[1] Use exponential backoff with jitter.",
                    },
                    {
                        "name": "kb_search",
                        "arguments": {"query": "internal retry policy"},
                        "result": "KB-42: default 3 retries with jitter.",
                    },
                ],
            }],
            "final_answer": "Both recommend exponential backoff with jitter; internal standard is 3 retries.",
        },
        tools,
        metadata={"_tool": "datacall", "_version": "2.0", "_pattern": "parallel"},
    )
    return to_chatml_entry(trace)


# ---------------------------------------------------------------------------
# 1. schema.py cross-format converters
# ---------------------------------------------------------------------------

def test_chatml_sharegpt_roundtrip_preserves_tools_and_thoughts():
    cm = _parallel_chatml_entry()
    sg = chatml_entry_to_sharegpt(cm)

    assert "conversations" in sg and isinstance(sg["tools"], str)
    assert len(json.loads(sg["tools"])) == 2
    assert sg["_pattern"] == "parallel"
    froms = [t["from"] for t in sg["conversations"]]
    # Thought turn + 2 flattened function_call/observation pairs + final gpt
    assert froms.count("function_call") == 2
    assert froms.count("observation") == 2
    for i, f in enumerate(froms):
        if f == "function_call":
            assert froms[i + 1] == "observation"
    assert check_dataset([sg])["invalid_entries"] == 0

    # Roundtrip back to ChatML
    cm2 = sharegpt_entry_to_chatml(sg)
    assert isinstance(cm2["tools"], list) and len(cm2["tools"]) == 2
    assert "_pattern" not in cm2 and cm2["_pattern_original"] == "parallel"
    call_msgs = [m for m in cm2["messages"] if m.get("tool_calls")]
    assert len(call_msgs) == 2
    assert call_msgs[0]["content"] == "I will search both external docs and the internal knowledge base."
    assert call_msgs[1]["content"] is None
    for m in call_msgs:
        for tc in m["tool_calls"]:
            assert isinstance(tc["function"]["arguments"], dict)
    assert check_dataset([cm2])["invalid_entries"] == 0


# ---------------------------------------------------------------------------
# 2. formats.py cross-format apply_output_format
# ---------------------------------------------------------------------------

def test_apply_output_format_cross_converts_tool_entries():
    cm = _parallel_chatml_entry()
    sg_out, suffix = apply_output_format([cm], "sharegpt")
    assert suffix == "sharegpt"
    assert "conversations" in sg_out[0] and isinstance(sg_out[0]["tools"], str)
    assert check_dataset(sg_out)["invalid_entries"] == 0

    cm_out, suffix2 = apply_output_format(sg_out, "chatml")
    assert suffix2 == "chatml"
    assert "messages" in cm_out[0] and isinstance(cm_out[0]["tools"], list)
    assert check_dataset(cm_out)["invalid_entries"] == 0


# ---------------------------------------------------------------------------
# 3. DatasetFormatter (json_ops.py)
# ---------------------------------------------------------------------------

def test_dataset_formatter_tool_aware_and_refuses_lossy_targets():
    cm = _parallel_chatml_entry()
    sg = to_sharegpt_entry(plan_to_trace(
        "Find timeout policy",
        {
            "steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "timeout"}, "result": "120s"}]}],
            "final_answer": "Default timeout is 120 seconds.",
        },
        [get_tool("kb_search")],
    ))

    cm_to_sg = DatasetFormatter("chatml", "sharegpt").reformat_entry(cm)
    assert any(t["from"] == "function_call" for t in cm_to_sg["conversations"])
    assert isinstance(cm_to_sg["tools"], str)

    sg_to_cm = DatasetFormatter("sharegpt", "chatml").reformat_entry(sg)
    assert any(m.get("tool_calls") for m in sg_to_cm["messages"])
    assert isinstance(sg_to_cm["tools"], list)

    for target in ("alpaca", "qa"):
        try:
            DatasetFormatter("chatml", target).reformat_entry(cm)
            raise AssertionError(f"Expected ValueError for chatml -> {target}")
        except ValueError:
            pass
        try:
            DatasetFormatter("sharegpt", target).reformat_entry(sg)
            raise AssertionError(f"Expected ValueError for sharegpt -> {target}")
        except ValueError:
            pass

    # Plain non-tool conversion remains unchanged
    plain = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    plain_sg = DatasetFormatter("chatml", "sharegpt").reformat_entry(plain)
    assert plain_sg["conversations"] == [
        {"from": "human", "value": "Hi"},
        {"from": "gpt", "value": "Hello"},
    ]
    assert "tools" not in plain_sg


# ---------------------------------------------------------------------------
# 4. reformat.py subprocess
# ---------------------------------------------------------------------------

def test_reformat_subprocess_tool_bearing():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmpdir = tempfile.mkdtemp(prefix="lmdt_reformat_")
    try:
        import_dir = os.path.join(tmpdir, "import")
        os.makedirs(import_dir)
        cm = _parallel_chatml_entry()
        with open(os.path.join(import_dir, "in.json"), "w", encoding="utf-8") as f:
            json.dump([cm], f)

        # ChatML -> ShareGPT succeeds and stays valid
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"dataset_name": "out_sg", "target_format": "sharegpt"}, f)
        proc_ok = subprocess.run(
            [sys.executable, os.path.join(repo_root, "reformat.py")],
            cwd=tmpdir, capture_output=True, text=True, timeout=30,
        )
        assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
        with open(os.path.join(tmpdir, "out_sg.json"), encoding="utf-8") as f:
            out_sg = json.load(f)
        assert check_dataset(out_sg)["valid_entries"] == 1

        # ChatML -> Alpaca fails cleanly
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"dataset_name": "out_alp", "target_format": "alpaca"}, f)
        proc_bad = subprocess.run(
            [sys.executable, os.path.join(repo_root, "reformat.py")],
            cwd=tmpdir, capture_output=True, text=True, timeout=30,
        )
        assert proc_bad.returncode != 0
        assert "chatml" in proc_bad.stderr.lower()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. datamix.py build_mixed_row & normalize_mixed_output
# ---------------------------------------------------------------------------

def test_datamix_preserves_tools_and_enforces_uniform_schema():
    # Tool-bearing ChatML where the first assistant message has content=None
    cm = _parallel_chatml_entry()
    cm["messages"][1]["content"] = None

    sg = to_sharegpt_entry(plan_to_trace(
        "Look up the deployment checklist doc.",
        {
            "steps": [{"calls": [{"name": "kb_search", "arguments": {"query": "deploy checklist"}, "result": "Doc #9: run tests first."}]}],
            "final_answer": "Always run the full test suite before deploying.",
        },
        [get_tool("kb_search")],
        metadata={"_pattern": "single"},
    ))
    alp = {
        "instruction": "What is the capital of France?",
        "input": "",
        "output": "The capital of France is Paris.",
    }

    r_cm = datamix.build_mixed_row(cm, "tc_cm", "local:tc_cm.json")
    r_sg = datamix.build_mixed_row(sg, "tc_sg", "local:tc_sg.json")
    r_alp = datamix.build_mixed_row(alp, "plain", "local:plain.json")
    assert r_cm is not None and r_sg is not None and r_alp is not None
    assert r_cm["_pattern"] == "parallel" and "messages" in r_cm and "tools" in r_cm
    assert r_sg["_pattern"] == "single" and "conversations" in r_sg and "tools" in r_sg

    # Mixed ChatML output: tool traces intact + plain row gets uniform tools: []
    out_cm, fmt_cm = datamix.normalize_mixed_output([r_cm, r_sg, r_alp], "chatml")
    assert fmt_cm == "chatml" and len(out_cm) == 3
    assert all("tools" in row and isinstance(row["tools"], list) for row in out_cm)
    assert any(m.get("tool_calls") for m in out_cm[0]["messages"])
    assert any(m.get("tool_calls") for m in out_cm[1]["messages"])
    assert out_cm[2]["tools"] == []

    # Mixed ShareGPT output: flattened + plain row gets uniform tools: "[]"
    out_sg, fmt_sg = datamix.normalize_mixed_output([r_cm, r_sg, r_alp], "sharegpt")
    assert fmt_sg == "sharegpt" and len(out_sg) == 3
    assert all("tools" in row and isinstance(row["tools"], str) for row in out_sg)
    assert out_sg[2]["tools"] == "[]"

    # Refuse lossy targets when tool-bearing rows exist
    for bad_fmt in ("alpaca", "qa"):
        try:
            datamix.normalize_mixed_output([r_cm, r_alp], bad_fmt)
            raise AssertionError(f"Expected ValueError for target '{bad_fmt}'")
        except ValueError:
            pass

    # Pure non-tool mixing into chatml stays backwards-compatible (no tools key injected)
    pure_out, _ = datamix.normalize_mixed_output([r_alp], "chatml")
    assert "tools" not in pure_out[0]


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
