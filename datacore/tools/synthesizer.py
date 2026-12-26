# datacore/tools/synthesizer.py
"""
LLM-driven tool-calling trace synthesizer (Phase 2).

Builds validated ``Trace`` objects on top of ``datacore.tools.schema`` and
``datacore.tools.registry``, supporting:

  * 5 interaction patterns: ``single``, ``parallel``, ``multi_hop``,
    ``error_recovery``, and ``no_tool``.
  * Realistic tool selection with unused distractor tools so fine-tuned models
    learn *which* tool to call (and when not to call any tool).
  * Validation-in-the-loop retries: structural errors from ``validate_trace()``
    and pattern mismatches from ``check_pattern_conformance()`` are fed back
    to the model on the next attempt.
  * Dynamic domain toolset synthesis via ``synthesize_toolset()``.
  * Thread-safe concurrent batch generation via ``run_concurrent()``.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from datacore.io.json_ops import save_json
from datacore.llm.client import LLMClient, NO_THINK_EXTRA_BODY, run_concurrent
from datacore.tools.metrics import ToolMetrics, is_simulated_error_result
from datacore.tools.registry import list_tools, load_toolset
from datacore.tools.schema import ToolDefinition, Trace, validate_trace


PATTERNS: Tuple[str, ...] = (
    "single",
    "parallel",
    "multi_hop",
    "error_recovery",
    "no_tool",
)

DEFAULT_PATTERN_WEIGHTS: Dict[str, float] = {
    "single": 0.25,
    "parallel": 0.25,
    "multi_hop": 0.25,
    "error_recovery": 0.15,
    "no_tool": 0.10,
}

# Designed multi-hop pairings from docs/tool-calling-design.md.
HOP_PAIRINGS: Dict[str, List[str]] = {
    "web_search": ["fetch_url"],
    "fetch_url": ["web_search"],
    "kb_search": ["get_document"],
    "get_document": ["kb_search"],
    "search_files": ["read_file", "edit_file"],
    "read_file": ["search_files", "edit_file"],
    "edit_file": ["search_files", "read_file"],
    "query_database": ["calculator", "execute_python"],
    "start_process": ["sleep", "check_process"],
    "check_process": ["start_process", "sleep"],
    "sleep": ["start_process", "check_process"],
}

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "could", "should", "would", "will", "into", "about",
    "your", "our", "their", "them", "they", "you", "there", "here", "does",
}

_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# Meta-leakage patterns that should never appear in assistant outputs or thoughts.
_META_LEAK_RE = re.compile(
    r"(?:"
    r"\b(?:according\s+to|based\s+on|as\s+stated\s+in|from|per|in)\s+the\s+reference\s+answer\b"
    r"|\bthe\s+reference\s+answer\s+(?:says|states|mentions|indicates|provides|shows)\b"
    r"|\bprovided\s+reference\s+answer\b"
    r"|\b(?:simulated|fake|mock|placeholder)\s+tool\s+(?:output|result|response)s?\b"
    r"|\bas\s+an\s+ai\s+generating\s+a\s+(?:trace|dataset)\b"
    r")",
    re.IGNORECASE,
)


_TRACE_PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "description": "Ordered assistant tool-call steps. Empty list for no_tool.",
            "items": {
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "description": "Optional brief assistant text before calling tools.",
                    },
                    "calls": {
                        "type": "array",
                        "description": "Tool calls issued together in this turn (>1 means parallel).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "arguments": {"type": "object"},
                                "result": {
                                    "type": "string",
                                    "description": "Realistic simulated tool output.",
                                },
                            },
                            "required": ["name", "arguments", "result"],
                        },
                    },
                },
                "required": ["calls"],
            },
        },
        "final_answer": {
            "type": "string",
            "description": "Final assistant response answering the user.",
        },
    },
    "required": ["steps", "final_answer"],
}


_TOOLSET_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "tools": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "domain": {"type": "string"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "parameters": {"type": "object"},
                },
                "required": ["name", "description", "parameters"],
            },
        }
    },
    "required": ["tools"],
}


_PATTERN_INSTRUCTIONS: Dict[str, str] = {
    "single": (
        "Pattern: SINGLE tool call.\n"
        "- Emit EXACTLY 1 step containing EXACTLY 1 tool call.\n"
        "- Make the simulated tool result realistic and slightly imperfect/verbose "
        "(like a real API or CLI output), then synthesize a grounded final_answer."
    ),
    "parallel": (
        "Pattern: PARALLEL tool calls.\n"
        "- Emit 1 primary step containing 2 or more independent tool calls fired together "
        "in the same assistant turn (you may optionally include a second step if needed).\n"
        "- Each call should gather a distinct piece of information that combines into final_answer."
    ),
    "multi_hop": (
        "Pattern: MULTI-HOP sequential tool calls.\n"
        "- Emit at least 2 sequential steps where step 2+ uses information returned by an "
        "earlier step's result (e.g. searching to find an id/url/path, then fetching/reading it, "
        "or querying data then computing on it).\n"
        "- Keep arguments coherent across hops (exact ids, URLs, paths, or numbers from prior results)."
    ),
    "error_recovery": (
        "Pattern: ERROR RECOVERY.\n"
        "- Emit at least 2 sequential steps.\n"
        "- In step 1, at least one tool call MUST return a realistic error, empty result, "
        "not-found message, permission error, or invalid query/syntax error.\n"
        "- In step 2 (or later), recover by adjusting arguments, trying a fallback tool, or "
        "refining the query to succeed, then give an honest, grounded final_answer."
    ),
    "no_tool": (
        "Pattern: NO TOOL.\n"
        "- This request should be answered directly without calling any tools.\n"
        "- Return `steps: []` and provide a complete, helpful `final_answer`."
    ),
}


# ---------------------------------------------------------------------------
# Tool selection & plan conversion helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
    return {t for t in tokens if len(t) > 2 and t not in _STOP_WORDS}


def select_tools_for_prompt(
    prompt: str,
    catalog: List[ToolDefinition],
    pattern: str = "single",
    min_tools: int = 4,
    max_tools: int = 8,
    rng: Optional[random.Random] = None,
    usage_counts: Optional[Dict[str, int]] = None,
) -> List[ToolDefinition]:
    """Select relevant tools (plus hop partners and unused distractors) for a prompt.

    Distractors mirror real agent environments where 10-25 tools are declared in
    context while only 1-3 are relevant, preventing models from over-calling.
    When *usage_counts* is supplied, already-overused tools receive a bounded
    penalty so the whole catalog achieves balanced representation.
    """
    if not catalog:
        return []

    local_rng = rng or random.Random()
    lo = max(1, min(min_tools, len(catalog)))
    hi = max(lo, min(max_tools, len(catalog)))
    target_count = local_rng.randint(lo, hi)

    prompt_tokens = _tokenize(prompt)
    by_name = {t.name: t for t in catalog}
    max_used = max(usage_counts.values(), default=0) if usage_counts else 0

    scored: List[Tuple[float, ToolDefinition]] = []
    for tool in catalog:
        tool_text = " ".join([
            tool.name.replace("_", " "),
            tool.description,
            tool.domain,
            " ".join(tool.tags),
        ])
        tool_tokens = _tokenize(tool_text)
        overlap = len(prompt_tokens & tool_tokens)
        # Small random jitter breaks ties without overriding genuine matches.
        score = overlap + local_rng.uniform(0.0, 0.25)
        if usage_counts is not None:
            # Bounded penalty (<= 0.5) breaks ties/weak matches toward underused
            # tools without overriding a genuine lexical match (+1.0).
            score -= 0.5 * (usage_counts.get(tool.name, 0) / (max_used + 1))
        scored.append((score, tool))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    selected_names: List[str] = []
    selected_set: set[str] = set()

    def _add(name: str) -> None:
        if name in by_name and name not in selected_set and len(selected_names) < target_count:
            selected_names.append(name)
            selected_set.add(name)

    # Seed with the top 1-3 relevant tools.
    seed_count = 3 if pattern == "parallel" else 2
    for _, tool in scored[:seed_count]:
        _add(tool.name)

    # For multi-step patterns, pull in designed hop partners when available.
    if pattern in ("multi_hop", "error_recovery"):
        for name in list(selected_names):
            for partner in HOP_PAIRINGS.get(name, []):
                if partner in by_name:
                    _add(partner)
                    if len(selected_names) >= target_count:
                        break
            if len(selected_names) >= target_count:
                break

    # Fill remaining slots with distractors from the rest of the catalog.
    remaining = [t.name for t in catalog if t.name not in selected_set]
    if usage_counts is not None:
        remaining.sort(key=lambda name: usage_counts.get(name, 0) + local_rng.uniform(0.0, 1.5))
    else:
        local_rng.shuffle(remaining)
    for name in remaining:
        if len(selected_names) >= target_count:
            break
        _add(name)

    selected = [by_name[name] for name in selected_names]
    local_rng.shuffle(selected)
    return selected


_ID_ARG_KEYS = frozenset({"doc_id", "job_id", "url", "path", "id", "file"})
_ID_ARG_VALUE_RE = re.compile(
    r"(?:https?://\S+|\b(?:doc|kb|job|cron|del|chg|rel|proj)[-_][a-z0-9_-]{2,}\b)",
    re.IGNORECASE,
)


def _next_call_counter(messages: List[Dict[str, Any]]) -> int:
    """Return a safe starting counter so new tool_call IDs stay globally unique."""
    max_num = 0
    total_calls = 0
    for msg in messages or []:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                total_calls += 1
                if isinstance(tc, dict):
                    cid = str(tc.get("id") or "")
                    m = re.match(r"^call_(\d+)$", cid)
                    if m:
                        max_num = max(max_num, int(m.group(1)))
    return max(max_num, total_calls)


def plan_to_trace(
    user_prompt: str,
    plan: Dict[str, Any],
    tools: List[ToolDefinition],
    system_prompt: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    call_id_offset: int = 0,
) -> Trace:
    """Convert an LLM-generated trace plan dict into a canonical ``Trace``."""
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    call_counter = max(0, int(call_id_offset))
    raw_steps = plan.get("steps") or []
    for step in raw_steps:
        if not isinstance(step, dict):
            continue
        raw_calls = step.get("calls") or []
        if not raw_calls:
            continue

        tool_calls: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []
        for call in raw_calls:
            if not isinstance(call, dict):
                continue
            call_counter += 1
            cid = f"call_{call_counter}"
            name = call.get("name", "")
            raw_args = call.get("arguments")
            if raw_args is None:
                args: Any = {}
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else raw_args
                except json.JSONDecodeError:
                    args = raw_args
            else:
                args = raw_args

            raw_result = call.get("result", "")
            if isinstance(raw_result, (dict, list)):
                result_str = json.dumps(raw_result, ensure_ascii=False)
            else:
                result_str = str(raw_result)

            tool_calls.append({"id": cid, "name": name, "arguments": args})
            tool_results.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": name,
                "content": result_str,
            })

        if tool_calls:
            messages.append({
                "role": "assistant",
                "content": (step.get("thought") or "").strip(),
                "tool_calls": tool_calls,
            })
            messages.extend(tool_results)

    final_answer = (plan.get("final_answer") or "").strip()
    if final_answer:
        messages.append({"role": "assistant", "content": final_answer})

    return Trace(messages=messages, tools=list(tools), metadata=dict(metadata or {}))


def check_pattern_conformance(trace: Trace, pattern: str) -> List[str]:
    """Verify that a ``Trace`` matches the requested interaction pattern."""
    errors: List[str] = []
    call_groups = [
        msg["tool_calls"]
        for msg in trace.messages
        if msg.get("role") == "assistant" and msg.get("tool_calls")
    ]

    if not trace.messages:
        errors.append("trace has no messages")
        return errors

    last = trace.messages[-1]
    if last.get("role") != "assistant" or not (last.get("content") or "").strip():
        errors.append("final assistant message must be non-empty text")

    if pattern == "no_tool":
        if call_groups:
            errors.append(f"pattern 'no_tool' forbids tool calls, got {len(call_groups)} step(s)")
    elif pattern == "single":
        if len(call_groups) != 1 or len(call_groups[0]) != 1:
            errors.append(
                f"pattern 'single' requires exactly 1 step with 1 call, "
                f"got {len(call_groups)} step(s) with {[len(g) for g in call_groups]} call(s)"
            )
    elif pattern == "parallel":
        if not any(len(g) >= 2 for g in call_groups):
            errors.append(
                f"pattern 'parallel' requires at least one step with >= 2 calls, "
                f"got {[len(g) for g in call_groups]}"
            )
    elif pattern in ("multi_hop", "error_recovery"):
        if len(call_groups) < 2:
            errors.append(
                f"pattern '{pattern}' requires at least 2 sequential tool-call steps, "
                f"got {len(call_groups)}"
            )
        elif pattern == "error_recovery":
            result_by_id = {
                m.get("tool_call_id"): str(m.get("content") or "")
                for m in trace.messages
                if m.get("role") == "tool"
            }
            step1_ids = [c.get("id") for c in call_groups[0]]
            if not any(is_simulated_error_result(result_by_id.get(cid, "")) for cid in step1_ids):
                errors.append(
                    "pattern 'error_recovery' requires at least one step-1 tool result "
                    "to signal an error, empty result, or failure"
                )
            later_ids = [c.get("id") for group in call_groups[1:] for c in group]
            if not any(not is_simulated_error_result(result_by_id.get(cid, "")) for cid in later_ids):
                errors.append(
                    "pattern 'error_recovery' requires a subsequent step to recover "
                    "with a non-error tool result"
                )
    else:
        errors.append(f"unknown pattern '{pattern}'")

    return errors


def _normalize_ws_lower(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def check_trace_quality(
    trace: Trace,
    reference_answer: Optional[str] = None,
    prior_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Check semantic trace quality guards beyond schema/pattern structure.

    Flags:
      * duplicate ``(name, arguments)`` calls inside the same parallel turn
      * causal forward references (parallel call referencing an ID/URL/path that
        only appears in another call's result from the same turn)
      * tool observations that verbatim-echo the final assistant answer
      * meta-leakage phrases (e.g. "according to the reference answer")
    """
    del reference_answer  # reserved for future grounding checks
    errors: List[str] = []
    if not trace.messages:
        return errors

    result_by_id: Dict[str, str] = {
        str(m.get("tool_call_id")): str(m.get("content") or "").lower()
        for m in trace.messages
        if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id") is not None
    }
    known_parts: List[str] = []
    for pm in prior_messages or []:
        if isinstance(pm, dict) and pm.get("content"):
            known_parts.append(str(pm.get("content")).lower())
    known_text = "\n".join(known_parts)

    # 1. Duplicate calls, causal forward refs, and anti-leak on thoughts
    for idx, msg in enumerate(trace.messages):
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            calls = msg["tool_calls"]
            seen_calls: set[Tuple[str, str]] = set()
            for call in calls:
                name = str(call.get("name") or "")
                args = call.get("arguments")
                try:
                    args_key = json.dumps(args, sort_keys=True, ensure_ascii=False)
                except (TypeError, ValueError):
                    args_key = str(args)
                sig = (name, args_key)
                if sig in seen_calls:
                    errors.append(
                        f"msg[{idx}]: duplicate parallel tool call '{name}' with identical arguments"
                    )
                else:
                    seen_calls.add(sig)

            # Causal forward-reference check inside parallel turns
            if len(calls) >= 2:
                for j, call_j in enumerate(calls):
                    args_j = call_j.get("arguments")
                    if not isinstance(args_j, dict):
                        continue
                    other_results = [
                        result_by_id.get(str(call_i.get("id")), "")
                        for i, call_i in enumerate(calls)
                        if i != j
                    ]
                    if not any(other_results):
                        continue
                    for k, v in args_j.items():
                        if not isinstance(v, str):
                            continue
                        val = v.strip()
                        if len(val) < 6:
                            continue
                        if k not in _ID_ARG_KEYS and not _ID_ARG_VALUE_RE.search(val):
                            continue
                        low_val = val.lower()
                        if low_val in known_text:
                            continue
                        if any(low_val in ores for ores in other_results if ores):
                            errors.append(
                                f"msg[{idx}]: parallel call '{call_j.get('name')}' references "
                                f"'{val}' that only appears in another call's result from the "
                                "same turn (must be sequential multi_hop)"
                            )
                            break

            # Anti-leak check on non-empty assistant thoughts
            thought = str(msg.get("content") or "")
            if thought and _META_LEAK_RE.search(thought):
                errors.append(
                    f"msg[{idx}]: assistant thought leaks meta-instructions or reference text"
                )
        elif role in ("system", "user", "tool"):
            content = str(msg.get("content") or "")
            if content:
                known_text = f"{known_text}\n{content.lower()}" if known_text else content.lower()

    last = trace.messages[-1]
    if last.get("role") == "assistant" and not last.get("tool_calls"):
        final_text = str(last.get("content") or "")
        # 3. Anti-leak check on final answer
        if final_text and _META_LEAK_RE.search(final_text):
            errors.append(
                "final_answer leaks meta-instructions or reference text "
                "(e.g. 'according to the reference answer' or 'simulated tool output')"
            )

        # 2. Anti-echo check: tool output verbatim-copying final_answer
        norm_final = _normalize_ws_lower(final_text)
        if len(norm_final) >= 40:
            for idx, msg in enumerate(trace.messages):
                if msg.get("role") != "tool":
                    continue
                norm_res = _normalize_ws_lower(str(msg.get("content") or ""))
                if not norm_res:
                    continue
                if norm_res == norm_final or (
                    len(norm_res) >= 40
                    and norm_final in norm_res
                    and (len(norm_final) / len(norm_res)) >= 0.85
                ):
                    errors.append(
                        f"msg[{idx}]: simulated tool result verbatim echoes final_answer"
                    )
                    break

    return errors


def _validate_trace_safe(trace: Trace) -> List[str]:
    """Guard against non-dict arguments before calling validate_trace()."""
    errors: List[str] = []
    for idx, msg in enumerate(trace.messages):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                if not isinstance(call.get("arguments"), dict):
                    errors.append(
                        f"msg[{idx}]: tool_call '{call.get('name')}' arguments must be a JSON object"
                    )
    if errors:
        return errors
    _, struct_errors = validate_trace(trace)
    return struct_errors


# ---------------------------------------------------------------------------
# Dynamic toolset synthesis
# ---------------------------------------------------------------------------

def synthesize_toolset(
    client: LLMClient,
    topics_or_samples: List[str],
    count: int = 8,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    disable_thinking: bool = False,
) -> List[ToolDefinition]:
    """Invent a cohesive domain-specific toolset tailored to topics or sample rows."""
    cleaned_topics = [str(t).strip() for t in topics_or_samples if str(t).strip()]
    if not cleaned_topics:
        return []

    sample_block = "\n".join(f"- {t[:240]}" for t in cleaned_topics[:25])
    prompt = (
        f"Design exactly {count} cohesive, realistic agent tools tailored to this domain/corpus.\n"
        "Aim for a balanced mix of read/retrieve, compute/analysis, and action/grounding archetypes "
        "that could naturally support single, parallel, and multi-hop calls.\n"
        "Rules:\n"
        "- Tool names MUST be unique lowercase snake_case.\n"
        "- Every tool's `parameters` MUST be a valid JSON Schema object with "
        "`type: \"object\"`, `properties`, and `required` (list of property names).\n\n"
        f"Topics / representative samples:\n{sample_block}"
    )

    extra_body = NO_THINK_EXTRA_BODY if disable_thinking else None
    raw = client.call_structured(
        prompt=prompt,
        schema=_TOOLSET_SCHEMA,
        schema_name="toolset_definition",
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )

    seen: set[str] = set()
    tools: List[ToolDefinition] = []
    for entry in raw.get("tools") or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip().lower()
        desc = str(entry.get("description") or "").strip()
        params = entry.get("parameters")
        if not name or not _SNAKE_CASE_RE.match(name) or name in seen:
            continue
        if not desc:
            continue
        if not isinstance(params, dict) or params.get("type") != "object":
            continue
        if not isinstance(params.get("properties"), dict):
            continue
        seen.add(name)
        tools.append(ToolDefinition.from_dict(name, entry))
    return tools


def resolve_catalog(
    mode: str,
    import_path: str = "import",
    custom_tools_file: str = "",
    client: Optional[LLMClient] = None,
    sample_prompts: Optional[List[str]] = None,
    synthesize_count: int = 8,
    disable_thinking: bool = False,
    output_path: str = ".",
    dataset_name: str = "toolcall-dataset",
) -> List[ToolDefinition]:
    """Load or synthesize the tool catalog according to *mode*."""
    mode = (mode or "builtin").strip().lower()
    if mode == "builtin":
        return list_tools()

    if mode == "custom":
        if not custom_tools_file:
            raise ValueError("TOOLSET_MODE='custom' requires CUSTOM_TOOLS_FILE to be set.")
        tools_path = (
            custom_tools_file
            if os.path.isabs(custom_tools_file)
            else os.path.join(import_path, custom_tools_file)
        )
        if not os.path.exists(tools_path):
            raise FileNotFoundError(f"Custom tools file not found: {tools_path}")
        return load_toolset(tools_path)

    if mode == "synthesize":
        if client is None:
            raise ValueError("TOOLSET_MODE='synthesize' requires an LLMClient instance.")
        tools = synthesize_toolset(
            client=client,
            topics_or_samples=sample_prompts or [],
            count=synthesize_count,
            disable_thinking=disable_thinking,
        )
        if not tools:
            raise ValueError("Failed to synthesize any valid tool definitions.")
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            out_dict = {
                t.name: {
                    "description": t.description,
                    "domain": t.domain,
                    "tags": t.tags,
                    "parameters": t.parameters,
                }
                for t in tools
            }
            save_json(out_dict, os.path.join(output_path, f"{dataset_name}-tools.json"))
        return tools

    raise ValueError(f"Unknown TOOLSET_MODE '{mode}'. Expected 'builtin', 'custom', or 'synthesize'.")


def _format_prior_history(prior_messages: List[Dict[str, Any]]) -> str:
    """Format prior conversation turns concisely for multi-turn tool synthesis."""
    lines: List[str] = []
    for msg in prior_messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role == "assistant" and msg.get("tool_calls"):
            thought = (msg.get("content") or "").strip()
            call_names = ", ".join(
                f"{tc.get('name')}({json.dumps(tc.get('arguments', {}), ensure_ascii=False)[:120]})"
                for tc in msg["tool_calls"]
                if isinstance(tc, dict)
            )
            prefix = f"Assistant: {thought} " if thought else "Assistant: "
            lines.append(f"{prefix}[called: {call_names}]")
        elif role == "tool":
            snippet = str(msg.get("content") or "").replace("\n", " ")[:240]
            lines.append(f"Tool[{msg.get('name', '')}]: {snippet}")
        elif role == "user":
            lines.append(f"User: {msg.get('content', '')}")
        elif role == "assistant":
            lines.append(f"Assistant: {msg.get('content', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# TraceSynthesizer
# ---------------------------------------------------------------------------

class TraceSynthesizer:
    """Synthesize validated tool-calling traces using an ``LLMClient``."""

    def __init__(
        self,
        client: LLMClient,
        catalog: Optional[List[ToolDefinition]] = None,
        pattern_weights: Optional[Dict[str, float]] = None,
        min_tools: int = 4,
        max_tools: int = 8,
        include_assistant_thought: bool = False,
        max_attempts: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        disable_thinking: bool = False,
        seed: Optional[int] = None,
        metrics: Optional[ToolMetrics] = None,
    ):
        self.client = client
        self.catalog = list(catalog) if catalog is not None else list_tools()
        self.pattern_weights = dict(pattern_weights or DEFAULT_PATTERN_WEIGHTS)
        self.min_tools = min_tools
        self.max_tools = max_tools
        self.include_assistant_thought = include_assistant_thought
        self.max_attempts = max(1, int(max_attempts))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self._rng = random.Random(seed)
        self.metrics = metrics if metrics is not None else ToolMetrics(self.catalog)
        self._usage_lock = threading.Lock()
        self._tool_usage_counts: Dict[str, int] = {}

    def _choose_pattern(self) -> str:
        names = [p for p in PATTERNS if self.pattern_weights.get(p, 0.0) > 0]
        if not names:
            return "single"
        weights = [float(self.pattern_weights[p]) for p in names]
        return self._rng.choices(names, weights=weights, k=1)[0]

    def _build_prompt(
        self,
        user_prompt: str,
        offered_tools: List[ToolDefinition],
        pattern: str,
        reference_answer: Optional[str] = None,
        feedback_errors: Optional[List[str]] = None,
    ) -> str:
        tools_json = json.dumps(
            [t.to_openai_schema() for t in offered_tools],
            indent=2,
            ensure_ascii=False,
        )
        thought_rule = (
            "Include a concise 1-sentence `thought` in each step explaining why you are calling those tools."
            if self.include_assistant_thought
            else "Leave `thought` empty (\"\") on tool-call steps."
        )
        parts = [
            "You are generating a high-quality, realistic tool-calling trace for training an AI agent.",
            f"User request:\n{user_prompt}",
            _PATTERN_INSTRUCTIONS[pattern],
            "Rules:",
            "- Only call tools listed under Available tools below.",
            "- Every argument must satisfy its tool's JSON Schema (required fields and exact types).",
            "- Do NOT call irrelevant distractor tools just because they are available.",
            "- Make simulated tool results realistic (include plausible IDs, timestamps, snippets, or JSON fields).",
            f"- {thought_rule}",
            "- End with a clear, complete `final_answer` grounded in the tool results.",
            f"Available tools:\n{tools_json}",
        ]
        if reference_answer:
            parts.append(
                "Reference answer (keep the final_answer factually consistent with this, "
                f"without mentioning that a reference was provided):\n{reference_answer}"
            )
        if feedback_errors:
            bullet_errors = "\n".join(f"  - {e}" for e in feedback_errors)
            parts.append(
                "Your previous attempt failed validation. Fix ALL of these issues:\n"
                f"{bullet_errors}"
            )
        return "\n\n".join(parts)

    def synthesize_trace(
        self,
        user_prompt: str,
        reference_answer: Optional[str] = None,
        pattern: str = "auto",
        system_prompt: Optional[str] = None,
        tools: Optional[List[ToolDefinition]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Trace]:
        """Generate and validate a single tool-calling ``Trace`` (None on failure)."""
        resolved_pattern = self._choose_pattern() if pattern == "auto" else pattern
        if resolved_pattern not in PATTERNS:
            raise ValueError(f"Unknown trace pattern '{resolved_pattern}'. Expected one of {PATTERNS}.")

        offered_tools = (
            list(tools)
            if tools is not None
            else select_tools_for_prompt(
                user_prompt,
                self.catalog,
                pattern=resolved_pattern,
                min_tools=self.min_tools,
                max_tools=self.max_tools,
                rng=self._rng,
                usage_counts=self._tool_usage_counts,
            )
        )
        track_usage = tools is None

        trace_meta = {"_tool": "datacall", "_version": "2.0", "_pattern": resolved_pattern}
        if metadata:
            trace_meta.update(metadata)

        extra_body = NO_THINK_EXTRA_BODY if self.disable_thinking else None
        feedback: Optional[List[str]] = None

        for attempt in range(1, self.max_attempts + 1):
            prompt = self._build_prompt(
                user_prompt=user_prompt,
                offered_tools=offered_tools,
                pattern=resolved_pattern,
                reference_answer=reference_answer,
                feedback_errors=feedback,
            )
            try:
                plan = self.client.call_structured(
                    prompt=prompt,
                    schema=_TRACE_PLAN_SCHEMA,
                    schema_name="tool_trace_plan",
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=extra_body,
                )
            except Exception as exc:  # noqa: BLE001
                self.metrics.record_attempt_failure(None, [], [], [], llm_error=True)
                feedback = [f"Structured call failed: {type(exc).__name__}: {str(exc)[:160]}"]
                print(f"  [tools] Attempt {attempt}/{self.max_attempts} failed: {feedback[0]}")
                continue

            trace = plan_to_trace(
                user_prompt=user_prompt,
                plan=plan,
                tools=offered_tools,
                system_prompt=system_prompt,
                metadata=trace_meta,
            )
            schema_errors = _validate_trace_safe(trace)
            pattern_errors = check_pattern_conformance(trace, resolved_pattern)
            quality_errors = check_trace_quality(trace, reference_answer=reference_answer)
            errors = schema_errors + pattern_errors + quality_errors
            if not errors:
                self.metrics.record_entry_outcome(
                    offered_tools, trace, resolved_pattern, attempt
                )
                if track_usage:
                    with self._usage_lock:
                        for t in offered_tools:
                            self._tool_usage_counts[t.name] = (
                                self._tool_usage_counts.get(t.name, 0) + 1
                            )
                return trace

            self.metrics.record_attempt_failure(
                trace, schema_errors, pattern_errors, quality_errors
            )
            feedback = errors
            print(
                f"  [tools] Attempt {attempt}/{self.max_attempts} invalid "
                f"({resolved_pattern}): {'; '.join(errors[:3])}"
            )

        self.metrics.record_entry_outcome(
            offered_tools, None, resolved_pattern, self.max_attempts
        )
        if track_usage:
            with self._usage_lock:
                for t in offered_tools:
                    self._tool_usage_counts[t.name] = (
                        self._tool_usage_counts.get(t.name, 0) + 1
                    )
        print(f"  [tools] Giving up after {self.max_attempts} attempts for pattern '{resolved_pattern}'.")
        return None

    def synthesize_turn(
        self,
        prior_messages: List[Dict[str, Any]],
        user_prompt: str,
        tools: List[ToolDefinition],
        pattern: str = "auto",
        system_prompt: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Synthesize a validated tool-calling response turn for an ongoing conversation.

        Returns only the NEW assistant/tool/final-assistant messages (not repeating
        ``prior_messages`` or ``user_prompt``), or ``None`` if all attempts fail.
        """
        resolved_pattern = self._choose_pattern() if pattern == "auto" else pattern
        if resolved_pattern not in PATTERNS:
            raise ValueError(f"Unknown trace pattern '{resolved_pattern}'. Expected one of {PATTERNS}.")

        offered_tools = list(tools)
        call_id_offset = _next_call_counter(prior_messages)
        history_block = _format_prior_history(prior_messages)
        tools_json = json.dumps(
            [t.to_openai_schema() for t in offered_tools],
            indent=2,
            ensure_ascii=False,
        )
        thought_rule = (
            "Include a concise 1-sentence `thought` in each step explaining why you are calling those tools."
            if self.include_assistant_thought
            else "Leave `thought` empty (\"\") on tool-call steps."
        )

        trace_meta = {"_tool": "dataconvo", "_version": "2.0", "_pattern": resolved_pattern}
        if metadata:
            trace_meta.update(metadata)

        extra_body = NO_THINK_EXTRA_BODY if self.disable_thinking else None
        feedback: Optional[List[str]] = None

        for attempt in range(1, self.max_attempts + 1):
            parts = [
                "You are generating the assistant's next turn in a realistic multi-turn tool-calling conversation.",
            ]
            if history_block:
                parts.append(f"Conversation so far:\n{history_block}")
            parts.extend([
                f"Latest user message:\n{user_prompt}",
                _PATTERN_INSTRUCTIONS[resolved_pattern],
                "Rules:",
                "- Only call tools listed under Available tools below.",
                "- Every argument must satisfy its tool's JSON Schema (required fields and exact types).",
                "- Do NOT call irrelevant distractor tools just because they are available.",
                "- In parallel turns, do NOT reference an ID/URL/path produced by another call in the same turn (use sequential multi_hop instead).",
                "- Make simulated tool results realistic and coherent with the prior conversation.",
                f"- {thought_rule}",
                "- End with a clear, natural `final_answer` responding to the latest user message and grounded in the tool results.",
                f"Available tools:\n{tools_json}",
            ])
            if feedback:
                bullet_errors = "\n".join(f"  - {e}" for e in feedback)
                parts.append(
                    "Your previous attempt failed validation. Fix ALL of these issues:\n"
                    f"{bullet_errors}"
                )

            try:
                plan = self.client.call_structured(
                    prompt="\n\n".join(parts),
                    system_prompt=system_prompt,
                    schema=_TRACE_PLAN_SCHEMA,
                    schema_name="tool_trace_plan",
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=extra_body,
                )
            except Exception as exc:  # noqa: BLE001
                self.metrics.record_attempt_failure(None, [], [], [], llm_error=True)
                feedback = [f"Structured call failed: {type(exc).__name__}: {str(exc)[:160]}"]
                print(f"  [tools] Turn attempt {attempt}/{self.max_attempts} failed: {feedback[0]}")
                continue

            turn_trace = plan_to_trace(
                user_prompt=user_prompt,
                plan=plan,
                tools=offered_tools,
                metadata=trace_meta,
                call_id_offset=call_id_offset,
            )
            # Strip the synthetic leading user message so we return only new assistant/tool turns.
            new_msgs = turn_trace.messages[1:]
            combined_trace = Trace(
                messages=list(prior_messages) + [{"role": "user", "content": user_prompt}] + new_msgs,
                tools=offered_tools,
                metadata=trace_meta,
            )

            schema_errors = _validate_trace_safe(turn_trace)
            if not schema_errors:
                _, combined_errs = validate_trace(combined_trace)
                schema_errors.extend(combined_errs)
            pattern_errors = check_pattern_conformance(turn_trace, resolved_pattern)
            quality_errors = check_trace_quality(turn_trace, prior_messages=prior_messages)
            errors = schema_errors + pattern_errors + quality_errors

            if not errors:
                self.metrics.record_entry_outcome(
                    offered_tools, turn_trace, resolved_pattern, attempt
                )
                return new_msgs

            self.metrics.record_attempt_failure(
                turn_trace, schema_errors, pattern_errors, quality_errors
            )
            feedback = errors
            print(
                f"  [tools] Turn attempt {attempt}/{self.max_attempts} invalid "
                f"({resolved_pattern}): {'; '.join(errors[:3])}"
            )

        self.metrics.record_entry_outcome(
            offered_tools, None, resolved_pattern, self.max_attempts
        )
        print(f"  [tools] Giving up on turn after {self.max_attempts} attempts ({resolved_pattern}).")
        return None

    def synthesize_batch(
        self,
        items: List[Dict[str, Any]],
        max_workers: Optional[int] = None,
        on_result: Optional[Callable[[int, Dict[str, Any], Optional[Trace]], None]] = None,
    ) -> List[Optional[Trace]]:
        """Synthesize traces concurrently while keeping RNG selection thread-safe."""
        if not items:
            return []

        # Pre-resolve pattern and offered tools on the calling thread so self._rng
        # and coverage-balancing counts are never mutated concurrently by workers.
        with self._usage_lock:
            batch_usage = dict(self._tool_usage_counts)

        prepared: List[Tuple[int, Dict[str, Any], str, List[ToolDefinition]]] = []
        for idx, item in enumerate(items):
            user_prompt = item.get("user_prompt") or item.get("question") or ""
            pattern = item.get("pattern", "auto")
            resolved_pattern = self._choose_pattern() if pattern == "auto" else pattern
            if resolved_pattern not in PATTERNS:
                raise ValueError(
                    f"Unknown trace pattern '{resolved_pattern}'. Expected one of {PATTERNS}."
                )
            raw_tools = item.get("tools")
            offered_tools = (
                list(raw_tools)
                if raw_tools is not None
                else select_tools_for_prompt(
                    user_prompt,
                    self.catalog,
                    pattern=resolved_pattern,
                    min_tools=self.min_tools,
                    max_tools=self.max_tools,
                    rng=self._rng,
                    usage_counts=batch_usage,
                )
            )
            for t in offered_tools:
                batch_usage[t.name] = batch_usage.get(t.name, 0) + 1
            prepared.append((idx, item, resolved_pattern, offered_tools))

        with self._usage_lock:
            self._tool_usage_counts = batch_usage

        def _worker(entry: Tuple[int, Dict[str, Any], str, List[ToolDefinition]]) -> Optional[Trace]:
            _, item, resolved_pattern, offered_tools = entry
            user_prompt = item.get("user_prompt") or item.get("question") or ""
            ref_answer = item.get("reference_answer") or item.get("answer")
            return self.synthesize_trace(
                user_prompt=user_prompt,
                reference_answer=ref_answer,
                pattern=resolved_pattern,
                system_prompt=item.get("system_prompt"),
                tools=offered_tools,
                metadata=item.get("metadata"),
            )

        def _on_done(
            _i: int,
            entry: Tuple[int, Dict[str, Any], str, List[ToolDefinition]],
            result: Optional[Trace],
        ) -> None:
            if on_result:
                idx, item, _, _ = entry
                on_result(idx, item, result)

        return run_concurrent(prepared, _worker, max_workers=max_workers, on_result=_on_done)
