# datathink.py
"""
DataThink - Add reasoning blocks to datasets, including tool-calling traces (Phase 3C).

Modes
-----
insert_reasoning (default)
    Input:  Q+A dataset (or tool-bearing DataCall/DataConvo ChatML/ShareGPT dataset)
    Output: <think>...</think>\\n\\n{original_answer} — or inline <think>...</think>
            injected before every assistant tool_call and final answer turn.
    Use when: You have curated/high-quality answers or traces and only want to
              add the reasoning that would lead to them.

regenerate
    Input:  Q+A dataset
    Output: <think>...</think>\\n\\n{new_answer} (plus validated tool calls when USE_TOOLS=True)
    Use when: You want the model to reason through the question and produce
              a fresh answer informed by that reasoning.

generate_new
    Input:  Questions only (no answers required)
    Output: <think>...</think>\\n\\n{generated_answer} (plus validated tool calls when USE_TOOLS=True)
    Use when: You have a list of questions and want both reasoning and
              answers generated from scratch.
"""

import copy
import json
import os
import random
import re
from typing import Any, Dict, List, Optional

from datacore.cleaning.decontamination import maybe_decontaminate
from datacore.cleaning.dedup import exact_dedup
from datacore.config.loader import load_tool_config
from datacore.io.formats import (
    apply_output_format,
    detect_format,
    extract_first_turn,
    has_tool_calls,
    is_tool_bearing,
)
from datacore.io.json_ops import ResumableProcessor, load_json
from datacore.io.split import save_split, split_eval
from datacore.llm.client import LLMClient, run_concurrent
from datacore.personas.loader import get_persona
from datacore.progress import ProgressReporter
from datacore.tools import (
    ToolDefinition,
    ToolMetrics,
    TraceSynthesizer,
    format_tool_stats_line,
    resolve_catalog,
    select_tools_for_prompt,
    sharegpt_entry_to_chatml,
    to_chatml_entry,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    "DATASET_NAME": "my-thinking-dataset",
    "JOB_ID": "default-job",
    "IMPORT_PATH": "import",
    "THINK_MODE": "insert_reasoning",   # insert_reasoning | regenerate | generate_new
    "REASONING_LEVEL": "medium",        # low | medium | high
    "SAVE_INTERVAL": 50,
    "LLM_CONCURRENCY": 8,
    "EVAL_SPLIT_ENABLED": False,
    "EVAL_SPLIT_RATIO": 0.05,
    "DECONTAMINATION_ENABLED": False,
    "USE_PERSONA": False,
    "PERSONA_NAME": "",
    "THINKING_TEMPERATURE": 0.5,
    "RESPONSE_TEMPERATURE": 0.7,
    "OUTPUT_FORMAT": "qa",
    "USE_TOOLS": False,
    "TOOLSET_MODE": "builtin",
    "CUSTOM_TOOLS_FILE": "",
    "SYNTHESIZE_TOOL_COUNT": 8,
    "PATTERN_MODE": "auto",
    "MIN_TOOLS": 6,
    "MAX_TOOLS": 12,
    "DISABLE_THINKING": False,
    "LLM_SETTINGS": {
        "base_url": None,
        "llm_model": None,
    },
}

DEFAULT_CONFIG = load_tool_config(DEFAULT_CONFIG, tool_name="datathink")

DATASET_NAME = DEFAULT_CONFIG["DATASET_NAME"]
JOB_ID = DEFAULT_CONFIG["JOB_ID"]
IMPORT_PATH = DEFAULT_CONFIG["IMPORT_PATH"]
THINK_MODE = DEFAULT_CONFIG.get("THINK_MODE", "insert_reasoning")
REASONING_LEVEL = DEFAULT_CONFIG["REASONING_LEVEL"]
SAVE_INTERVAL = DEFAULT_CONFIG["SAVE_INTERVAL"]
LLM_CONCURRENCY = int(DEFAULT_CONFIG.get("LLM_CONCURRENCY", 8))
EVAL_SPLIT_ENABLED = bool(DEFAULT_CONFIG.get("EVAL_SPLIT_ENABLED", False))
EVAL_SPLIT_RATIO = float(DEFAULT_CONFIG.get("EVAL_SPLIT_RATIO", 0.05))
DECONTAMINATION_ENABLED = bool(DEFAULT_CONFIG.get("DECONTAMINATION_ENABLED", False))
USE_PERSONA = DEFAULT_CONFIG.get("USE_PERSONA", False)
PERSONA_NAME = DEFAULT_CONFIG.get("PERSONA_NAME", "")
THINKING_TEMPERATURE = DEFAULT_CONFIG.get("THINKING_TEMPERATURE", 0.5)
RESPONSE_TEMPERATURE = DEFAULT_CONFIG.get("RESPONSE_TEMPERATURE", 0.7)
OUTPUT_FORMAT = str(DEFAULT_CONFIG.get("OUTPUT_FORMAT", "qa")).strip().lower()
USE_TOOLS = bool(DEFAULT_CONFIG.get("USE_TOOLS", False))
TOOLSET_MODE = DEFAULT_CONFIG.get("TOOLSET_MODE", "builtin")
CUSTOM_TOOLS_FILE = DEFAULT_CONFIG.get("CUSTOM_TOOLS_FILE", "")
SYNTHESIZE_TOOL_COUNT = max(2, int(DEFAULT_CONFIG.get("SYNTHESIZE_TOOL_COUNT", 8)))
PATTERN_MODE = DEFAULT_CONFIG.get("PATTERN_MODE", "auto")
MIN_TOOLS = max(1, int(DEFAULT_CONFIG.get("MIN_TOOLS", 6)))
MAX_TOOLS = max(MIN_TOOLS, int(DEFAULT_CONFIG.get("MAX_TOOLS", 12)))
DISABLE_THINKING = bool(DEFAULT_CONFIG.get("DISABLE_THINKING", False))

OUTPUT_PATH = "."

# ============================================================================
# HELPERS (unit-testable)
# ============================================================================


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"</?think>", "", str(text or "")).strip()
    return cleaned


def detect_and_load_dataset(file_path):
    """Load dataset and detect its format. Returns (data, format_type)."""
    print(f"  Loading dataset from: {file_path}")
    if file_path.endswith(".jsonl"):
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    else:
        data = load_json(file_path)
    format_type = detect_format(data)
    print(f"  Detected format: {format_type}")
    return data, format_type


def extract_query_and_response(entry, format_type):
    """Extract (query, original_response) from an entry. Response may be empty."""
    if format_type == "alpaca":
        query = entry.get("instruction", "")
        if entry.get("input"):
            query = f"{query}\n\n{entry['input']}"
        return query, entry.get("output", "")
    if format_type == "qa":
        return entry.get("question", ""), entry.get("answer", "")
    if format_type in ("sharegpt", "chatml"):
        q, a = extract_first_turn(entry)
        return q or "", a or ""
    return "", ""


def _level_config(level):
    """Return (prompt_guidance, max_tokens) for a reasoning depth level."""
    if level == "low":
        return (
            "Briefly outline the best approach to answering this in 2-3 sentences. "
            "Be concise and direct — do not over-explain.\n\n"
        ), 600
    if level == "high":
        return (
            "Reason through the following in depth:\n"
            "- What is the best approach to answering this, and why?\n"
            "- What are the key challenges or nuances in this query?\n"
            "- What edge cases or caveats matter, and how should they be handled?\n"
            "Be thorough and comprehensive in your analysis.\n\n"
        ), 3000
    return (
        "Reason through the following at a moderate depth:\n"
        "- What is the best approach to answering this, and why?\n"
        "- What key challenges or nuances should be considered?\n"
        "Cover the main points clearly without excessive detail.\n\n"
    ), 1200


def _format_trace_history(messages: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role == "assistant" and msg.get("tool_calls"):
            calls_desc = ", ".join(
                f"{(tc.get('function') or tc).get('name')}("
                f"{json.dumps((tc.get('function') or tc).get('arguments', {}), ensure_ascii=False)[:140]})"
                for tc in msg["tool_calls"]
                if isinstance(tc, dict)
            )
            lines.append(f"Assistant tool calls: {calls_desc}")
        elif role == "tool":
            snippet = str(msg.get("content") or "").replace("\n", " ")[:260]
            lines.append(f"Tool[{msg.get('name', '')}]: {snippet}")
        elif role in ("system", "user", "assistant"):
            lines.append(f"{role.capitalize()}: {msg.get('content') or ''}")
    return "\n".join(lines)


def generate_thinking_for_query(client, query, level, temperature):
    """Generate reasoning steps for a query WITHOUT producing the answer."""
    guidance, max_tokens = _level_config(level)
    prompt = (
        "You are about to answer a query, but first think through your approach carefully.\n\n"
        f"{guidance}"
        "IMPORTANT: Do NOT provide the actual answer. Only your reasoning and thought process.\n"
        "This is internal reasoning, not a user-facing response.\n\n"
        f"Query: {query}\n\n"
        "Your reasoning:"
    )
    return client.call(
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    ).strip()


def generate_reasoning_for_answer(client, query, original_answer, level, temperature):
    """Generate reasoning that explains HOW the given answer was reached."""
    guidance, max_tokens = _level_config(level)
    prompt = (
        "Below is a question and its correct answer. Work through the reasoning process "
        "that would naturally lead to this answer.\n\n"
        f"{guidance}"
        "IMPORTANT: Do NOT restate or paraphrase the answer itself. "
        "Your reasoning should flow naturally toward the given answer. "
        "This is internal reasoning, not a user-facing response.\n\n"
        f"Question: {query}\n\n"
        f"Answer: {original_answer}\n\n"
        "Your reasoning:"
    )
    return client.call(
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    ).strip()


def generate_response_with_thinking(client, query, thinking, temperature, system_prompt=None):
    """Generate a user-facing response guided by prior reasoning."""
    prompt = (
        f"The end goal is to answer this query: {query}\n\n"
        "You already thought through the best approach. "
        "Now follow that outline and provide your actual response to the user.\n\n"
        "Your reasoning was:\n"
        f"{thinking}\n\n"
        "Provide a response based on the query and your reasoning above:"
    )
    return client.call(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=8000,
    ).strip()


def generate_reasoning_for_tool_call(
    client: Any,
    history: List[Dict[str, Any]],
    tool_calls: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    level: str,
    temperature: float,
) -> str:
    """Generate internal reasoning explaining why the assistant emits these tool_calls."""
    guidance, max_tokens = _level_config(level)
    history_text = _format_trace_history(history)
    calls_json = json.dumps(tool_calls, ensure_ascii=False, indent=2)
    tool_names = [
        (t.get("function") or t).get("name")
        for t in (tools or [])
        if isinstance(t, dict)
    ]
    prompt = (
        "You are an AI assistant deciding which tool(s) to invoke next.\n\n"
        f"{guidance}"
        "IMPORTANT: Write concise internal reasoning explaining why these specific tool(s) "
        "and arguments are appropriate right now (and why unrelated tools are ignored). "
        "Do NOT output <think> tags or the final user-facing answer.\n\n"
        f"Available tools: {', '.join(str(n) for n in tool_names if n)}\n\n"
        f"Conversation so far:\n{history_text}\n\n"
        f"Planned tool calls:\n{calls_json}\n\n"
        "Your reasoning:"
    )
    return _strip_think_tags(
        client.call(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
    )


def generate_reasoning_for_tool_answer(
    client: Any,
    history: List[Dict[str, Any]],
    final_answer: str,
    level: str,
    temperature: float,
) -> str:
    """Generate internal reasoning synthesizing tool results into the final answer."""
    guidance, max_tokens = _level_config(level)
    history_text = _format_trace_history(history)
    prompt = (
        "Below is a conversation containing tool calls/results followed by the assistant's response. "
        "Work through the internal reasoning connecting the tool observations (and any errors or "
        "recoveries) to the final answer.\n\n"
        f"{guidance}"
        "IMPORTANT: Do NOT output <think> tags and do NOT simply repeat the final answer verbatim.\n\n"
        f"Conversation so far:\n{history_text}\n\n"
        f"Final response:\n{final_answer}\n\n"
        "Your reasoning:"
    )
    return _strip_think_tags(
        client.call(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
    )


def insert_reasoning_into_tool_trace(
    client: Any,
    entry: Dict[str, Any],
    level: str,
    temperature: float,
    output_format: str = "chatml",
) -> Dict[str, Any]:
    """Inject inline ``<think>...</think>`` blocks into every assistant turn of a tool trace."""
    cm = (
        sharegpt_entry_to_chatml(entry)
        if isinstance(entry.get("conversations"), list) and not isinstance(entry.get("messages"), list)
        else copy.deepcopy(entry)
    )
    raw_tools = cm.get("tools") or []
    messages = cm.get("messages") or []
    new_messages: List[Dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        m = copy.deepcopy(msg)
        role = m.get("role")
        if role == "assistant":
            orig = str(m.get("content") or "").strip()
            already_has_think = orig.lstrip().startswith("<think>")
            if not already_has_think:
                if m.get("tool_calls"):
                    thinking = generate_reasoning_for_tool_call(
                        client, new_messages, m["tool_calls"], raw_tools, level, temperature
                    )
                    m["content"] = f"<think>\n{thinking}\n</think>"
                elif orig:
                    thinking = generate_reasoning_for_tool_answer(
                        client, new_messages, orig, level, temperature
                    )
                    m["content"] = f"<think>\n{thinking}\n</think>\n\n{orig}"
        new_messages.append(m)

    enriched: Dict[str, Any] = {"messages": new_messages}
    if "tools" in cm:
        enriched["tools"] = cm["tools"]
    for k, v in cm.items():
        if k.startswith("_"):
            enriched[k] = v
    enriched["_tool"] = "datathink"
    enriched["_version"] = "2.0"
    enriched["_thinking_injected"] = True

    target_fmt = output_format if output_format in ("chatml", "sharegpt") else "chatml"
    serialized, _ = apply_output_format([enriched], target_fmt)
    return serialized[0]


def synthesize_thinking_tool_trace(
    client: Any,
    synthesizer: TraceSynthesizer,
    query: str,
    original_answer: str,
    offered_tools: List[ToolDefinition],
    think_mode: str,
    level: str,
    thinking_temp: float,
    pattern_mode: str = "auto",
    system_prompt: Optional[str] = None,
    output_format: str = "chatml",
) -> Optional[Dict[str, Any]]:
    """Synthesize a validated tool trace and inject inline ``<think>...</think>`` blocks."""
    ref_answer = original_answer if (think_mode == "insert_reasoning" and original_answer) else None
    trace = synthesizer.synthesize_trace(
        user_prompt=query,
        reference_answer=ref_answer,
        pattern=pattern_mode,
        system_prompt=system_prompt,
        tools=offered_tools,
        metadata={"_tool": "datathink", "_version": "2.0"},
    )
    if trace is None:
        return None
    chatml_entry = to_chatml_entry(trace)
    return insert_reasoning_into_tool_trace(
        client=client,
        entry=chatml_entry,
        level=level,
        temperature=thinking_temp,
        output_format=output_format,
    )


def entry_needs_processing(entry):
    """Check if entry has already been processed (works for flat & tool-bearing modes)."""
    return ("thinking_only" not in entry) and (not entry.get("_thinking_injected"))


def _entry_dedup_key(entry: Dict[str, Any]):
    if "messages" in entry or "conversations" in entry:
        q, a = extract_first_turn(entry)
        return ((q or "").strip().lower(), (a or "").strip().lower())
    return (entry.get("question", "").strip().lower(), entry.get("answer", "").strip().lower())


def _entry_required_values(entry: Dict[str, Any]) -> List[str]:
    if "messages" in entry or "conversations" in entry:
        _, a = extract_first_turn(entry)
        return [a] if a else [""]
    return [entry.get("answer", "")]


def _entry_text(entry: Dict[str, Any]) -> str:
    if "messages" in entry or "conversations" in entry:
        q, a = extract_first_turn(entry)
        return f"{q or ''} {a or ''}"
    return f"{entry.get('question', '')} {entry.get('answer', '')}"


def _find_source_file(import_path: str, custom_tools_file: str = "") -> Optional[str]:
    if not os.path.isdir(import_path):
        return None
    skip_name = os.path.basename(custom_tools_file).lower() if custom_tools_file else ""
    candidates = [
        f for f in sorted(os.listdir(import_path))
        if f.endswith((".json", ".jsonl")) and f.lower() != skip_name
    ]
    return os.path.join(import_path, candidates[0]) if candidates else None


if __name__ == "__main__":
    print("DataThink - Reasoning-Enhanced Dataset Generation")
    print("=" * 60)
    mode_labels = {
        "insert_reasoning": "Insert Reasoning  (keep original answer)",
        "regenerate": "Regenerate        (new answer via reasoning)",
        "generate_new": "Generate New      (questions only)",
    }
    print(f"Mode:      {mode_labels.get(THINK_MODE, THINK_MODE)}")
    print(f"Dataset:   {DATASET_NAME}")
    print(f"Depth:     {REASONING_LEVEL}")
    print(f"Use tools: {USE_TOOLS}")
    print("=" * 60)

    if USE_TOOLS and OUTPUT_FORMAT not in ("chatml", "sharegpt"):
        raise ValueError(
            f"DataThink with USE_TOOLS=True requires 'chatml' or 'sharegpt' output format "
            f"(got '{OUTPUT_FORMAT}')."
        )

    llm_settings = DEFAULT_CONFIG.get("LLM_SETTINGS", {})
    client = LLMClient(
        base_url=llm_settings.get("base_url"),
        default_model=llm_settings.get("llm_model"),
    )

    system_prompt = None
    if USE_PERSONA and PERSONA_NAME and THINK_MODE in ("regenerate", "generate_new"):
        try:
            persona_data = get_persona(PERSONA_NAME)
            system_prompt = persona_data["description"]
            print(f"Using persona '{PERSONA_NAME}' for user-facing responses.")
            print("Reasoning phase will remain clear and efficient (no persona).")
        except (ValueError, FileNotFoundError) as e:
            print(f"Warning: Could not load persona ({e}). Continuing without.")

    source_file_path = _find_source_file(IMPORT_PATH, CUSTOM_TOOLS_FILE if USE_TOOLS else "")
    if not source_file_path:
        print(f"Error: No source file found in '{IMPORT_PATH}'.")
        exit(1)

    source_data, format_type = detect_and_load_dataset(source_file_path)
    if not source_data:
        print("Error: Source dataset is empty.")
        exit(1)

    input_has_tools = has_tool_calls(source_data)
    tool_output_fmt = OUTPUT_FORMAT if OUTPUT_FORMAT in ("chatml", "sharegpt") else "chatml"
    print(f"\nLoaded {len(source_data)} entries | Format: {format_type} | Tool-bearing: {input_has_tools}\n")

    # ── Optional tool catalog & synthesizer ──────────────────────────────────
    catalog: List[ToolDefinition] = []
    metrics: Optional[ToolMetrics] = None
    synthesizer: Optional[TraceSynthesizer] = None
    if USE_TOOLS:
        sample_prompts: List[str] = []
        for e in source_data[:25]:
            q, _ = extract_query_and_response(e, format_type)
            if q:
                sample_prompts.append(q)
        catalog = resolve_catalog(
            mode=TOOLSET_MODE,
            import_path=IMPORT_PATH,
            custom_tools_file=CUSTOM_TOOLS_FILE,
            client=client,
            sample_prompts=sample_prompts,
            synthesize_count=SYNTHESIZE_TOOL_COUNT,
            disable_thinking=DISABLE_THINKING,
            output_path=OUTPUT_PATH,
            dataset_name=DATASET_NAME,
        )
        metrics = ToolMetrics(catalog=catalog)
        synthesizer = TraceSynthesizer(
            client=client,
            catalog=catalog,
            min_tools=MIN_TOOLS,
            max_tools=MAX_TOOLS,
            include_assistant_thought=False,
            disable_thinking=DISABLE_THINKING,
            metrics=metrics,
        )
        print(f"Loaded {len(catalog)} tool(s) for agentic reasoning (offered={MIN_TOOLS}-{MAX_TOOLS}).")

    output_file = os.path.join(OUTPUT_PATH, f"{DATASET_NAME}.json")

    with ResumableProcessor(
        input_path=source_file_path,
        output_path=output_file,
        save_interval=SAVE_INTERVAL,
        check_function=entry_needs_processing,
    ) as processor:

        reporter = ProgressReporter(total=len(processor.data), phase="Processing entries")

        if processor.start_index >= len(processor.data):
            print("All entries already processed!")
        else:
            print(f"Processing from entry {processor.start_index + 1} of {len(processor.data)}"
                  f" (concurrency={LLM_CONCURRENCY})...\n")

        pending_indices = [
            i for i in range(processor.start_index, len(processor.data))
            if entry_needs_processing(processor.data[i])
        ]

        # Pre-select coverage-balanced offered tools on the calling thread.
        offered_by_idx: Dict[int, List[ToolDefinition]] = {}
        if USE_TOOLS and catalog:
            sel_rng = random.Random()
            usage_counts: Dict[str, int] = {}
            for i in pending_indices:
                q, _ = extract_query_and_response(processor.data[i], format_type)
                chosen = select_tools_for_prompt(
                    q or "",
                    catalog,
                    pattern=PATTERN_MODE if PATTERN_MODE != "auto" else "multi_hop",
                    min_tools=MIN_TOOLS,
                    max_tools=MAX_TOOLS,
                    rng=sel_rng,
                    usage_counts=usage_counts,
                )
                for t in chosen:
                    usage_counts[t.name] = usage_counts.get(t.name, 0) + 1
                offered_by_idx[i] = chosen

        def _process_entry(i):
            entry = processor.data[i]
            if is_tool_bearing(entry) and THINK_MODE == "insert_reasoning":
                processor.data[i] = insert_reasoning_into_tool_trace(
                    client=client,
                    entry=entry,
                    level=REASONING_LEVEL,
                    temperature=THINKING_TEMPERATURE,
                    output_format=tool_output_fmt,
                )
                return "ok_tool_enriched"

            query, original_response = extract_query_and_response(entry, format_type)
            if not query:
                return "no_query"

            if USE_TOOLS and synthesizer is not None:
                result = synthesize_thinking_tool_trace(
                    client=client,
                    synthesizer=synthesizer,
                    query=query,
                    original_answer=original_response,
                    offered_tools=offered_by_idx.get(i, catalog),
                    think_mode=THINK_MODE,
                    level=REASONING_LEVEL,
                    thinking_temp=THINKING_TEMPERATURE,
                    pattern_mode=PATTERN_MODE,
                    system_prompt=system_prompt,
                    output_format=tool_output_fmt,
                )
                if result is None:
                    return "tool_synth_failed"
                processor.data[i] = result
                return "ok"

            if THINK_MODE == "insert_reasoning":
                if not original_response:
                    return "no_answer"
                thinking = generate_reasoning_for_answer(
                    client, query, original_response, REASONING_LEVEL, THINKING_TEMPERATURE
                )
                entry["question"] = query
                entry["answer"] = f"<think>\n{thinking}\n</think>\n\n{original_response}"
                entry["thinking_only"] = thinking
                entry["original_answer"] = original_response

            elif THINK_MODE == "regenerate":
                thinking = generate_thinking_for_query(client, query, REASONING_LEVEL, THINKING_TEMPERATURE)
                new_response = generate_response_with_thinking(
                    client, query, thinking, RESPONSE_TEMPERATURE, system_prompt
                )
                entry["question"] = query
                entry["answer"] = f"<think>\n{thinking}\n</think>\n\n{new_response}"
                entry["thinking_only"] = thinking
                entry["original_answer"] = original_response

            else:  # generate_new
                thinking = generate_thinking_for_query(client, query, REASONING_LEVEL, THINKING_TEMPERATURE)
                new_response = generate_response_with_thinking(
                    client, query, thinking, RESPONSE_TEMPERATURE, system_prompt
                )
                entry["question"] = query
                entry["answer"] = f"<think>\n{thinking}\n</think>\n\n{new_response}"
                entry["thinking_only"] = thinking

            for key in ("instruction", "input", "output", "conversations", "messages"):
                entry.pop(key, None)
            entry["_tool"] = "datathink"
            entry["_version"] = "2.0"
            return "ok"

        def _on_result(_idx, i, status):
            reporter.update(i + 1)
            if status == "no_query":
                print(f"Entry {i + 1}: skipped — no query found.")
            elif status == "no_answer":
                print(f"Entry {i + 1}: skipped — no answer found (required for insert_reasoning mode).")
            elif status == "tool_synth_failed":
                print(f"Entry {i + 1}: skipped — tool trace synthesis failed.")
            else:
                print(f"Entry {i + 1} of {len(processor.data)}: done.")
            processor.checkpoint(i)

        run_concurrent(pending_indices, _process_entry, max_workers=LLM_CONCURRENCY, on_result=_on_result)

    final_data = exact_dedup(
        processor.data,
        key_fn=_entry_dedup_key,
        required_fn=_entry_required_values,
    )
    final_data = maybe_decontaminate(
        final_data,
        text_fn=_entry_text,
        enabled=DECONTAMINATION_ENABLED,
    )
    eval_ratio = EVAL_SPLIT_RATIO if EVAL_SPLIT_ENABLED else 0
    train_data, eval_data = split_eval(final_data, eval_ratio)
    output_file, eval_path = save_split(train_data, eval_data, output_file)

    usage = client.get_usage_stats()
    print(f"TOKENS {usage['prompt_tokens']}/{usage['completion_tokens']}", flush=True)
    if metrics is not None:
        print(format_tool_stats_line(metrics.to_dict()), flush=True)

    print("\n" + "=" * 60)
    print("DataThink Complete!")
    print(f"Output:  {output_file}")
    if eval_path:
        print(f"Eval:    {eval_path} ({len(eval_data)} entries, {len(train_data)} train)")
    print(f"Entries: {len(final_data)}")
    print(f"Tokens:  {usage['total_tokens']:,} total ({usage['prompt_tokens']:,} prompt / {usage['completion_tokens']:,} completion)")
    print("=" * 60)
