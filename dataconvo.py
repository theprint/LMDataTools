# dataconvo.py
"""
DataConvo - Expands existing single-turn conversations (or DataCall traces) into
multi-turn dialogues, with optional validated tool-calling traces (Phase 3B).
"""

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from datacore.cleaning.decontamination import maybe_decontaminate
from datacore.cleaning.dedup import exact_dedup
from datacore.config.loader import load_tool_config
from datacore.io.formats import apply_output_format, extract_first_turn, is_tool_bearing
from datacore.io.json_ops import save_json
from datacore.io.split import save_split, split_eval
from datacore.llm.client import LLMClient, run_concurrent
from datacore.personas.loader import get_persona
from datacore.personas.prompt_manager import inject_persona_into_prompt
from datacore.progress import ProgressReporter
from datacore.tools import (
    ToolDefinition,
    ToolMetrics,
    Trace,
    TraceSynthesizer,
    format_tool_stats_line,
    resolve_catalog,
    select_tools_for_prompt,
    sharegpt_entry_to_chatml,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    "DATASET_NAME": "my-convo-dataset",
    "IMPORT_PATH": "import",
    "SAVE_INTERVAL": 100,
    "LLM_CONCURRENCY": 8,
    "EVAL_SPLIT_ENABLED": False,
    "EVAL_SPLIT_RATIO": 0.05,
    "DECONTAMINATION_ENABLED": False,
    "ROUND_WEIGHTS": {"rounds_1": 25, "rounds_2": 50, "rounds_3": 25},
    "USE_PERSONA": False,
    "PERSONA_NAME": "Enthusiastic Organizer",
    "OUTPUT_FORMAT": "sharegpt",
    "USE_TOOLS": False,
    "TOOLSET_MODE": "builtin",
    "CUSTOM_TOOLS_FILE": "",
    "SYNTHESIZE_TOOL_COUNT": 8,
    "MIN_TOOLS": 6,
    "MAX_TOOLS": 12,
    "TOOL_TURN_PROBABILITY": 0.5,
    "INCLUDE_THOUGHT": True,
    "DISABLE_THINKING": False,
    "LLM_SETTINGS": {
        "base_url": None,
        "llm_model": None,
    },
}

DEFAULT_CONFIG = load_tool_config(DEFAULT_CONFIG, tool_name="dataconvo")

# ============================================================================
# PROMPTS
# ============================================================================

USER_SYSTEM_PROMPT = "You are a typical user asking for help. Ask questions, provide context, and react naturally."
ASSISTANT_SYSTEM_PROMPT = "You are a helpful AI assistant. Continue the conversation naturally."

_TOOL_CALL_PATTERNS: Tuple[str, ...] = ("single", "parallel", "multi_hop", "error_recovery")
_TOOL_CALL_WEIGHTS: Tuple[float, ...] = (0.30, 0.25, 0.25, 0.20)


# ============================================================================
# HELPERS (unit-testable)
# ============================================================================

def _parse_tool_definitions(raw_tools: Any) -> List[ToolDefinition]:
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except (json.JSONDecodeError, ValueError):
            return []
    if not isinstance(raw_tools, list):
        return []
    defs: List[ToolDefinition] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        params = fn.get("parameters")
        if not name or not isinstance(params, dict):
            continue
        defs.append(
            ToolDefinition(
                name=str(name),
                description=str(fn.get("description") or ""),
                parameters=params,
                domain=str(item.get("domain") or ""),
                tags=list(item.get("tags") or []),
            )
        )
    return defs


def extract_initial_history(
    entry: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[List[ToolDefinition]]]:
    """Extract canonical initial conversation messages and optional tool catalog.

    Preserves full Turn-1 tool traces when *entry* is already tool-bearing
    (e.g., output from DataCall). Otherwise extracts the first user/assistant pair.
    """
    if is_tool_bearing(entry):
        cm = (
            sharegpt_entry_to_chatml(entry)
            if isinstance(entry.get("conversations"), list) and not isinstance(entry.get("messages"), list)
            else entry
        )
        canonical: List[Dict[str, Any]] = []
        for msg in cm.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                calls = []
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args) if raw_args.strip() else {}
                            args: Any = parsed if isinstance(parsed, dict) else {}
                        except (json.JSONDecodeError, ValueError):
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = dict(raw_args)
                    else:
                        args = {}
                    calls.append({
                        "id": tc.get("id"),
                        "name": fn.get("name"),
                        "arguments": args,
                    })
                canonical.append({
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": calls,
                })
            elif role == "tool":
                canonical.append({
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id"),
                    "name": msg.get("name"),
                    "content": str(msg.get("content") or ""),
                })
            else:
                canonical.append({
                    "role": role,
                    "content": str(msg.get("content") if msg.get("content") is not None else ""),
                })
        parsed_tools = _parse_tool_definitions(cm.get("tools"))
        return canonical, (parsed_tools or None)

    initial_user_message, initial_assistant_message = extract_first_turn(entry)
    if not initial_user_message or not initial_assistant_message:
        return [], None
    return [
        {"role": "user", "content": initial_user_message},
        {"role": "assistant", "content": initial_assistant_message},
    ], None


def format_history_for_user_sim(messages: List[Dict[str, Any]]) -> str:
    """Format only visible user/assistant dialogue turns for the simulated user."""
    visible = [
        {"role": m.get("role"), "content": m.get("content", "")}
        for m in messages
        if isinstance(m, dict)
        and (
            m.get("role") == "user"
            or (
                m.get("role") == "assistant"
                and not m.get("tool_calls")
                and str(m.get("content") or "").strip()
            )
        )
    ]
    return json.dumps(visible, indent=2, ensure_ascii=False)


def _entry_dedup_key(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    if "messages" in entry and isinstance(entry["messages"], list):
        return tuple(
            (m.get("role", ""), str(m.get("content") or "").strip().lower())
            for m in entry["messages"]
            if m.get("role") in ("user", "assistant") and not m.get("tool_calls")
        )
    return tuple(
        (t.get("from", ""), str(t.get("value") or "").strip().lower())
        for t in entry.get("conversations", [])
        if t.get("from") in ("human", "gpt", "user", "assistant")
    )


def _entry_text(entry: Dict[str, Any]) -> str:
    if "messages" in entry and isinstance(entry["messages"], list):
        return " ".join(
            str(m.get("content") or "")
            for m in entry["messages"]
            if m.get("role") in ("user", "assistant") and m.get("content")
        )
    return " ".join(
        str(t.get("value") or "")
        for t in entry.get("conversations", [])
        if t.get("from") in ("human", "gpt", "user", "assistant")
    )


def _entry_required_values(entry: Dict[str, Any]) -> List[str]:
    if "messages" in entry and isinstance(entry["messages"], list):
        return [
            str(m.get("content") or "")
            for m in entry["messages"]
            if m.get("role") in ("user", "assistant") and not m.get("tool_calls")
        ]
    return [
        str(t.get("value") or "")
        for t in entry.get("conversations", [])
        if t.get("from") in ("human", "gpt", "user", "assistant")
    ]


def expand_conversation(
    entry: Dict[str, Any],
    client: LLMClient,
    round_choices: List[int],
    assistant_system_prompt: str,
    user_system_prompt: str = USER_SYSTEM_PROMPT,
    output_format: str = "sharegpt",
    use_tools: bool = False,
    synthesizer: Optional[TraceSynthesizer] = None,
    offered_tools: Optional[List[ToolDefinition]] = None,
    tool_turn_probability: float = 0.5,
    rng: Optional[random.Random] = None,
) -> Optional[Dict[str, Any]]:
    """Expand a single entry into a multi-turn conversation (optionally with tool calls)."""
    local_rng = rng or random.Random()
    conversation_history, existing_tools = extract_initial_history(entry)
    if not conversation_history:
        return None

    has_input_tools = bool(existing_tools)
    conv_tools: Optional[List[ToolDefinition]] = existing_tools if has_input_tools else (
        list(offered_tools) if offered_tools else None
    )
    num_additional_rounds = local_rng.choice(round_choices)
    used_tool_calls = has_input_tools

    for _ in range(num_additional_rounds):
        history_for_user = format_history_for_user_sim(conversation_history)
        user_followup_prompt = (
            "You are playing the role of a typical user. Your task is to generate ONLY the user's next reply. "
            "It is critical that you do NOT respond as an assistant. Do not be helpful, analytical, or use a formal tone. Do not offer solutions or summarize the conversation. "
            "Instead, ask a simple follow-up question, express confusion, or react naturally and informally to what the assistant just said. "
            f"\n\n## Conversation History:\n{history_for_user}\n\n"
            "## Your Reply (as the user):"
        )
        user_followup = client.call(prompt=user_followup_prompt, system_prompt=user_system_prompt).strip()

        if use_tools and synthesizer is not None and conv_tools:
            if local_rng.random() < tool_turn_probability:
                pattern = local_rng.choices(_TOOL_CALL_PATTERNS, weights=_TOOL_CALL_WEIGHTS, k=1)[0]
                new_msgs = synthesizer.synthesize_turn(
                    prior_messages=conversation_history,
                    user_prompt=user_followup,
                    tools=conv_tools,
                    pattern=pattern,
                    system_prompt=assistant_system_prompt,
                    metadata={"_tool": "dataconvo", "_version": "2.0"},
                )
                conversation_history.append({"role": "user", "content": user_followup})
                if new_msgs:
                    conversation_history.extend(new_msgs)
                    used_tool_calls = True
                    continue
                # Fallback to plain assistant reply if tool-turn synthesis exhausted retries
                assistant_response_prompt = (
                    "You are the assistant. Based on the last user message and the full conversation history, "
                    f"generate your next helpful response.\n\n## Conversation History:\n{format_history_for_user_sim(conversation_history)}"
                )
                assistant_response = client.call(
                    prompt=assistant_response_prompt, system_prompt=assistant_system_prompt
                ).strip()
                conversation_history.append({"role": "assistant", "content": assistant_response})
                continue

            # Plain (no_tool) turn when probability check skips tool calling
            conversation_history.append({"role": "user", "content": user_followup})
            assistant_response_prompt = (
                "You are the assistant. Based on the last user message and the full conversation history, "
                f"generate your next helpful response.\n\n## Conversation History:\n{format_history_for_user_sim(conversation_history)}"
            )
            assistant_response = client.call(
                prompt=assistant_response_prompt, system_prompt=assistant_system_prompt
            ).strip()
            conversation_history.append({"role": "assistant", "content": assistant_response})
            synthesizer.metrics.record_entry_outcome(
                conv_tools,
                Trace(
                    messages=[
                        {"role": "user", "content": user_followup},
                        {"role": "assistant", "content": assistant_response},
                    ],
                    tools=conv_tools,
                    metadata={"_tool": "dataconvo", "_version": "2.0", "_pattern": "no_tool"},
                ),
                "no_tool",
                attempts_used=1,
            )
            continue

        conversation_history.append({"role": "user", "content": user_followup})
        assistant_response_prompt = (
            "You are the assistant. Based on the last user message and the full conversation history, "
            f"generate your next helpful response.\n\n## Conversation History:\n{format_history_for_user_sim(conversation_history)}"
        )
        assistant_response = client.call(
            prompt=assistant_response_prompt, system_prompt=assistant_system_prompt
        ).strip()
        conversation_history.append({"role": "assistant", "content": assistant_response})

    if use_tools and conv_tools:
        trace = Trace(
            messages=conversation_history,
            tools=conv_tools,
            metadata={"_tool": "dataconvo", "_version": "2.0", "_has_tools": used_tool_calls},
        )
        serialized, _ = apply_output_format([{"_trace": trace}], output_format)
        return serialized[0]

    # Plain conversation output (ShareGPT or ChatML)
    sharegpt_conversation = [
        {"from": "human" if turn["role"] == "user" else "gpt", "value": turn["content"]}
        for turn in conversation_history
        if turn["role"] in ("user", "assistant")
    ]
    raw_entry = {
        "_conversations": sharegpt_conversation,
        "_tool": "dataconvo",
        "_version": "2.0",
    }
    serialized, _ = apply_output_format([raw_entry], output_format)
    return serialized[0]


def _find_source_file(import_path: str, custom_tools_file: str = "") -> Optional[str]:
    if not os.path.isdir(import_path):
        return None
    skip_name = os.path.basename(custom_tools_file).lower() if custom_tools_file else ""
    source_files = [
        f for f in sorted(os.listdir(import_path))
        if f.endswith((".json", ".jsonl")) and f.lower() != skip_name
    ]
    return os.path.join(import_path, source_files[0]) if source_files else None


# ============================================================================
# MAIN LOGIC
# ============================================================================

def main():
    """Main function to generate the conversation dataset."""
    cfg = DEFAULT_CONFIG
    use_tools = bool(cfg.get("USE_TOOLS", False))
    output_format = str(cfg.get("OUTPUT_FORMAT", "sharegpt")).strip().lower()
    if use_tools and output_format not in ("chatml", "sharegpt"):
        raise ValueError(
            f"DataConvo with USE_TOOLS=True requires 'chatml' or 'sharegpt' output format (got '{output_format}')."
        )
    if output_format not in ("chatml", "sharegpt"):
        output_format = "sharegpt"

    llm_settings = cfg.get("LLM_SETTINGS", {})
    client = LLMClient(
        base_url=llm_settings.get("base_url"),
        default_model=llm_settings.get("llm_model"),
    )

    import_path = cfg.get("IMPORT_PATH", "import")
    custom_tools_file = cfg.get("CUSTOM_TOOLS_FILE", "") if use_tools else ""
    source_file_path = _find_source_file(import_path, custom_tools_file)
    if not source_file_path:
        print(f"Error: No source file found in the '{import_path}' directory.")
        return

    print(f"[dataconvo] Loading source data from: {source_file_path}")
    with open(source_file_path, "r", encoding="utf-8") as f:
        source_data = (
            [json.loads(line) for line in f if line.strip()]
            if source_file_path.endswith(".jsonl")
            else json.load(f)
        )

    print(f"[dataconvo] Found {len(source_data)} conversations to expand (format={output_format}, use_tools={use_tools}).")

    # ── Optional tool catalog & synthesizer ──────────────────────────────────
    catalog: List[ToolDefinition] = []
    metrics: Optional[ToolMetrics] = None
    synthesizer: Optional[TraceSynthesizer] = None
    min_tools = max(1, int(cfg.get("MIN_TOOLS", 6)))
    max_tools = max(min_tools, int(cfg.get("MAX_TOOLS", 12)))
    tool_turn_probability = max(0.0, min(1.0, float(cfg.get("TOOL_TURN_PROBABILITY", 0.5))))
    include_thought = bool(cfg.get("INCLUDE_THOUGHT", True))
    disable_thinking = bool(cfg.get("DISABLE_THINKING", False))

    if use_tools:
        sample_prompts: List[str] = []
        for e in source_data[:25]:
            q, _ = extract_first_turn(e)
            if q:
                sample_prompts.append(q)
        catalog = resolve_catalog(
            mode=cfg.get("TOOLSET_MODE", "builtin"),
            import_path=import_path,
            custom_tools_file=custom_tools_file,
            client=client,
            sample_prompts=sample_prompts,
            synthesize_count=max(2, int(cfg.get("SYNTHESIZE_TOOL_COUNT", 8))),
            disable_thinking=disable_thinking,
            output_path=os.getcwd(),
            dataset_name=cfg["DATASET_NAME"],
        )
        metrics = ToolMetrics(catalog=catalog)
        synthesizer = TraceSynthesizer(
            client=client,
            catalog=catalog,
            min_tools=min_tools,
            max_tools=max_tools,
            include_assistant_thought=include_thought,
            disable_thinking=disable_thinking,
            metrics=metrics,
        )
        print(f"[dataconvo] Loaded {len(catalog)} tool(s) for multi-turn tool calling "
              f"(offered={min_tools}-{max_tools}, p_tool={tool_turn_probability:.2f}).")

    # ── Resume from checkpoint ────────────────────────────────────────────────
    checkpoint_path = os.path.join(os.getcwd(), f"{cfg['DATASET_NAME']}-checkpoint.json")
    expanded_conversations: List[Dict[str, Any]] = []
    resume_from = 0
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
            expanded_conversations = ckpt.get("conversations", [])
            resume_from = ckpt.get("last_source_index", -1) + 1
            if metrics is not None and isinstance(ckpt.get("metrics"), dict):
                metrics.load_state(ckpt["metrics"])
            print(f"[dataconvo] Resuming from source item {resume_from + 1}, "
                  f"{len(expanded_conversations)} conversations already expanded.")
        except Exception as e:
            print(f"[dataconvo] Warning: could not read checkpoint ({e}), starting from scratch.")
            expanded_conversations = []
            resume_from = 0

    reporter = ProgressReporter(total=len(source_data), phase="Expanding conversations")

    # Prepare the assistant's system prompt (with optional persona)
    assistant_system_prompt = ASSISTANT_SYSTEM_PROMPT
    if cfg["USE_PERSONA"] and cfg["PERSONA_NAME"]:
        try:
            persona_data = get_persona(cfg["PERSONA_NAME"])
            assistant_system_prompt = inject_persona_into_prompt(
                base_prompt=ASSISTANT_SYSTEM_PROMPT,
                persona_name=persona_data["persona"],
                persona_description=persona_data["description"],
            )
            print(f"[dataconvo] Using persona '{cfg['PERSONA_NAME']}' for assistant replies.")
        except (ValueError, FileNotFoundError) as e:
            print(f"[dataconvo] Warning: Could not load persona. {e}. Proceeding without persona.")

    round_weights = cfg.get("ROUND_WEIGHTS", {"rounds_1": 25, "rounds_2": 50, "rounds_3": 25})
    num_rounds_choices = (
        [1] * int(round_weights.get("rounds_1", 25))
        + [2] * int(round_weights.get("rounds_2", 50))
        + [3] * int(round_weights.get("rounds_3", 25))
    ) or [2]

    concurrency = int(cfg.get("LLM_CONCURRENCY", 8))
    save_interval = cfg.get("SAVE_INTERVAL", 100)
    selector_rng = random.Random()
    usage_counts: Dict[str, int] = {}

    pending = [(i, entry) for i, entry in enumerate(source_data) if i >= resume_from]
    print(f"  Expanding {len(pending)} entries (concurrency={concurrency})...")

    for batch_start in range(0, len(pending), concurrency):
        batch = pending[batch_start:batch_start + concurrency]
        # Pre-resolve offered tools & per-item RNG seeds on the calling thread.
        prepared = []
        for i, entry in batch:
            item_tools: Optional[List[ToolDefinition]] = None
            if use_tools and catalog:
                q, _ = extract_first_turn(entry)
                item_tools = select_tools_for_prompt(
                    q or "",
                    catalog,
                    pattern="multi_hop",
                    min_tools=min_tools,
                    max_tools=max_tools,
                    rng=selector_rng,
                    usage_counts=usage_counts,
                )
                for t in item_tools:
                    usage_counts[t.name] = usage_counts.get(t.name, 0) + 1
            prepared.append((i, entry, item_tools, selector_rng.randint(0, 2**31 - 1)))

        def _worker(item):
            i, entry, item_tools, seed = item
            return expand_conversation(
                entry=entry,
                client=client,
                round_choices=num_rounds_choices,
                assistant_system_prompt=assistant_system_prompt,
                output_format=output_format,
                use_tools=use_tools,
                synthesizer=synthesizer,
                offered_tools=item_tools,
                tool_turn_probability=tool_turn_probability,
                rng=random.Random(seed),
            )

        results = run_concurrent(prepared, _worker, max_workers=concurrency)

        last_index_in_batch = batch[-1][0]
        for (i, _entry), conversation in zip(batch, results):
            reporter.update(i + 1)
            if conversation is None:
                print(f"    - Skipping entry {i + 1}: could not extract a user/assistant message pair.")
                continue
            expanded_conversations.append(conversation)
            print(f"  Processed entry {i + 1} of {len(source_data)}.")

        if save_interval > 0:
            ckpt_payload: Dict[str, Any] = {
                "last_source_index": last_index_in_batch,
                "conversations": expanded_conversations,
            }
            if metrics is not None:
                ckpt_payload["metrics"] = metrics.to_state()
            save_json(ckpt_payload, checkpoint_path)
            print(f"    - Checkpoint saved: {len(expanded_conversations)} conversations, up to source item {last_index_in_batch + 1}.")

    expanded_conversations = exact_dedup(
        expanded_conversations,
        key_fn=_entry_dedup_key,
        required_fn=_entry_required_values,
    )
    expanded_conversations = maybe_decontaminate(
        expanded_conversations,
        text_fn=_entry_text,
        enabled=cfg.get("DECONTAMINATION_ENABLED", False),
    )

    eval_ratio = cfg.get("EVAL_SPLIT_RATIO", 0.05) if cfg.get("EVAL_SPLIT_ENABLED") else 0
    train_data, eval_data = split_eval(expanded_conversations, eval_ratio)

    output_path = os.path.join(os.getcwd(), f"{cfg['DATASET_NAME']}.json")
    output_path, eval_path = save_split(train_data, eval_data, output_path)

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    usage = client.get_usage_stats()
    print(f"TOKENS {usage['prompt_tokens']}/{usage['completion_tokens']}", flush=True)
    if metrics is not None:
        print(format_tool_stats_line(metrics.to_dict()), flush=True)

    print(f"\n[dataconvo] Conversation generation complete.")
    print(f"[dataconvo] Dataset saved to {output_path}")
    if eval_path:
        print(f"[dataconvo] Eval split saved to {eval_path} ({len(eval_data)} entries, {len(train_data)} train)")
    print(f"[dataconvo] Token usage: {usage['total_tokens']:,} total ({usage['prompt_tokens']:,} prompt / {usage['completion_tokens']:,} completion)")


if __name__ == "__main__":
    main()
