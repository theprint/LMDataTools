# datacore/io/formats.py

from typing import List, Dict, Any


def to_alpaca(data: List[Dict[str, Any]], 
              instruction_key: str = "question",
              output_key: str = "answer",
              input_key: str = None) -> List[Dict[str, str]]:
    """
    Convert data to Alpaca format.
    
    Args:
        data: Source data
        instruction_key: Key containing the instruction/question
        output_key: Key containing the output/answer
        input_key: Optional key containing additional input
        
    Returns:
        Data in Alpaca format
    """
    alpaca_data = []
    for entry in data:
        alpaca_entry = {
            "instruction": entry.get(instruction_key, ""),
            "input": entry.get(input_key, "") if input_key else "",
            "output": entry.get(output_key, "")
        }
        # Preserve provenance/metadata fields (underscore-prefixed)
        for k, v in entry.items():
            if k.startswith("_"):
                alpaca_entry[k] = v
        alpaca_data.append(alpaca_entry)
    return alpaca_data


def is_tool_bearing(entry: Dict[str, Any]) -> bool:
    """Return True if *entry* carries tool-calling trace data."""
    if not isinstance(entry, dict):
        return False
    if "_trace" in entry or entry.get("tools"):
        return True
    messages = entry.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and (msg.get("tool_calls") or msg.get("role") == "tool"):
                return True
    conversations = entry.get("conversations")
    if isinstance(conversations, list):
        for turn in conversations:
            if isinstance(turn, dict) and turn.get("from") in ("function_call", "observation"):
                return True
    return False


def has_tool_calls(data: List[Dict[str, Any]]) -> bool:
    """Quick sample check for whether a dataset contains tool-calling traces."""
    return any(is_tool_bearing(entry) for entry in data[:20])


def to_sharegpt(data: List[Dict[str, Any]],
                instruction_key: str = "question",
                output_key: str = "answer",
                input_key: str = None,
                system_prompt: str = None) -> List[Dict[str, Any]]:
    """
    Convert data to ShareGPT format.

    When *input_key* is provided and the entry contains a non-empty value for
    that key, it is appended to the instruction with a blank line separator so
    no context is lost in the conversion.

    Args:
        data: Source data
        instruction_key: Key containing the user message / instruction
        output_key: Key containing the assistant response
        input_key: Optional key containing supplementary context (e.g. Alpaca
                   "input").  Combined with the instruction into one user turn.
        system_prompt: Optional system prompt to include

    Returns:
        Data in ShareGPT format
    """
    sharegpt_data = []
    for entry in data:
        # Canonical Trace object path
        if "_trace" in entry:
            from datacore.tools.schema import to_sharegpt_entry
            conversation = to_sharegpt_entry(entry["_trace"])
            for k, v in entry.items():
                if k.startswith("_") and k != "_trace":
                    conversation[k] = v
            sharegpt_data.append(conversation)
            continue

        # Already-serialized tool-bearing ShareGPT entry: pass through intact
        if is_tool_bearing(entry) and isinstance(entry.get("conversations"), list):
            conversation = {"conversations": list(entry["conversations"])}
            if "tools" in entry:
                conversation["tools"] = entry["tools"]
            for k, v in entry.items():
                if k.startswith("_"):
                    conversation[k] = v
            sharegpt_data.append(conversation)
            continue

        # Cross-format tool-bearing ChatML -> ShareGPT (flatten parallel calls)
        if is_tool_bearing(entry) and isinstance(entry.get("messages"), list):
            from datacore.tools.schema import chatml_entry_to_sharegpt
            conversation = chatml_entry_to_sharegpt(entry)
            sharegpt_data.append(conversation)
            continue

        # Fast path: full multi-turn conversation preserved from a conversation-type source.
        # Use it directly so system prompts and all turns are retained as-is.
        if "_conversations" in entry:
            conversation = {"conversations": list(entry["_conversations"])}
            if "_tools" in entry:
                conversation["tools"] = entry["_tools"]
            for k, v in entry.items():
                if k.startswith("_") and k not in ("_conversations", "_tools"):
                    conversation[k] = v
            sharegpt_data.append(conversation)
            continue

        # Slow path: build a single-turn conversation from flat instruction/output fields.
        conversation = {"conversations": []}

        if system_prompt:
            conversation["conversations"].append({
                "from": "system",
                "value": system_prompt
            })

        instruction = entry.get(instruction_key, "")
        context     = entry.get(input_key, "") if input_key else ""
        user_value  = f"{instruction}\n\n{context}" if context else instruction

        conversation["conversations"].append({
            "from": "human",
            "value": user_value
        })

        conversation["conversations"].append({
            "from": "gpt",
            "value": entry.get(output_key, "")
        })

        # Preserve provenance/metadata fields (underscore-prefixed)
        for k, v in entry.items():
            if k.startswith("_"):
                conversation[k] = v

        sharegpt_data.append(conversation)

    return sharegpt_data


def from_alpaca(data: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Convert from Alpaca format to standard Q&A format.

    Utility function used by tools that need to re-ingest Alpaca-formatted
    data (e.g. datamix when mixing datasets of different formats).

    Args:
        data: Alpaca formatted data

    Returns:
        Standard Q&A format
    """
    qa_data = []
    for entry in data:
        qa_entry = {
            "question": entry["instruction"],
            "answer": entry["output"]
        }
        if entry.get("input"):
            qa_entry["input"] = entry["input"]
        qa_data.append(qa_entry)
    return qa_data


def to_chatml(data: List[Dict[str, Any]],
              instruction_key: str = "question",
              output_key: str = "answer",
              input_key: str = None,
              system_prompt: str = None) -> List[Dict[str, Any]]:
    """
    Convert data to ChatML format (OpenAI messages schema).

    Each entry becomes {"messages": [{"role": "...", "content": "..."}]}.
    System messages are included when *system_prompt* is provided or when the
    source entry already carries a system turn via the ShareGPT fast-path.
    """
    chatml_data = []
    for entry in data:
        # Canonical Trace object path
        if "_trace" in entry:
            from datacore.tools.schema import to_chatml_entry
            record = to_chatml_entry(entry["_trace"])
            for k, v in entry.items():
                if k.startswith("_") and k != "_trace":
                    record[k] = v
            chatml_data.append(record)
            continue

        # Already-serialized tool-bearing ChatML entry: pass through intact
        if is_tool_bearing(entry) and isinstance(entry.get("messages"), list):
            record = {"messages": list(entry["messages"])}
            if "tools" in entry:
                record["tools"] = entry["tools"]
            for k, v in entry.items():
                if k.startswith("_"):
                    record[k] = v
            chatml_data.append(record)
            continue

        # Cross-format tool-bearing ShareGPT -> ChatML (reconstruct tool_calls + tools[])
        if is_tool_bearing(entry) and isinstance(entry.get("conversations"), list):
            from datacore.tools.schema import sharegpt_entry_to_chatml
            record = sharegpt_entry_to_chatml(entry)
            chatml_data.append(record)
            continue

        # Fast path: full multi-turn conversation from a conversation-type source.
        if "_conversations" in entry:
            messages = []
            for turn in entry["_conversations"]:
                role_map = {"human": "user", "gpt": "assistant", "system": "system"}
                role = role_map.get(turn.get("from", ""), turn.get("from", ""))
                messages.append({"role": role, "content": turn.get("value", "")})
            record = {"messages": messages}
            if "_tools" in entry:
                record["tools"] = entry["_tools"]
            for k, v in entry.items():
                if k.startswith("_") and k not in ("_conversations", "_tools"):
                    record[k] = v
            chatml_data.append(record)
            continue

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        instruction = entry.get(instruction_key, "")
        context     = entry.get(input_key, "") if input_key else ""
        user_content = f"{instruction}\n\n{context}" if context else instruction
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": entry.get(output_key, "")})

        record = {"messages": messages}
        for k, v in entry.items():
            if k.startswith("_"):
                record[k] = v
        chatml_data.append(record)

    return chatml_data


def apply_output_format(
    data: List[Dict[str, Any]],
    output_format: str,
    instruction_key: str = "instruction",
    output_key: str = "output",
    input_key: str = None,
) -> tuple:
    """
    Convert data to the requested output format.

    Returns (converted_data, format_suffix) where format_suffix is the
    lowercase format name suitable for use in filenames.
    Falls back to Alpaca for any unrecognised format value.
    """
    if any(is_tool_bearing(e) for e in data) and output_format not in ("chatml", "sharegpt"):
        raise ValueError(
            f"Tool-calling traces require 'chatml' or 'sharegpt' output format (got '{output_format}')."
        )

    if output_format == "sharegpt":
        return (
            to_sharegpt(data, instruction_key=instruction_key, output_key=output_key, input_key=input_key),
            "sharegpt",
        )
    if output_format == "chatml":
        return (
            to_chatml(data, instruction_key=instruction_key, output_key=output_key, input_key=input_key),
            "chatml",
        )
    if output_format == "qa":
        # Pass-through when source already uses question/answer keys; otherwise
        # remap from instruction/output to question/answer while preserving
        # underscore-prefixed metadata.
        qa_data = []
        for entry in data:
            qa_entry = {
                "question": entry.get(instruction_key, entry.get("question", "")),
                "answer": entry.get(output_key, entry.get("answer", "")),
            }
            ctx = entry.get(input_key, "") if input_key else ""
            if ctx:
                qa_entry["input"] = ctx
            for k, v in entry.items():
                if k.startswith("_"):
                    qa_entry[k] = v
            qa_data.append(qa_entry)
        return (qa_data, "qa")
    return (
        to_alpaca(data, instruction_key=instruction_key, output_key=output_key, input_key=input_key),
        "alpaca",
    )


def extract_first_turn(entry: Dict[str, Any]) -> tuple:
    """
    Extract the first user/assistant message pair from an entry in any supported format.

    Handles ShareGPT (conversations[].from/value), ChatML (messages[].role/content),
    Alpaca (instruction/output), and Q&A (question/answer).

    Returns:
        (user_message, assistant_message) — either may be None if not found.
    """
    if "conversations" in entry:
        turns = entry["conversations"]
        first_human_idx = next(
            (i for i, t in enumerate(turns) if t.get("from") in ("human", "user")),
            None,
        )
        if first_human_idx is None:
            gpt_turns = [
                t for t in turns
                if t.get("from") in ("gpt", "assistant") and (t.get("value") or "").strip()
            ]
            return None, (gpt_turns[0]["value"] if gpt_turns else None)

        human = turns[first_human_idx]
        # Stop at the second human/user turn so multi-turn conversations pair
        # Turn 1's question with Turn 1's final assistant reply (not Turn N's).
        gpt_turns = []
        for t in turns[first_human_idx + 1:]:
            role = t.get("from")
            if role in ("human", "user"):
                break
            if role in ("gpt", "assistant") and (t.get("value") or "").strip():
                gpt_turns.append(t)
        gpt = gpt_turns[-1] if gpt_turns else None
        return human["value"], (gpt["value"] if gpt else None)

    if "messages" in entry:
        msgs = entry["messages"]
        first_user_idx = next(
            (i for i, m in enumerate(msgs) if m.get("role") == "user"),
            None,
        )
        if first_user_idx is None:
            final_asst = [
                m for m in msgs
                if m.get("role") == "assistant"
                and not m.get("tool_calls")
                and (m.get("content") or "").strip()
            ]
            if final_asst:
                asst_msg = final_asst[-1]
            else:
                any_asst = [
                    m for m in msgs
                    if m.get("role") == "assistant" and (m.get("content") or "").strip()
                ]
                asst_msg = any_asst[-1] if any_asst else None
            return None, (asst_msg["content"] if asst_msg else None)

        user_msg = msgs[first_user_idx]
        # Stop at the second user turn so multi-turn conversations pair Turn 1's
        # question with Turn 1's final assistant reply (not Turn N's).
        turn_msgs = []
        for m in msgs[first_user_idx + 1:]:
            if m.get("role") == "user":
                break
            turn_msgs.append(m)

        final_asst = [
            m for m in turn_msgs
            if m.get("role") == "assistant"
            and not m.get("tool_calls")
            and (m.get("content") or "").strip()
        ]
        if final_asst:
            asst_msg = final_asst[-1]
        else:
            any_asst = [
                m for m in turn_msgs
                if m.get("role") == "assistant" and (m.get("content") or "").strip()
            ]
            asst_msg = any_asst[-1] if any_asst else None
        return user_msg["content"], (asst_msg["content"] if asst_msg else None)

    user      = entry.get("instruction") or entry.get("question")
    assistant = entry.get("output") or entry.get("answer")
    return user, assistant


def detect_format(data: List[Dict[str, Any]]) -> str:
    """
    Detect the format of a dataset.

    Returns:
        Format name: "alpaca", "sharegpt", "chatml", "qa", or "unknown"
    """
    if not data:
        return "unknown"

    first_entry = data[0]

    # Check for Alpaca format
    if all(key in first_entry for key in ["instruction", "input", "output"]):
        return "alpaca"

    # Check for ShareGPT format
    if "conversations" in first_entry and isinstance(first_entry["conversations"], list):
        return "sharegpt"

    # Check for ChatML format (OpenAI messages schema)
    if "messages" in first_entry and isinstance(first_entry["messages"], list):
        msgs = first_entry["messages"]
        if msgs and isinstance(msgs[0], dict) and "role" in msgs[0] and (
            "content" in msgs[0] or "tool_calls" in msgs[0]
        ):
            return "chatml"

    # Check for Q&A format
    if "question" in first_entry and "answer" in first_entry:
        return "qa"

    return "unknown"