# datacore/tools/schema.py
"""
Canonical tool-calling trace representation + validation + format serialization.

Canonical internal form is ChatML-native (role-based messages), since ChatML is the
primary output target and the richest representation. A trace is:

    Trace(
        messages=[
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "",          # optional reasoning text
             "tool_calls": [                                # list ⇒ parallel calls
                 {"id": "call_1", "name": "web_search", "arguments": {...}},
                 {"id": "call_2", "name": "search_files", "arguments": {...}},
             ]},
            {"role": "tool", "tool_call_id": "call_1", "name": "web_search",  "content": "..."},
            {"role": "tool", "tool_call_id": "call_2", "name": "search_files", "content": "..."},
            {"role": "assistant", "content": "final answer using the results"},
        ],
        tools=[ToolDefinition, ...],   # the tools the assistant could see
        metadata={"_tool": "datacall", "_version": "2.0"},
    )

Multi-hop = repeated (assistant-tool_calls → tool results) groups before the final answer.

Serialization:
  * to_chatml_entry   — native OpenAI messages: assistant.tool_calls[] + role:"tool" + tools[]
  * to_sharegpt_entry — glaive/axolotl convention: parallel calls FLATTENED to sequential
                        function_call / observation pairs
Flat Alpaca / Q&A cannot represent traces and is intentionally unsupported here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Core dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ToolDefinition:
    """A callable tool the assistant may invoke. ``parameters`` is JSON Schema."""
    name: str
    description: str
    parameters: Dict[str, Any]
    domain: str = ""
    tags: List[str] = field(default_factory=list)

    def to_openai_schema(self) -> Dict[str, Any]:
        """Render as an OpenAI ``tools[]`` function entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @classmethod
    def from_dict(cls, name: str, raw: Dict[str, Any]) -> "ToolDefinition":
        return cls(
            name=name,
            description=raw.get("description", ""),
            parameters=raw.get("parameters", {"type": "object", "properties": {}}),
            domain=raw.get("domain", ""),
            tags=list(raw.get("tags", [])),
        )


@dataclass
class ToolCall:
    """A single tool invocation. ``arguments`` is a parsed dict (not a JSON string)."""
    id: str
    name: str
    arguments: Dict[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class ToolResult:
    """The (simulated) result returned for a ToolCall."""
    tool_call_id: str
    name: str
    content: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content,
        }


@dataclass
class Trace:
    """A full tool-calling conversation plus the tool catalog it was generated against."""
    messages: List[Dict[str, Any]]
    tools: List[ToolDefinition] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def tool_index(self) -> Dict[str, ToolDefinition]:
        return {t.name: t for t in self.tools}


# ---------------------------------------------------------------------------
# Lightweight JSON-Schema argument validation (no external dependency)
# ---------------------------------------------------------------------------

_JSON_PY_TYPES = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _type_ok(value: Any, json_type: str) -> bool:
    expected = _JSON_PY_TYPES.get(json_type)
    if expected is None:
        return True  # unknown type spec — don't block
    # bool is a subclass of int; keep "integer"/"number" from accepting True/False
    if json_type in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, expected)


def validate_arguments(arguments: Dict[str, Any], tool: ToolDefinition) -> List[str]:
    """Validate call arguments against a tool's JSON-Schema ``parameters``.

    Returns a list of human-readable error strings (empty ⇒ valid). Deliberately
    permissive: checks required keys and declared types, ignores extra keys.
    """
    errors: List[str] = []
    schema = tool.parameters or {}
    props = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []

    for req in required:
        if req not in arguments:
            errors.append(f"{tool.name}: missing required argument '{req}'")

    for key, value in arguments.items():
        spec = props.get(key)
        if not spec:
            continue  # undeclared arg — permitted
        json_type = spec.get("type")
        if json_type and not _type_ok(value, json_type):
            errors.append(
                f"{tool.name}: argument '{key}' expected {json_type}, "
                f"got {type(value).__name__}"
            )
            continue
        enum_values = spec.get("enum")
        if isinstance(enum_values, list) and value not in enum_values:
            errors.append(
                f"{tool.name}: argument '{key}' value {value!r} "
                f"not in allowed enum {enum_values}"
            )
        items_spec = spec.get("items")
        if json_type == "array" and isinstance(value, list) and isinstance(items_spec, dict):
            item_type = items_spec.get("type")
            item_enum = items_spec.get("enum")
            for idx, elem in enumerate(value):
                if item_type and not _type_ok(elem, item_type):
                    errors.append(
                        f"{tool.name}: argument '{key}[{idx}]' expected {item_type}, "
                        f"got {type(elem).__name__}"
                    )
                elif isinstance(item_enum, list) and elem not in item_enum:
                    errors.append(
                        f"{tool.name}: argument '{key}[{idx}]' value {elem!r} "
                        f"not in allowed enum {item_enum}"
                    )
    return errors


# ---------------------------------------------------------------------------
# Trace validation
# ---------------------------------------------------------------------------

def validate_trace(trace: Trace) -> Tuple[bool, List[str]]:
    """Structurally validate a trace. Returns ``(ok, errors)``.

    Checks:
      * roles are recognized
      * tool_call ids are unique
      * every called tool is declared in ``trace.tools``
      * arguments satisfy each tool's schema
      * every tool result references a real, preceding call id (ordering)
      * every call is answered exactly once
      * the trace ends on an assistant message with no pending calls
    """
    errors: List[str] = []
    tools = trace.tool_index()

    seen_call_ids: set[str] = set()
    answered: set[str] = set()
    pending: set[str] = set()  # calls emitted but not yet answered

    for idx, msg in enumerate(trace.messages):
        role = msg.get("role")
        if role not in ("user", "assistant", "tool", "system"):
            errors.append(f"msg[{idx}]: unrecognized role '{role}'")
            continue

        if role == "assistant" and msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                cid = call.get("id")
                name = call.get("name")
                if not cid:
                    errors.append(f"msg[{idx}]: tool_call missing 'id'")
                elif cid in seen_call_ids:
                    errors.append(f"msg[{idx}]: duplicate tool_call id '{cid}'")
                else:
                    seen_call_ids.add(cid)
                    pending.add(cid)
                if name not in tools:
                    errors.append(f"msg[{idx}]: tool '{name}' not declared in trace.tools")
                else:
                    errors.extend(validate_arguments(call.get("arguments", {}), tools[name]))

        elif role == "tool":
            cid = msg.get("tool_call_id")
            if cid not in seen_call_ids:
                errors.append(
                    f"msg[{idx}]: tool result references unknown/forward call id '{cid}'"
                )
            elif cid in answered:
                errors.append(f"msg[{idx}]: call id '{cid}' answered more than once")
            else:
                answered.add(cid)
                pending.discard(cid)

    unanswered = seen_call_ids - answered
    if unanswered:
        errors.append(f"tool_calls with no result: {sorted(unanswered)}")

    if trace.messages:
        last = trace.messages[-1]
        if not (last.get("role") == "assistant" and not last.get("tool_calls")):
            errors.append("trace must end on an assistant message with no pending tool_calls")

    return (len(errors) == 0, errors)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def _carry_metadata(target: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    """Copy underscore-prefixed provenance keys, matching formats.py convention."""
    for k, v in (metadata or {}).items():
        if k.startswith("_"):
            target[k] = v


def to_chatml_entry(trace: Trace) -> Dict[str, Any]:
    """Serialize to native OpenAI/ChatML messages with tool calls and a tools[] catalog."""
    messages: List[Dict[str, Any]] = []
    for msg in trace.messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            messages.append({
                "role": "assistant",
                "content": msg.get("content") or None,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            # HuggingFace chat templates (used by unsloth) expect a dict
                            # here, NOT a JSON string — the OpenAI wire format's
                            # stringified arguments cause errors/odd behavior in Transformers.
                            "arguments": call.get("arguments", {}),
                        },
                    }
                    for call in msg["tool_calls"]
                ],
            })
        elif role == "tool":
            messages.append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id"),
                "name": msg.get("name"),
                "content": msg.get("content", ""),
            })
        else:
            messages.append({"role": role, "content": msg.get("content", "")})

    entry: Dict[str, Any] = {
        "messages": messages,
        "tools": [t.to_openai_schema() for t in trace.tools],
    }
    _carry_metadata(entry, trace.metadata)
    return entry


def to_sharegpt_entry(trace: Trace) -> Dict[str, Any]:
    """Serialize to ShareGPT (glaive/axolotl) form.

    Parallel calls are FLATTENED to sequential ``function_call`` / ``observation``
    pairs in call order, because the ShareGPT convention is one-call-per-turn.
    The tool catalog is emitted as a JSON string in a top-level ``tools`` field.
    """
    # Map call id -> observation content for interleaving.
    results: Dict[str, str] = {
        m.get("tool_call_id"): m.get("content", "")
        for m in trace.messages if m.get("role") == "tool"
    }

    conversations: List[Dict[str, str]] = []
    for msg in trace.messages:
        role = msg.get("role")
        if role == "tool":
            continue  # consumed via interleaving below
        if role == "assistant" and msg.get("tool_calls"):
            if msg.get("content"):
                conversations.append({"from": "gpt", "value": msg["content"]})
            for call in msg["tool_calls"]:
                conversations.append({
                    "from": "function_call",
                    "value": json.dumps(
                        {"name": call["name"], "arguments": call.get("arguments", {})},
                        ensure_ascii=False,
                    ),
                })
                conversations.append({
                    "from": "observation",
                    "value": results.get(call["id"], ""),
                })
        else:
            role_map = {"user": "human", "assistant": "gpt", "system": "system"}
            conversations.append({"from": role_map.get(role, role), "value": msg.get("content", "")})

    entry: Dict[str, Any] = {
        "conversations": conversations,
        "tools": json.dumps([t.to_openai_schema() for t in trace.tools], ensure_ascii=False),
    }
    _carry_metadata(entry, trace.metadata)
    return entry
