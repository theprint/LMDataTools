# datacore/tools/
"""
Tool-calling trace engine for agent-friendly fine-tuning datasets.

Phase 1 (this slice): the data contract.
  * schema.py   — canonical trace representation, validation, format serialization
  * registry.py — load tool definitions from tools.json (or a BYO toolset)

The synthesizer (LLM-driven trace generation) and the datacall.py transformer
build on top of this contract in later phases.
"""

from datacore.tools.schema import (
    ToolDefinition,
    ToolCall,
    ToolResult,
    Trace,
    validate_trace,
    to_chatml_entry,
    to_sharegpt_entry,
)
from datacore.tools.registry import get_tool, list_tools, load_toolset, all_tool_names

__all__ = [
    "ToolDefinition",
    "ToolCall",
    "ToolResult",
    "Trace",
    "validate_trace",
    "to_chatml_entry",
    "to_sharegpt_entry",
    "get_tool",
    "list_tools",
    "load_toolset",
    "all_tool_names",
]
