# datacore/tools/
"""
Tool-calling trace engine for agent-friendly fine-tuning datasets.

Modules:
  * schema.py      — canonical trace representation, validation, format serialization
  * registry.py    — load tool definitions from tools.json (or a BYO toolset)
  * metrics.py     — run telemetry, simulated-error detection, dataset coverage summaries
  * synthesizer.py — LLM-driven trace generation with distractors, retries, and toolset synthesis
  * verify.py      — dataset validation, chat-template dry-run checks, and model eval harness
"""

from datacore.tools.schema import (
    ToolDefinition,
    ToolCall,
    ToolResult,
    Trace,
    validate_trace,
    to_chatml_entry,
    to_sharegpt_entry,
    chatml_entry_to_sharegpt,
    sharegpt_entry_to_chatml,
)
from datacore.tools.registry import get_tool, list_tools, load_toolset, all_tool_names
from datacore.tools.metrics import (
    ToolMetrics,
    is_simulated_error_result,
    format_tool_stats_line,
    parse_tool_stats_line,
    summarize_dataset_traces,
)
from datacore.tools.synthesizer import (
    PATTERNS,
    DEFAULT_PATTERN_WEIGHTS,
    TraceSynthesizer,
    select_tools_for_prompt,
    synthesize_toolset,
    resolve_catalog,
    plan_to_trace,
    check_pattern_conformance,
    check_trace_quality,
)
from datacore.tools.verify import check_dataset, eval_model_on_dataset

__all__ = [
    "ToolDefinition",
    "ToolCall",
    "ToolResult",
    "Trace",
    "validate_trace",
    "to_chatml_entry",
    "to_sharegpt_entry",
    "chatml_entry_to_sharegpt",
    "sharegpt_entry_to_chatml",
    "get_tool",
    "list_tools",
    "load_toolset",
    "all_tool_names",
    "ToolMetrics",
    "is_simulated_error_result",
    "format_tool_stats_line",
    "parse_tool_stats_line",
    "summarize_dataset_traces",
    "PATTERNS",
    "DEFAULT_PATTERN_WEIGHTS",
    "TraceSynthesizer",
    "select_tools_for_prompt",
    "synthesize_toolset",
    "resolve_catalog",
    "plan_to_trace",
    "check_pattern_conformance",
    "check_trace_quality",
    "check_dataset",
    "eval_model_on_dataset",
]
