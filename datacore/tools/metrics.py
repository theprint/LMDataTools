# datacore/tools/metrics.py
"""
Telemetry, error-signal detection, and dataset coverage summaries for
tool-calling trace synthesis (Phase 2.1).

Provides:
  * ``is_simulated_error_result()`` — distinguish simulated error/empty/failure
    tool observations from normal happy-path outputs.
  * ``ToolMetrics`` — thread-safe accumulator tracking entry pass rates, retries,
    failure reason buckets, per-tool call & success:failure ratios, intentional
    simulated errors, pattern distribution, and catalog coverage.
  * ``TOOL_STATS_PREFIX`` / ``format_tool_stats_line()`` / ``parse_tool_stats_line()``
    — compact stdout protocol mirroring ``TOKENS {prompt}/{completion}``.
  * ``summarize_dataset_traces()`` — compute pattern, coverage, and per-tool
    counts from already-serialized ChatML or ShareGPT datasets.
"""

from __future__ import annotations

import json
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from datacore.tools.schema import ToolDefinition, Trace

TOOL_STATS_PREFIX = "TOOL_STATS "

_KNOWN_PATTERNS: Tuple[str, ...] = (
    "single",
    "parallel",
    "multi_hop",
    "error_recovery",
    "no_tool",
)

_FAILURE_KEYS: Tuple[str, ...] = (
    "llm_error",
    "schema_error",
    "pattern_mismatch",
    "quality_error",
)

_ERROR_STATUS_VALUES = frozenset({
    "error",
    "failed",
    "fail",
    "not_found",
    "denied",
    "timeout",
})

_LIST_EMPTY_KEYS: Tuple[str, ...] = ("results", "matches", "rows", "items")

# Case-insensitive patterns matching genuine tool error / empty / failure outputs.
# Deliberately avoids matching bare "timeout" so normal docs/config mentions like
# "KB#12: default read timeout is 120s." or "LLM_TIMEOUT" are NOT flagged.
_ERROR_TEXT_RE = re.compile(
    r"(?:"
    r"\berror\s*:"
    r"|\bexception\s*:"
    r"|\btraceback\b"
    r"|\bfilenotfounderror\b"
    r"|\bpermissionerror\b"
    r"|\bsyntaxerror\b"
    r"|\bkeyerror\b"
    r"|\bvalueerror\b"
    r"|\btypeerror\b"
    r"|\bruntimeerror\b"
    r"|\benoent\b"
    r"|\beacces\b"
    r"|\beconnrefused\b"
    r"|\betimedout\b"
    r"|\btimed\s+out\b"
    r"|\bconnection\s+refused\b"
    r"|\bpermission\s+denied\b"
    r"|\baccess\s+denied\b"
    r"|\bunauthorized\b"
    r"|\bforbidden\b"
    r"|\bnot\s+found\b"
    r"|\bno\s+such\s+file\b"
    r"|\bdoes\s+not\s+exist\b"
    r"|\bno\s+results\b"
    r"|\bno\s+matches\b"
    r"|\b0\s+results\b"
    r"|\b0\s+matches\b"
    r"|\bnothing\s+found\b"
    r"|\bcannot\s+find\b"
    r"|\bcould\s+not\s+find\b"
    r"|\bfailed\s+to\b"
    r"|\brequest\s+failed\b"
    r"|\bcommand\s+failed\b"
    r"|\bquery\s+failed\b"
    r"|\bsyntax\s+error\b"
    r"|\binvalid\s+(?:syntax|argument|parameter|query|path|url|expression|input|request|format|json|sql|id)\b"
    r"|\bexit(?:_code|\s+code|\s+status)?\s*[:=]\s*[1-9]\d*"
    r"|\bhttp\s*(?:4\d\d|5\d\d)\b"
    r"|\bstatus(?:\s+code)?\s*[:=]\s*(?:4\d\d|5\d\d)\b"
    r")",
    re.IGNORECASE,
)


def is_simulated_error_result(content: str) -> bool:
    """Return True if a tool observation signals an error, empty result, or failure."""
    if content is None:
        return True
    text = str(content).strip()
    if not text or text in ("[]", "{}"):
        return True

    if text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                if data.get("error"):
                    return True
                if data.get("ok") is False or data.get("success") is False:
                    return True
                status = str(data.get("status", "")).strip().lower()
                if status in _ERROR_STATUS_VALUES:
                    return True
                exit_code = data.get("exit_code")
                if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0:
                    return True
                for key in _LIST_EMPTY_KEYS:
                    if key in data and data[key] == []:
                        return True
        except (json.JSONDecodeError, ValueError):
            pass

    return bool(_ERROR_TEXT_RE.search(text))


def format_tool_stats_line(stats: Dict[str, Any]) -> str:
    """Serialize a tool-stats summary dict as a single stdout protocol line."""
    return TOOL_STATS_PREFIX + json.dumps(stats, separators=(",", ":"), ensure_ascii=False)


def parse_tool_stats_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse a ``TOOL_STATS {...}`` stdout line into a dict, or return None."""
    if not isinstance(line, str) or not line.startswith(TOOL_STATS_PREFIX):
        return None
    payload = line[len(TOOL_STATS_PREFIX):].strip()
    if not payload:
        return None
    try:
        parsed = json.loads(payload)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _ratio_and_rate(succeeded: int, failed: int) -> Tuple[str, Optional[float]]:
    total = succeeded + failed
    rate = round(succeeded / total, 4) if total > 0 else None
    return f"{succeeded}:{failed}", rate


def _empty_tool_bucket() -> Dict[str, int]:
    return {
        "offered": 0,
        "called": 0,
        "succeeded": 0,
        "failed": 0,
        "simulated_errors": 0,
    }


def _extract_trace_calls(trace: Trace) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for msg in trace.messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                if isinstance(call, dict):
                    calls.append(call)
    return calls


def _name_in_errors(name: str, errors: List[str]) -> bool:
    if not name:
        return False
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    return any(pattern.search(err) for err in errors)


class ToolMetrics:
    """Thread-safe accumulator for tool-calling synthesis quality & coverage."""

    def __init__(self, catalog: Optional[List[ToolDefinition]] = None):
        self._lock = threading.Lock()
        seen: set[str] = set()
        self.catalog_names: List[str] = []
        for tool in catalog or []:
            if tool.name not in seen:
                seen.add(tool.name)
                self.catalog_names.append(tool.name)

        self._entries_attempted = 0
        self._entries_succeeded = 0
        self._entries_failed = 0
        self._first_try_passes = 0
        self._total_retries = 0
        self._total_tools_offered = 0
        self._succeeded_offered_slots = 0
        self._succeeded_unused_slots = 0
        self._calls_succeeded = 0
        self._calls_failed = 0
        self._failure_reasons: Dict[str, int] = {k: 0 for k in _FAILURE_KEYS}
        self._patterns: Dict[str, int] = {p: 0 for p in _KNOWN_PATTERNS}
        self._per_tool: Dict[str, Dict[str, int]] = {
            name: _empty_tool_bucket() for name in self.catalog_names
        }

    def _ensure_tool(self, name: str) -> Dict[str, int]:
        key = name or "<unnamed>"
        bucket = self._per_tool.get(key)
        if bucket is None:
            bucket = _empty_tool_bucket()
            self._per_tool[key] = bucket
        return bucket

    def record_attempt_failure(
        self,
        trace: Optional[Trace],
        schema_errors: List[str],
        pattern_errors: List[str],
        quality_errors: List[str],
        llm_error: bool = False,
    ) -> None:
        """Record a rejected or errored synthesis attempt."""
        with self._lock:
            if llm_error:
                self._failure_reasons["llm_error"] += 1
            if schema_errors:
                self._failure_reasons["schema_error"] += 1
            if pattern_errors:
                self._failure_reasons["pattern_mismatch"] += 1
            if quality_errors:
                self._failure_reasons["quality_error"] += 1

            if trace is None:
                return

            calls = _extract_trace_calls(trace)
            if not calls:
                return

            # When schema errors pinpoint specific tools and there are no
            # whole-trace pattern/quality errors, attribute failures only to
            # those offending calls; otherwise attribute to all calls in the
            # rejected trace so sum(per_tool.failed) == calls.failed always holds.
            failed_calls: List[Dict[str, Any]]
            if schema_errors and not pattern_errors and not quality_errors:
                matched = [
                    c for c in calls if _name_in_errors(str(c.get("name") or ""), schema_errors)
                ]
                failed_calls = matched if matched else calls
            else:
                failed_calls = calls

            for call in failed_calls:
                name = str(call.get("name") or "<unnamed>")
                self._ensure_tool(name)["failed"] += 1
                self._calls_failed += 1

    def record_entry_outcome(
        self,
        offered_tools: List[ToolDefinition],
        trace: Optional[Trace],
        pattern: str,
        attempts_used: int,
    ) -> None:
        """Record the final outcome for a single dataset entry."""
        with self._lock:
            self._entries_attempted += 1
            self._total_retries += max(0, int(attempts_used) - 1)
            self._total_tools_offered += len(offered_tools)

            offered_set = {t.name for t in offered_tools}
            for name in offered_set:
                self._ensure_tool(name)["offered"] += 1

            if trace is None:
                self._entries_failed += 1
                return

            self._entries_succeeded += 1
            if attempts_used == 1:
                self._first_try_passes += 1
            self._patterns[pattern] = self._patterns.get(pattern, 0) + 1

            called_set: set[str] = set()
            for call in _extract_trace_calls(trace):
                name = str(call.get("name") or "<unnamed>")
                called_set.add(name)
                bucket = self._ensure_tool(name)
                bucket["called"] += 1
                bucket["succeeded"] += 1
                self._calls_succeeded += 1

            for msg in trace.messages:
                if msg.get("role") == "tool" and is_simulated_error_result(msg.get("content", "")):
                    name = str(msg.get("name") or "<unnamed>")
                    self._ensure_tool(name)["simulated_errors"] += 1

            self._succeeded_offered_slots += len(offered_set)
            self._succeeded_unused_slots += len(offered_set - called_set)

    def to_dict(self) -> Dict[str, Any]:
        """Build the final serializable ``tool_stats`` dictionary."""
        with self._lock:
            attempted = self._entries_attempted
            succeeded = self._entries_succeeded
            failed = self._entries_failed

            calls_ratio, calls_rate = _ratio_and_rate(self._calls_succeeded, self._calls_failed)

            per_tool_out: Dict[str, Dict[str, Any]] = {}
            sorted_items = sorted(
                self._per_tool.items(),
                key=lambda kv: (-kv[1]["called"], kv[0]),
            )
            for name, counts in sorted_items:
                t_ratio, t_rate = _ratio_and_rate(counts["succeeded"], counts["failed"])
                per_tool_out[name] = {
                    "offered": counts["offered"],
                    "called": counts["called"],
                    "succeeded": counts["succeeded"],
                    "failed": counts["failed"],
                    "success_failure_ratio": t_ratio,
                    "success_rate": t_rate,
                    "simulated_errors": counts["simulated_errors"],
                }

            catalog_set = set(self.catalog_names)
            tools_used = sum(
                1 for name in catalog_set if self._per_tool.get(name, {}).get("called", 0) > 0
            )
            tools_unused = sorted(
                name for name in catalog_set if self._per_tool.get(name, {}).get("called", 0) == 0
            )

            return {
                "entries": {
                    "attempted": attempted,
                    "succeeded": succeeded,
                    "failed": failed,
                    "success_rate": round(succeeded / attempted, 4) if attempted > 0 else None,
                    "first_try_pass_rate": (
                        round(self._first_try_passes / attempted, 4) if attempted > 0 else None
                    ),
                    "total_retries": self._total_retries,
                    "failure_reasons": dict(self._failure_reasons),
                },
                "calls": {
                    "succeeded": self._calls_succeeded,
                    "failed": self._calls_failed,
                    "success_failure_ratio": calls_ratio,
                    "success_rate": calls_rate,
                },
                "per_tool": per_tool_out,
                "patterns": dict(self._patterns),
                "coverage": {
                    "catalog_size": len(catalog_set),
                    "tools_used": tools_used,
                    "tools_unused": tools_unused,
                    "avg_tools_offered": (
                        round(self._total_tools_offered / attempted, 2) if attempted > 0 else 0.0
                    ),
                    "avg_calls_per_trace": (
                        round(self._calls_succeeded / succeeded, 2) if succeeded > 0 else 0.0
                    ),
                    "distractor_ignore_rate": (
                        round(self._succeeded_unused_slots / self._succeeded_offered_slots, 4)
                        if self._succeeded_offered_slots > 0
                        else None
                    ),
                },
            }

    def to_state(self) -> Dict[str, Any]:
        """Serialize raw counters for checkpoint resume."""
        with self._lock:
            return {
                "catalog_names": list(self.catalog_names),
                "entries_attempted": self._entries_attempted,
                "entries_succeeded": self._entries_succeeded,
                "entries_failed": self._entries_failed,
                "first_try_passes": self._first_try_passes,
                "total_retries": self._total_retries,
                "total_tools_offered": self._total_tools_offered,
                "succeeded_offered_slots": self._succeeded_offered_slots,
                "succeeded_unused_slots": self._succeeded_unused_slots,
                "calls_succeeded": self._calls_succeeded,
                "calls_failed": self._calls_failed,
                "failure_reasons": dict(self._failure_reasons),
                "patterns": dict(self._patterns),
                "per_tool": {k: dict(v) for k, v in self._per_tool.items()},
            }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Restore raw counters from a saved checkpoint state dict."""
        if not isinstance(state, dict):
            return
        with self._lock:
            if not self.catalog_names and isinstance(state.get("catalog_names"), list):
                self.catalog_names = [str(n) for n in state["catalog_names"]]

            self._entries_attempted = int(state.get("entries_attempted", 0))
            self._entries_succeeded = int(state.get("entries_succeeded", 0))
            self._entries_failed = int(state.get("entries_failed", 0))
            self._first_try_passes = int(state.get("first_try_passes", 0))
            self._total_retries = int(state.get("total_retries", 0))
            self._total_tools_offered = int(state.get("total_tools_offered", 0))
            self._succeeded_offered_slots = int(state.get("succeeded_offered_slots", 0))
            self._succeeded_unused_slots = int(state.get("succeeded_unused_slots", 0))
            self._calls_succeeded = int(state.get("calls_succeeded", 0))
            self._calls_failed = int(state.get("calls_failed", 0))

            loaded_failures = state.get("failure_reasons") or {}
            self._failure_reasons = {
                k: int(loaded_failures.get(k, 0)) for k in _FAILURE_KEYS
            }
            for k, v in loaded_failures.items():
                if k not in self._failure_reasons:
                    self._failure_reasons[k] = int(v)

            loaded_patterns = state.get("patterns") or {}
            self._patterns = {p: int(loaded_patterns.get(p, 0)) for p in _KNOWN_PATTERNS}
            for k, v in loaded_patterns.items():
                if k not in self._patterns:
                    self._patterns[k] = int(v)

            self._per_tool = {name: _empty_tool_bucket() for name in self.catalog_names}
            for name, counts in (state.get("per_tool") or {}).items():
                if not isinstance(counts, dict):
                    continue
                bucket = self._ensure_tool(str(name))
                for field_name in _empty_tool_bucket():
                    bucket[field_name] = int(counts.get(field_name, 0))


def _extract_declared_tool_names(raw_tools: Any) -> List[str]:
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except (json.JSONDecodeError, ValueError):
            return []
    if not isinstance(raw_tools, list):
        return []
    names: List[str] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("function"), dict) and item["function"].get("name"):
            names.append(str(item["function"]["name"]))
        elif item.get("name"):
            names.append(str(item["name"]))
    return names


def summarize_dataset_traces(
    entries: List[Dict[str, Any]],
    catalog: Optional[List[ToolDefinition]] = None,
) -> Dict[str, Any]:
    """Summarize pattern counts, per-tool usage, and coverage for a dataset."""
    per_tool: Dict[str, Dict[str, int]] = {}
    patterns: Dict[str, int] = {p: 0 for p in _KNOWN_PATTERNS}
    catalog_names: set[str] = {t.name for t in catalog} if catalog else set()

    def _bucket(name: str) -> Dict[str, int]:
        key = name or "<unnamed>"
        if key not in per_tool:
            per_tool[key] = {"offered": 0, "called": 0, "simulated_errors": 0}
        return per_tool[key]

    for name in catalog_names:
        _bucket(name)

    total_offered = 0
    total_calls = 0
    unused_slots = 0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        offered_names = _extract_declared_tool_names(entry.get("tools"))
        offered_set = set(offered_names)
        if not catalog:
            catalog_names.update(offered_set)
        total_offered += len(offered_set)
        for name in offered_set:
            _bucket(name)["offered"] += 1

        called_set: set[str] = set()
        if isinstance(entry.get("messages"), list):
            for msg in entry["messages"]:
                if not isinstance(msg, dict):
                    continue
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        tname = str(fn.get("name") or "<unnamed>")
                        called_set.add(tname)
                        _bucket(tname)["called"] += 1
                        total_calls += 1
                elif msg.get("role") == "tool" and is_simulated_error_result(msg.get("content", "")):
                    tname = str(msg.get("name") or "<unnamed>")
                    _bucket(tname)["simulated_errors"] += 1
        elif isinstance(entry.get("conversations"), list):
            last_fn_name = "<unnamed>"
            for turn in entry["conversations"]:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("from")
                if role == "function_call":
                    try:
                        payload = json.loads(turn.get("value", "{}"))
                        last_fn_name = str(payload.get("name") or "<unnamed>")
                    except (json.JSONDecodeError, ValueError, AttributeError):
                        last_fn_name = "<unnamed>"
                    called_set.add(last_fn_name)
                    _bucket(last_fn_name)["called"] += 1
                    total_calls += 1
                elif role == "observation" and is_simulated_error_result(turn.get("value", "")):
                    _bucket(last_fn_name)["simulated_errors"] += 1

        unused_slots += len(offered_set - called_set)

        pat = entry.get("_pattern")
        if pat:
            patterns[pat] = patterns.get(pat, 0) + 1

    count = len(entries)
    tools_used = sum(1 for name in catalog_names if per_tool.get(name, {}).get("called", 0) > 0)
    tools_unused = sorted(name for name in catalog_names if per_tool.get(name, {}).get("called", 0) == 0)

    sorted_per_tool = dict(
        sorted(per_tool.items(), key=lambda kv: (-kv[1]["called"], kv[0]))
    )

    return {
        "total_entries": count,
        "total_calls": total_calls,
        "patterns": patterns,
        "per_tool": sorted_per_tool,
        "coverage": {
            "catalog_size": len(catalog_names),
            "tools_used": tools_used,
            "tools_unused": tools_unused,
            "avg_tools_offered": round(total_offered / count, 2) if count > 0 else 0.0,
            "avg_calls_per_trace": round(total_calls / count, 2) if count > 0 else 0.0,
            "distractor_ignore_rate": (
                round(unused_slots / total_offered, 4) if total_offered > 0 else None
            ),
        },
    }
