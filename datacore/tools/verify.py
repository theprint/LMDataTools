# datacore/tools/verify.py
"""
Dataset validation, chat-template dry-run checking, and post-training tool-calling
evaluation harness (Phase 2.1).

CLI usage:
    python -m datacore.tools.verify check <dataset.json> [--tokenizer <hf_id>] [--output <report.json>]
    python -m datacore.tools.verify eval <eval.json> --base-url <url> --model <model> [--api-key <key>] [--max-samples N] [--concurrency N] [--output <report.json>]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from datacore.tools.metrics import summarize_dataset_traces
from datacore.tools.schema import ToolDefinition, Trace, validate_arguments, validate_trace
from datacore.tools.synthesizer import check_pattern_conformance, check_trace_quality


# ---------------------------------------------------------------------------
# Tool / trace parsing helpers
# ---------------------------------------------------------------------------

def _parse_tools_list(raw_tools: Any) -> Tuple[List[ToolDefinition], List[str]]:
    """Parse OpenAI-style ``tools[]`` (list or JSON string) into ``ToolDefinition``s."""
    errors: List[str] = []
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except (json.JSONDecodeError, ValueError) as exc:
            return [], [f"tools JSON string could not be parsed: {exc}"]

    if not isinstance(raw_tools, list) or not raw_tools:
        return [], ["entry must declare a non-empty 'tools' array"]

    defs: List[ToolDefinition] = []
    for idx, item in enumerate(raw_tools):
        if not isinstance(item, dict):
            errors.append(f"tools[{idx}] must be an object")
            continue
        if isinstance(item.get("function"), dict):
            fn = item["function"]
            name = fn.get("name")
            desc = fn.get("description", "")
            params = fn.get("parameters")
        else:
            name = item.get("name")
            desc = item.get("description", "")
            params = item.get("parameters")

        if not name or not isinstance(name, str):
            errors.append(f"tools[{idx}] missing valid function 'name'")
            continue
        if not isinstance(params, dict) or params.get("type") != "object":
            errors.append(f"tools[{idx}] ('{name}') parameters must be a JSON Schema object")
            continue
        defs.append(
            ToolDefinition(
                name=name,
                description=str(desc or ""),
                parameters=params,
                domain=str(item.get("domain") or ""),
                tags=list(item.get("tags") or []),
            )
        )
    return defs, errors


def _chatml_entry_to_trace(
    entry: Dict[str, Any],
    tools: List[ToolDefinition],
) -> Tuple[Optional[Trace], List[str], List[str], List[str]]:
    """Convert a serialized ChatML entry back into a ``Trace``.

    Returns ``(trace, errors, called_tool_names, observation_prefixes)``.
    """
    errors: List[str] = []
    raw_messages = entry.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return None, ["entry must have a non-empty 'messages' list"], [], []

    canonical: List[Dict[str, Any]] = []
    called_names: List[str] = []
    obs_prefixes: List[str] = []

    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            errors.append(f"messages[{idx}] must be an object")
            continue
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            raw_calls = msg["tool_calls"]
            if not isinstance(raw_calls, list):
                errors.append(f"messages[{idx}]: tool_calls must be a list")
                continue
            parsed_calls: List[Dict[str, Any]] = []
            for c_idx, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    errors.append(f"messages[{idx}].tool_calls[{c_idx}] must be an object")
                    continue
                cid = tc.get("id")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = fn.get("name")
                args = fn.get("arguments")
                if not isinstance(args, dict):
                    errors.append(
                        f"messages[{idx}].tool_calls[{c_idx}] ('{name}'): "
                        f"function.arguments must be a dict (not {type(args).__name__})"
                    )
                    args = {}
                if name:
                    called_names.append(str(name))
                parsed_calls.append({"id": cid, "name": name, "arguments": args})
            canonical.append({
                "role": "assistant",
                "content": msg.get("content") or "",
                "tool_calls": parsed_calls,
            })
        elif role == "tool":
            content = str(msg.get("content") or "")
            snippet = content.strip()
            if snippet:
                obs_prefixes.append(snippet[:24])
            canonical.append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id"),
                "name": msg.get("name"),
                "content": content,
            })
        else:
            canonical.append({
                "role": role,
                "content": msg.get("content") if msg.get("content") is not None else "",
            })

    metadata = {k: v for k, v in entry.items() if k.startswith("_")}
    return Trace(messages=canonical, tools=tools, metadata=metadata), errors, called_names, obs_prefixes


def _validate_sharegpt_entry(entry: Dict[str, Any], tools: List[ToolDefinition]) -> List[str]:
    errors: List[str] = []
    convs = entry.get("conversations")
    if not isinstance(convs, list) or not convs:
        return ["entry must have a non-empty 'conversations' list"]

    tool_map = {t.name: t for t in tools}
    i = 0
    while i < len(convs):
        turn = convs[i]
        if not isinstance(turn, dict):
            errors.append(f"conversations[{i}] must be an object")
            i += 1
            continue
        role = turn.get("from")
        if role == "function_call":
            raw_val = turn.get("value", "")
            try:
                payload = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"conversations[{i}]: function_call value is not valid JSON ({exc})")
                payload = None
            if isinstance(payload, dict):
                name = payload.get("name")
                args = payload.get("arguments")
                if not name or name not in tool_map:
                    errors.append(f"conversations[{i}]: undeclared tool '{name}'")
                if not isinstance(args, dict):
                    errors.append(
                        f"conversations[{i}]: function_call arguments must be a dict "
                        f"(got {type(args).__name__})"
                    )
                elif name in tool_map:
                    errors.extend(validate_arguments(args, tool_map[name]))
            else:
                if payload is not None:
                    errors.append(f"conversations[{i}]: function_call JSON must be an object")

            if i + 1 >= len(convs) or convs[i + 1].get("from") != "observation":
                errors.append(
                    f"conversations[{i}]: function_call must be immediately followed by an observation"
                )
        i += 1

    last = convs[-1]
    if not (
        isinstance(last, dict)
        and last.get("from") == "gpt"
        and str(last.get("value") or "").strip()
    ):
        errors.append("conversations must end on a non-empty 'gpt' turn")

    return errors


# ---------------------------------------------------------------------------
# Dataset & Chat-Template Verifier
# ---------------------------------------------------------------------------

def _load_tokenizer(tokenizer_id: str) -> Any:
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for --tokenizer dry-run checks "
            "(install with: pip install transformers)."
        ) from exc
    return AutoTokenizer.from_pretrained(tokenizer_id)


def check_dataset(
    entries: List[Dict[str, Any]],
    tokenizer_id: Optional[str] = None,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Validate serialized ChatML/ShareGPT tool-calling entries and optional chat template."""
    tok = tokenizer
    if tok is None and tokenizer_id:
        tok = _load_tokenizer(tokenizer_id)

    total = len(entries)
    valid_entries = 0
    error_records: List[Dict[str, Any]] = []

    template_checked = 0
    template_passed = 0
    template_failed = 0
    template_errors: List[Dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        entry_errors: List[str] = []
        if not isinstance(entry, dict):
            error_records.append({"index": idx, "errors": ["entry must be a JSON object"]})
            continue

        tools, tool_errors = _parse_tools_list(entry.get("tools"))
        entry_errors.extend(tool_errors)

        called_names: List[str] = []
        obs_prefixes: List[str] = []
        is_chatml = isinstance(entry.get("messages"), list)
        is_sharegpt = isinstance(entry.get("conversations"), list)

        if is_chatml:
            trace, parse_errors, called_names, obs_prefixes = _chatml_entry_to_trace(entry, tools)
            entry_errors.extend(parse_errors)
            if trace is not None and not tool_errors:
                _, struct_errors = validate_trace(trace)
                entry_errors.extend(struct_errors)
                entry_errors.extend(check_trace_quality(trace))
                pat = entry.get("_pattern")
                if pat:
                    entry_errors.extend(check_pattern_conformance(trace, str(pat)))
        elif is_sharegpt:
            entry_errors.extend(_validate_sharegpt_entry(entry, tools))
        else:
            entry_errors.append("entry must contain either 'messages' (ChatML) or 'conversations' (ShareGPT)")

        if entry_errors:
            error_records.append({"index": idx, "errors": entry_errors})
        else:
            valid_entries += 1

        # Optional chat-template dry-run (ChatML entries only)
        if tok is not None and is_chatml and not tool_errors:
            template_checked += 1
            t_errs: List[str] = []
            try:
                rendered = tok.apply_chat_template(
                    entry["messages"],
                    tools=entry["tools"],
                    tokenize=False,
                )
            except Exception as exc:  # noqa: BLE001
                rendered = ""
                t_errs.append(f"apply_chat_template raised {type(exc).__name__}: {exc}")

            if not t_errs:
                if not isinstance(rendered, str) or not rendered.strip():
                    t_errs.append("apply_chat_template returned empty output")
                else:
                    declared_names = [t.name for t in tools]
                    if declared_names and not any(name in rendered for name in declared_names):
                        t_errs.append("rendered prompt dropped all declared tool definitions")
                    for cname in called_names:
                        if cname not in rendered:
                            t_errs.append(f"rendered prompt missing called tool '{cname}'")
                    for prefix in obs_prefixes:
                        if prefix not in rendered:
                            t_errs.append(
                                f"rendered prompt missing tool observation starting with {prefix!r}"
                            )

            if t_errs:
                template_failed += 1
                template_errors.append({"index": idx, "errors": t_errs})
            else:
                template_passed += 1

    invalid_entries = total - valid_entries
    return {
        "total_entries": total,
        "valid_entries": valid_entries,
        "invalid_entries": invalid_entries,
        "valid_rate": round(valid_entries / total, 4) if total > 0 else None,
        "errors": error_records,
        "template_check": {
            "enabled": tok is not None,
            "tokenizer": tokenizer_id or (type(tok).__name__ if tok is not None else None),
            "checked": template_checked,
            "passed": template_passed,
            "failed": template_failed,
            "errors": template_errors,
        },
        "stats": summarize_dataset_traces(entries),
    }


# ---------------------------------------------------------------------------
# Post-Training Evaluation Runner
# ---------------------------------------------------------------------------

def _extract_eval_case(
    entry: Dict[str, Any],
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[ToolDefinition], List[Dict[str, Any]]]]:
    """Extract ``(prompt_messages, raw_tools, tool_defs, expected_first_calls)``."""
    if not isinstance(entry, dict):
        return None
    raw_messages = entry.get("messages")
    raw_tools = entry.get("tools")
    if not isinstance(raw_messages, list) or not isinstance(raw_tools, list):
        return None

    tool_defs, tool_errors = _parse_tools_list(raw_tools)
    if tool_errors:
        return None

    # Prompt prefix through the first user turn
    prompt_messages: List[Dict[str, Any]] = []
    user_idx = None
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            continue
        prompt_messages.append({"role": msg.get("role"), "content": msg.get("content", "")})
        if msg.get("role") == "user":
            user_idx = idx
            break
    if user_idx is None:
        return None

    # Expected first assistant turn's tool calls (empty list for no_tool)
    expected_calls: List[Dict[str, Any]] = []
    for msg in raw_messages[user_idx + 1:]:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                expected_calls.append({
                    "name": str(fn.get("name") or ""),
                    "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), dict) else {},
                })
            break

    return prompt_messages, raw_tools, tool_defs, expected_calls


def _make_openai_caller(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
) -> Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], List[Dict[str, Any]]]:
    from openai import OpenAI

    key = api_key or os.getenv("LLM_API_KEY") or "lm-studio"
    client = OpenAI(base_url=base_url, api_key=key)

    def _call(
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            temperature=0.0,
        )
        msg = resp.choices[0].message
        out: List[Dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = tc.function
            raw_args = getattr(fn, "arguments", "{}")
            invalid_json = False
            if isinstance(raw_args, dict):
                args: Any = raw_args
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                    if isinstance(parsed, dict):
                        args = parsed
                    else:
                        args = parsed
                        invalid_json = True
                except (json.JSONDecodeError, ValueError):
                    args = raw_args
                    invalid_json = True
            else:
                args = raw_args
                invalid_json = True
            entry: Dict[str, Any] = {"name": str(fn.name or ""), "arguments": args}
            if invalid_json:
                entry["_invalid_json"] = True
            out.append(entry)
        return out

    return _call


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def eval_model_on_dataset(
    entries: List[Dict[str, Any]],
    call_fn: Optional[Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_samples: Optional[int] = None,
    concurrency: int = 4,
) -> Dict[str, Any]:
    """Replay held-out ChatML entries against a model and score tool-calling accuracy."""
    cases = [c for c in (_extract_eval_case(e) for e in entries) if c is not None]
    if max_samples is not None and max_samples > 0:
        cases = cases[:max_samples]

    if call_fn is None:
        if not base_url or not model:
            raise ValueError("Provide either call_fn or both base_url and model.")
        call_fn = _make_openai_caller(base_url=base_url, model=model, api_key=api_key)

    def _run_case(
        case: Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[ToolDefinition], List[Dict[str, Any]]],
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        prompt_messages, raw_tools, _, _ = case
        try:
            preds = call_fn(prompt_messages, raw_tools)
            return list(preds or []), None
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"

    workers = max(1, int(concurrency))
    if workers == 1 or len(cases) <= 1:
        outcomes = [_run_case(c) for c in cases]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            outcomes = list(ex.map(_run_case, cases))

    api_errors = 0
    tp = fp = tn = fn = 0
    sel_eval = sel_exact = sel_primary = 0
    total_pred_calls = valid_pred_calls = invalid_pred_calls = 0
    par_eval = par_triggered = par_exact = 0
    per_tool: Dict[str, Dict[str, int]] = {}

    def _tool_bucket(name: str) -> Dict[str, int]:
        key = name or "<unnamed>"
        if key not in per_tool:
            per_tool[key] = {
                "expected": 0,
                "predicted": 0,
                "matched": 0,
                "schema_valid": 0,
                "schema_invalid": 0,
            }
        return per_tool[key]

    for (_, _, tool_defs, expected_calls), (preds, err) in zip(cases, outcomes):
        if err is not None or preds is None:
            api_errors += 1
            continue

        tool_map = {t.name: t for t in tool_defs}
        exp_names = [c["name"] for c in expected_calls]
        pred_names = [str(c.get("name") or "") for c in preds]

        exp_called = len(expected_calls) > 0
        pred_called = len(preds) > 0
        if exp_called and pred_called:
            tp += 1
        elif not exp_called and pred_called:
            fp += 1
        elif not exp_called and not pred_called:
            tn += 1
        else:
            fn += 1

        exp_counter = Counter(exp_names)
        pred_counter = Counter(pred_names)
        for name, cnt in exp_counter.items():
            _tool_bucket(name)["expected"] += cnt
        for name, cnt in pred_counter.items():
            _tool_bucket(name)["predicted"] += cnt
        for name in exp_counter.keys() & pred_counter.keys():
            _tool_bucket(name)["matched"] += min(exp_counter[name], pred_counter[name])

        if exp_called:
            sel_eval += 1
            if exp_counter == pred_counter:
                sel_exact += 1
            if pred_names and pred_names[0] in exp_counter:
                sel_primary += 1

        if len(expected_calls) >= 2:
            par_eval += 1
            if len(preds) >= 2:
                par_triggered += 1
            if exp_counter == pred_counter:
                par_exact += 1

        for call in preds:
            total_pred_calls += 1
            cname = str(call.get("name") or "")
            cargs = call.get("arguments")
            bucket = _tool_bucket(cname)
            ok = False
            if (
                not call.get("_invalid_json")
                and cname in tool_map
                and isinstance(cargs, dict)
                and not validate_arguments(cargs, tool_map[cname])
            ):
                ok = True
            if ok:
                valid_pred_calls += 1
                bucket["schema_valid"] += 1
            else:
                invalid_pred_calls += 1
                bucket["schema_invalid"] += 1

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1: Optional[float]
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    else:
        f1 = 0.0 if (tp + fp + fn) > 0 else None

    return {
        "total_evaluated": len(cases) - api_errors,
        "api_errors": api_errors,
        "call_vs_decline": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": _safe_div(tp + tn, tp + fp + tn + fn),
        },
        "tool_selection": {
            "evaluated": sel_eval,
            "exact_match": sel_exact,
            "exact_match_rate": _safe_div(sel_exact, sel_eval),
            "primary_match": sel_primary,
            "primary_match_rate": _safe_div(sel_primary, sel_eval),
        },
        "arguments": {
            "total_predicted_calls": total_pred_calls,
            "valid_calls": valid_pred_calls,
            "invalid_calls": invalid_pred_calls,
            "schema_valid_rate": _safe_div(valid_pred_calls, total_pred_calls),
        },
        "parallel": {
            "evaluated": par_eval,
            "parallel_triggered": par_triggered,
            "parallel_trigger_rate": _safe_div(par_triggered, par_eval),
            "exact_parallel_match": par_exact,
            "exact_parallel_match_rate": _safe_div(par_exact, par_eval),
        },
        "per_tool": dict(sorted(per_tool.items(), key=lambda kv: (-kv[1]["expected"], kv[0]))),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_entries(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        if path.lower().endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of entries in {path}.")
    return data


def _write_report(report: Dict[str, Any], output_path: Optional[str]) -> None:
    if output_path:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Report written to {output_path}")


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if isinstance(val, (int, float)) else "n/a"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m datacore.tools.verify",
        description="Validate tool-calling datasets, check chat templates, and evaluate models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Validate dataset schema, quality, and optional chat template.")
    check_p.add_argument("dataset", help="Path to a ChatML or ShareGPT .json/.jsonl file.")
    check_p.add_argument("--tokenizer", default=None, help="Optional Hugging Face tokenizer ID for apply_chat_template dry-run.")
    check_p.add_argument("--output", default=None, help="Optional path to write JSON report.")

    eval_p = sub.add_parser("eval", help="Replay a held-out ChatML eval file against an OpenAI-compatible endpoint.")
    eval_p.add_argument("dataset", help="Path to a ChatML eval .json/.jsonl file.")
    eval_p.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL.")
    eval_p.add_argument("--model", required=True, help="Model ID to evaluate.")
    eval_p.add_argument("--api-key", default=None, help="API key (defaults to LLM_API_KEY or 'lm-studio').")
    eval_p.add_argument("--max-samples", type=int, default=None, help="Optional maximum number of entries to evaluate.")
    eval_p.add_argument("--concurrency", type=int, default=4, help="Concurrent evaluation requests (default 4).")
    eval_p.add_argument("--output", default=None, help="Optional path to write JSON report.")

    args = parser.parse_args(argv)
    entries = _load_entries(args.dataset)

    if args.command == "check":
        report = check_dataset(entries, tokenizer_id=args.tokenizer)
        print(
            f"Dataset check: {report['valid_entries']}/{report['total_entries']} valid "
            f"({_fmt_pct(report['valid_rate'])})"
        )
        cov = report["stats"]["coverage"]
        print(f"Coverage:      {cov['tools_used']}/{cov['catalog_size']} tools used")
        tc = report["template_check"]
        if tc["enabled"]:
            print(f"Template run:  {tc['passed']}/{tc['checked']} passed ({tc['tokenizer']})")
        for rec in report["errors"][:10]:
            print(f"  [invalid #{rec['index']}] {'; '.join(rec['errors'][:3])}")
        for rec in tc["errors"][:10]:
            print(f"  [template #{rec['index']}] {'; '.join(rec['errors'][:3])}")
        _write_report(report, args.output)
        return 0 if report["invalid_entries"] == 0 and tc["failed"] == 0 else 1

    if args.command == "eval":
        report = eval_model_on_dataset(
            entries,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            max_samples=args.max_samples,
            concurrency=args.concurrency,
        )
        cvd = report["call_vs_decline"]
        sel = report["tool_selection"]
        arg = report["arguments"]
        par = report["parallel"]
        print(f"Evaluated:      {report['total_evaluated']} (api_errors={report['api_errors']})")
        print(
            f"Call/Decline:   P={_fmt_pct(cvd['precision'])} R={_fmt_pct(cvd['recall'])} "
            f"F1={_fmt_pct(cvd['f1'])} Acc={_fmt_pct(cvd['accuracy'])}"
        )
        print(
            f"Tool selection: exact={_fmt_pct(sel['exact_match_rate'])} "
            f"primary={_fmt_pct(sel['primary_match_rate'])}"
        )
        print(
            f"Arguments:      {arg['valid_calls']}/{arg['total_predicted_calls']} schema-valid "
            f"({_fmt_pct(arg['schema_valid_rate'])})"
        )
        print(
            f"Parallel:       triggered={_fmt_pct(par['parallel_trigger_rate'])} "
            f"exact={_fmt_pct(par['exact_parallel_match_rate'])}"
        )
        _write_report(report, args.output)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
