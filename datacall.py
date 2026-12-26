# datacall.py
"""
DataCall - Inject validated tool-calling traces into an existing dataset.

Transforms a Q&A / Alpaca / ShareGPT / ChatML dataset into agent fine-tuning
traces containing realistic tool calls, parallel calls, multi-hop chains,
error-recovery steps, and no-tool examples.

Requires ``chatml`` (primary, native OpenAI ``tool_calls`` + ``role: "tool"``
+ ``tools[]`` with dict arguments for HuggingFace/unsloth) or ``sharegpt``
(secondary, flattened ``function_call`` / ``observation`` pairs). Flat
``alpaca`` and ``qa`` formats cannot represent traces and are refused upfront.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from datacore.cleaning.decontamination import maybe_decontaminate
from datacore.cleaning.dedup import exact_dedup
from datacore.config.loader import load_tool_config
from datacore.io.formats import apply_output_format, detect_format, extract_first_turn
from datacore.io.json_ops import load_json, save_json
from datacore.io.loaders import load_huggingface_dataset, load_local_dataset
from datacore.io.split import save_split, split_eval
from datacore.llm.client import LLMClient
from datacore.personas.loader import get_persona
from datacore.progress import ProgressReporter
from datacore.tools import (
    PATTERNS,
    ToolDefinition,
    ToolMetrics,
    TraceSynthesizer,
    format_tool_stats_line,
    list_tools,
    load_toolset,
    synthesize_toolset,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    "DATASET_NAME": "toolcall-dataset",
    "JOB_ID": "default-job",
    "IMPORT_PATH": "import",
    "SOURCE_TYPE": "local",        # "local" | "huggingface"
    "HF_DATASET": "",
    "HF_SUBSET": None,
    "TOOLSET_MODE": "builtin",     # "builtin" | "custom" | "synthesize"
    "CUSTOM_TOOLS_FILE": "",       # relative filename inside IMPORT_PATH
    "SYNTHESIZE_TOOL_COUNT": 8,
    "PATTERN_MODE": "auto",        # "auto" | any value in PATTERNS
    "MIN_TOOLS": 4,
    "MAX_TOOLS": 8,
    "INCLUDE_THOUGHT": False,
    "DISABLE_THINKING": False,
    "USE_PERSONA": False,
    "PERSONA_NAME": "",
    "OUTPUT_FORMAT": "chatml",
    "SAVE_INTERVAL": 25,
    "LLM_CONCURRENCY": 8,
    "EVAL_SPLIT_ENABLED": False,
    "EVAL_SPLIT_RATIO": 0.05,
    "DECONTAMINATION_ENABLED": False,
    "LLM_SETTINGS": {"base_url": None, "llm_model": None},
}

DEFAULT_CONFIG = load_tool_config(DEFAULT_CONFIG, tool_name="datacall")

DATASET_NAME = DEFAULT_CONFIG["DATASET_NAME"]
IMPORT_PATH = DEFAULT_CONFIG["IMPORT_PATH"]
SOURCE_TYPE = DEFAULT_CONFIG.get("SOURCE_TYPE", "local")
HF_DATASET = DEFAULT_CONFIG.get("HF_DATASET", "")
HF_SUBSET = DEFAULT_CONFIG.get("HF_SUBSET") or None
TOOLSET_MODE = DEFAULT_CONFIG.get("TOOLSET_MODE", "builtin")
CUSTOM_TOOLS_FILE = DEFAULT_CONFIG.get("CUSTOM_TOOLS_FILE", "")
SYNTHESIZE_TOOL_COUNT = max(2, int(DEFAULT_CONFIG.get("SYNTHESIZE_TOOL_COUNT", 8)))
PATTERN_MODE = DEFAULT_CONFIG.get("PATTERN_MODE", "auto")
MIN_TOOLS = max(1, int(DEFAULT_CONFIG.get("MIN_TOOLS", 4)))
MAX_TOOLS = max(MIN_TOOLS, int(DEFAULT_CONFIG.get("MAX_TOOLS", 8)))
INCLUDE_THOUGHT = bool(DEFAULT_CONFIG.get("INCLUDE_THOUGHT", False))
DISABLE_THINKING = bool(DEFAULT_CONFIG.get("DISABLE_THINKING", False))
USE_PERSONA = bool(DEFAULT_CONFIG.get("USE_PERSONA", False))
PERSONA_NAME = DEFAULT_CONFIG.get("PERSONA_NAME", "")
OUTPUT_FORMAT = DEFAULT_CONFIG.get("OUTPUT_FORMAT", "chatml")
SAVE_INTERVAL = int(DEFAULT_CONFIG.get("SAVE_INTERVAL", 25))
LLM_CONCURRENCY = int(DEFAULT_CONFIG.get("LLM_CONCURRENCY", 8))
EVAL_SPLIT_ENABLED = bool(DEFAULT_CONFIG.get("EVAL_SPLIT_ENABLED", False))
EVAL_SPLIT_RATIO = float(DEFAULT_CONFIG.get("EVAL_SPLIT_RATIO", 0.05))
DECONTAMINATION_ENABLED = bool(DEFAULT_CONFIG.get("DECONTAMINATION_ENABLED", False))

OUTPUT_PATH = "."
HF_TOKEN = os.getenv("HF_TOKEN", os.getenv("HUGGING_FACE_API_KEY", None))

SUPPORTED_OUTPUT_FORMATS = ("chatml", "sharegpt")


# ============================================================================
# HELPERS (unit-testable)
# ============================================================================

def validate_output_format(fmt: str) -> str:
    """Validate that *fmt* supports tool-calling traces (chatml or sharegpt)."""
    normalized = (fmt or "").strip().lower()
    if normalized not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f"DataCall requires 'chatml' or 'sharegpt' output format (got '{fmt}')."
        )
    return normalized


def extract_source_pairs(source_data: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Extract normalized ``{question, answer}`` pairs from any supported dataset format."""
    pairs: List[Dict[str, str]] = []
    for entry in source_data:
        if not isinstance(entry, dict):
            continue
        question, answer = extract_first_turn(entry)
        question_str = (question or "").strip()
        if not question_str:
            continue
        pairs.append({
            "question": question_str,
            "answer": (answer or "").strip(),
        })
    return pairs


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


def _find_local_dataset_file(import_path: str, custom_tools_file: str = "") -> str:
    """Locate the uploaded source dataset in *import_path*, skipping any custom tools file."""
    if not os.path.isdir(import_path):
        raise FileNotFoundError(f"Import directory '{import_path}' not found.")
    skip_name = os.path.basename(custom_tools_file).lower() if custom_tools_file else ""
    candidates = [
        f
        for f in sorted(os.listdir(import_path))
        if f.endswith((".json", ".jsonl")) and f.lower() != skip_name
    ]
    if not candidates:
        raise FileNotFoundError(f"No .json/.jsonl dataset file found in '{import_path}'.")
    return os.path.join(import_path, candidates[0])


def _emit_progress(current: int, total: int) -> None:
    print(f"PROGRESS {current}/{total}", flush=True)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("DataCall - Tool-Calling Trace Synthesis")
    print("=" * 60)
    print(f"Dataset:      {DATASET_NAME}")
    print(f"Source:       {SOURCE_TYPE}" + (f" ({HF_DATASET})" if SOURCE_TYPE == "huggingface" else ""))
    print(f"Toolset mode: {TOOLSET_MODE}")
    print(f"Pattern mode: {PATTERN_MODE}")
    print(f"Tools/trace:  {MIN_TOOLS}-{MAX_TOOLS}")
    print(f"Output fmt:   {OUTPUT_FORMAT}")
    print(f"Persona:      {PERSONA_NAME if USE_PERSONA and PERSONA_NAME else '(none)'}")
    print("=" * 60)

    output_fmt = validate_output_format(OUTPUT_FORMAT)
    if PATTERN_MODE != "auto" and PATTERN_MODE not in PATTERNS:
        raise ValueError(f"Unknown PATTERN_MODE '{PATTERN_MODE}'. Expected 'auto' or one of {PATTERNS}.")

    # ── Load source dataset ──────────────────────────────────────────────────
    if SOURCE_TYPE == "huggingface":
        if not HF_DATASET:
            print("Error: SOURCE_TYPE=huggingface but HF_DATASET is empty.")
            exit(1)
        print(f"\nLoading HF dataset: {HF_DATASET}")
        source_data = load_huggingface_dataset(HF_DATASET, HF_SUBSET, HF_TOKEN)
    else:
        src_path = _find_local_dataset_file(IMPORT_PATH, CUSTOM_TOOLS_FILE)
        print(f"\nLoading local file: {src_path}")
        source_data = load_local_dataset(src_path)

    if not source_data:
        print("Error: source dataset is empty.")
        exit(1)

    fmt = detect_format(source_data)
    pairs = extract_source_pairs(source_data)
    print(f"Detected format: {fmt}  ({len(source_data)} entries -> {len(pairs)} usable prompts)")
    if not pairs:
        print("Error: no usable prompts found in source dataset.")
        exit(1)

    # ── LLM setup ────────────────────────────────────────────────────────────
    llm_settings = DEFAULT_CONFIG.get("LLM_SETTINGS", {}) or {}
    client = LLMClient(
        base_url=llm_settings.get("base_url"),
        default_model=llm_settings.get("llm_model"),
    )

    system_prompt: Optional[str] = None
    if USE_PERSONA and PERSONA_NAME:
        try:
            persona = get_persona(PERSONA_NAME)
            system_prompt = persona.get("description") or None
            print(f"Using persona '{PERSONA_NAME}'.")
        except Exception as exc:
            print(f"Warning: could not load persona '{PERSONA_NAME}' ({exc}). Continuing without.")

    # ── Resolve tool catalog ─────────────────────────────────────────────────
    catalog = resolve_catalog(
        mode=TOOLSET_MODE,
        import_path=IMPORT_PATH,
        custom_tools_file=CUSTOM_TOOLS_FILE,
        client=client,
        sample_prompts=[p["question"] for p in pairs[:25]],
        synthesize_count=SYNTHESIZE_TOOL_COUNT,
        disable_thinking=DISABLE_THINKING,
        output_path=OUTPUT_PATH,
        dataset_name=DATASET_NAME,
    )
    print(f"Loaded {len(catalog)} tool(s): {', '.join(t.name for t in catalog[:10])}"
          + (" ..." if len(catalog) > 10 else ""))

    # ── Checkpoint resume ────────────────────────────────────────────────────
    metrics = ToolMetrics(catalog=catalog)
    checkpoint_path = os.path.join(OUTPUT_PATH, f"{DATASET_NAME}.checkpoint.json")
    completed: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(checkpoint_path):
        try:
            ckpt = load_json(checkpoint_path)
            if isinstance(ckpt, dict) and isinstance(ckpt.get("completed"), dict):
                completed = ckpt["completed"]
                if isinstance(ckpt.get("metrics"), dict):
                    metrics.load_state(ckpt["metrics"])
                print(f"Resuming from checkpoint: {len(completed)}/{len(pairs)} already completed.")
        except Exception as exc:
            print(f"Warning: could not load checkpoint ({exc}); starting fresh.")

    pending_indices = [i for i in range(len(pairs)) if str(i) not in completed]
    pending_items = [
        {
            "user_prompt": pairs[i]["question"],
            "reference_answer": pairs[i]["answer"] or None,
            "pattern": PATTERN_MODE,
            "system_prompt": system_prompt,
            "metadata": {"_source_index": i, "_tool": "datacall", "_version": "2.0"},
        }
        for i in pending_indices
    ]

    # ── Synthesize traces ────────────────────────────────────────────────────
    synthesizer = TraceSynthesizer(
        client=client,
        catalog=catalog,
        min_tools=MIN_TOOLS,
        max_tools=MAX_TOOLS,
        include_assistant_thought=INCLUDE_THOUGHT,
        disable_thinking=DISABLE_THINKING,
        metrics=metrics,
    )

    total = len(pairs)
    processed = len(completed)
    since_save = 0
    reporter = ProgressReporter(total=max(1, total), phase="Synthesizing traces")
    reporter.update(processed)
    _emit_progress(processed, total)

    def _save_checkpoint() -> None:
        save_json({"completed": completed, "metrics": metrics.to_state()}, checkpoint_path)

    def _on_result(local_idx: int, item: Dict[str, Any], trace: Any) -> None:
        global processed, since_save
        orig_idx = pending_indices[local_idx]
        processed += 1
        since_save += 1
        if trace is not None:
            serialized, _ = apply_output_format([{"_trace": trace}], output_fmt)
            completed[str(orig_idx)] = serialized[0]
        reporter.update(processed)
        _emit_progress(processed, total)
        if SAVE_INTERVAL > 0 and since_save >= SAVE_INTERVAL:
            _save_checkpoint()
            since_save = 0

    if pending_items:
        print(f"\nSynthesizing {len(pending_items)} trace(s) (concurrency={LLM_CONCURRENCY})...")
        synthesizer.synthesize_batch(
            pending_items,
            max_workers=LLM_CONCURRENCY,
            on_result=_on_result,
        )
        _save_checkpoint()

    # Collect in original order
    results: List[Dict[str, Any]] = [
        completed[str(i)] for i in range(total) if str(i) in completed
    ]
    print(f"\nGenerated {len(results)}/{total} valid trace(s).")
    if not results:
        print("Error: no valid tool-calling traces were generated.")
        exit(1)

    # ── Dedup + optional decontamination + eval split ────────────────────────
    def _trace_key(entry: Dict[str, Any]):
        q, a = extract_first_turn(entry)
        return ((q or "").strip().lower(), (a or "").strip().lower())

    def _trace_text(entry: Dict[str, Any]) -> str:
        q, a = extract_first_turn(entry)
        return f"{q or ''} {a or ''}"

    results = exact_dedup(results, key_fn=_trace_key)
    results = maybe_decontaminate(results, text_fn=_trace_text, enabled=DECONTAMINATION_ENABLED)

    train_data, eval_data = split_eval(results, EVAL_SPLIT_RATIO if EVAL_SPLIT_ENABLED else 0)
    train_out, fmt_suffix = apply_output_format(train_data, output_fmt)
    eval_out, _ = (
        apply_output_format(eval_data, output_fmt) if eval_data else ([], fmt_suffix)
    )

    timestamp = datetime.now().strftime("%d%m%y")
    size_k = round(len(results) / 1000, 2)
    filename = f"{DATASET_NAME}-{fmt_suffix.capitalize()}-{size_k}k-{timestamp}.json"
    filepath = os.path.join(OUTPUT_PATH, filename)
    filepath, eval_path = save_split(train_out, eval_out, filepath)

    if os.path.exists(checkpoint_path):
        try:
            os.remove(checkpoint_path)
        except Exception:
            pass

    usage = client.get_usage_stats()
    print(f"TOKENS {usage['prompt_tokens']}/{usage['completion_tokens']}", flush=True)

    tool_stats = metrics.to_dict()
    print(format_tool_stats_line(tool_stats), flush=True)

    entry_stats = tool_stats["entries"]
    call_stats = tool_stats["calls"]
    cov_stats = tool_stats["coverage"]
    entry_pct = (
        f"{entry_stats['success_rate'] * 100:.1f}%"
        if entry_stats["success_rate"] is not None
        else "n/a"
    )

    print("\n" + "=" * 60)
    print("DataCall complete!")
    print(f"Output:   {filepath}")
    if eval_path:
        print(f"Eval:     {eval_path} ({len(eval_data)} entries, {len(train_data)} train)")
    print(f"Entries:  {entry_stats['succeeded']}/{entry_stats['attempted']} valid ({entry_pct})")
    print(f"Calls:    {call_stats['success_failure_ratio']} (valid:failed)")
    print(f"Coverage: {cov_stats['tools_used']}/{cov_stats['catalog_size']} catalog tools used")
    print(f"Tokens:   {usage['total_tokens']:,} total")
    print("=" * 60)
