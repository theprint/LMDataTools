# datapersona.py
"""
DataPersona - Rewrite dataset responses with specific personas/personalities.
"""

import json
import glob
import os
import numpy as np
from datacore.llm.client import LLMClient, run_concurrent
from datacore.config.settings import config
from datacore.config.loader import load_tool_config
from datacore.progress import ProgressReporter
from datacore.io.json_ops import ResumableProcessor, save_json
from datacore.io.split import split_eval, save_split
from datacore.cleaning.dedup import exact_dedup
from datacore.cleaning.decontamination import maybe_decontaminate
from datacore.personas.loader import get_persona
from datacore.scoring import calculate_overall_score, flag_for_human_review

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    "PERSONA": "Devils Advocate",
    "IMPORT_PATH": "import",
    "SOURCE_FILES": [],
    "GENERATE_REPLY_1": True,
    "GENERATE_REPLY_2": True,
    "SAVE_INTERVAL": 250,
    "LLM_CONCURRENCY": 8,
    "EVAL_SPLIT_ENABLED": False,
    "EVAL_SPLIT_RATIO": 0.05,
    "DECONTAMINATION_ENABLED": False,
    "NUM_BATCHES": -1,
    "EXPORT_ALPACA": False,
    "DATASET_NAME": "my-persona-dataset",
    "JOB_ID": "default-job",
}


# ============================================================================
# END CONFIGURATION
# ============================================================================


def get_source_files():
    """Get files to process based on configuration."""
    if SOURCE_FILES:
        return SOURCE_FILES
    
    # Auto-discover all JSON files
    pattern = os.path.join(IMPORT_PATH, "*.json")
    files = glob.glob(pattern)
    return [os.path.basename(f) for f in files]


def entry_needs_processing(entry):
    """Check if an entry needs any processing."""
    # This function is now simpler: if reply_1 is missing and we need it, process.
    # If reply_2 is missing and we need it, process.
    return (GENERATE_REPLY_1 and "reply_1" not in entry) or \
           (GENERATE_REPLY_2 and "reply_2" not in entry)


def get_question_key(entry):
    """Get the question/instruction key from entry."""
    if "instruction" in entry:
        return "instruction"
    elif "question" in entry:
        return "question"
    else:
        raise KeyError("Entry must contain either 'instruction' or 'question' key")


def get_answer_key(entry):
    """Get the answer/output key from entry."""
    if "output" in entry:
        return "output"
    elif "answer" in entry:
        return "answer"
    else:
        raise KeyError("Entry must contain either 'output' or 'answer' key")


def build_rewrite_prompt(question, original_response):
    """Build the prompt for rewriting a response."""
    prompt = (
        "Below is a query and a response from a different conversation. I want you to rewrite the response"
        " as if given by someone with your background and provided persona. Impart personality in a subtle way that does not clash with the topic"
        " and overall sentiment of the conversation. If you notice any factual errors, you may quietly correct"
        " them in your rewrite but only if you are completely sure. If the source response is poorly written in"
        " general, please do make sure your version is an improvement by comparison. Do not mention that this is"
        " a rewrite or that you are using a persona. Make no mention of the original response. Your reply must be all in character."
        "Do not include comments, acknowledgement or any kind of greeting, instead go straight into the reply as if your persona is part of an already ongoing conversation."
        " Do not include any other text. "
        f"\n\nQuery:\n{question}\n\nOriginal Response:\n{original_response}\n\n"
        "Please respond with your persona-based interpretation the response and no other text."
    )
    return prompt


def main():
    # Apply config overrides from config.json
    DEFAULT_CONFIG.update(load_tool_config(DEFAULT_CONFIG, tool_name="datapersona"))

    # Initialize LLM client
    llm_settings = DEFAULT_CONFIG.get("LLM_SETTINGS", {})
    client = LLMClient(
        base_url=llm_settings.get("base_url"),
        default_model=llm_settings.get("llm_model")
    )

    # Get files to process
    global IMPORT_PATH, SOURCE_FILES
    IMPORT_PATH = DEFAULT_CONFIG["IMPORT_PATH"]
    SOURCE_FILES = DEFAULT_CONFIG["SOURCE_FILES"]
    source_files = get_source_files() # This now uses the globally set IMPORT_PATH

    if not source_files:
        print(f"No files found to process in {IMPORT_PATH}")
        exit(1)

    # Now that we have the files, set the rest of the global vars
    global PERSONA, GENERATE_REPLY_1, GENERATE_REPLY_2, SAVE_INTERVAL, NUM_BATCHES, EXPORT_ALPACA, DATASET_NAME, JOB_ID
    PERSONA = DEFAULT_CONFIG["PERSONA"]
    GENERATE_REPLY_1 = DEFAULT_CONFIG["GENERATE_REPLY_1"]
    GENERATE_REPLY_2 = DEFAULT_CONFIG["GENERATE_REPLY_2"]
    SAVE_INTERVAL = DEFAULT_CONFIG["SAVE_INTERVAL"]
    NUM_BATCHES = DEFAULT_CONFIG["NUM_BATCHES"]
    EXPORT_ALPACA = DEFAULT_CONFIG.get("EXPORT_ALPACA", False)
    DATASET_NAME = DEFAULT_CONFIG["DATASET_NAME"]
    JOB_ID = DEFAULT_CONFIG["JOB_ID"]
    LLM_CONCURRENCY = int(DEFAULT_CONFIG.get("LLM_CONCURRENCY", 8))
    EVAL_SPLIT_ENABLED = bool(DEFAULT_CONFIG.get("EVAL_SPLIT_ENABLED", False))
    EVAL_SPLIT_RATIO = float(DEFAULT_CONFIG.get("EVAL_SPLIT_RATIO", 0.05))

    # Load persona data using the correct path
    persona_data = get_persona(PERSONA)
    ai_role = persona_data
    print(f"Using persona: {PERSONA}")
    print(f"Description: {ai_role['description']}\n")

    OUTPUT_PATH = "." # Save files to the current job directory
    print(f"Processing {len(source_files)} file(s)")

    batch = 1
    all_processed_count = 0
    all_data_for_export = []

    for source in source_files:
        print(f"=== Processing {source} ===")

        # Setup file paths
        filepath_in = os.path.join(IMPORT_PATH, source)
        base, ext = os.path.splitext(source)
        filepath_out = os.path.join(OUTPUT_PATH, f"{base}-{DATASET_NAME}-full{ext}")

        # Use resumable processor
        with ResumableProcessor(
            input_path=filepath_in,
            output_path=filepath_out,
            save_interval=SAVE_INTERVAL,
            check_function=entry_needs_processing
        ) as processor:

            # If everything is already complete, skip to next file
            if processor.start_index >= len(processor.data):
                if EXPORT_ALPACA:
                    all_data_for_export.extend(processor.data)
                print(f"File {source} is already complete. Skipping...\n")
                continue
            
            # Process entries starting from resume point. Entries are independent, so
            # each one runs on its own worker thread (each doing its own sequential
            # reply_1 -> reply_2 -> scoring calls); only the on_result callback below
            # touches shared state (processor.data mutation aside, which is index-
            # disjoint per entry and therefore safe), keeping this lock-free.
            processed_count = 0
            scores_for_norm = []
            reporter = ProgressReporter(total=len(processor.data), phase="Rewriting entries")

            pending_indices = [
                i for i in range(processor.start_index, len(processor.data))
                if entry_needs_processing(processor.data[i])
            ]
            print(f"Processing {len(pending_indices)} entries (concurrency={LLM_CONCURRENCY})...")

            def _process_entry(i):
                entry = processor.data[i]
                question_key = get_question_key(entry)
                answer_key = get_answer_key(entry)
                question = entry[question_key]
                org_reply = entry[answer_key]
                prompt = build_rewrite_prompt(question, org_reply)

                # Streaming's per-chunk "." progress indicator interleaves badly across
                # concurrent workers and doesn't report token usage, so it's only used
                # at concurrency=1 (effectively sequential execution).
                use_stream = LLM_CONCURRENCY <= 1

                if GENERATE_REPLY_1 and "reply_1" not in entry:
                    result = client.call(
                        prompt=prompt, stream=use_stream, system_prompt=ai_role["description"],
                        temperature=1.0, top_p=0.85, max_tokens=6000, return_dict=True
                    )
                    entry["reply_1"] = result["response"]
                    entry["model_used"] = result["model"]

                if GENERATE_REPLY_2 and "reply_2" not in entry:
                    result = client.call(
                        prompt=prompt, stream=use_stream, system_prompt=ai_role["description"],
                        temperature=0.5, top_p=0.95, max_tokens=6000, return_dict=True
                    )
                    entry["reply_2"] = result["response"]
                    if not entry.get("model_used"):
                        entry["model_used"] = result["model"]

                scores = {}
                if "reply_1" in entry and "reply_2" in entry:
                    if "reply_1_score" not in entry:
                        scores["reply_1_score"] = calculate_overall_score(client, org_reply, entry["reply_1"], ai_role)
                    if "reply_2_score" not in entry:
                        scores["reply_2_score"] = calculate_overall_score(client, org_reply, entry["reply_2"], ai_role)

                entry["_tool"] = "datapersona"
                entry["_version"] = "2.0"
                return scores

            def _on_result(_idx, i, scores):
                nonlocal all_processed_count, processed_count, batch
                entry = processor.data[i]
                for key, value in scores.items():
                    entry[key] = value
                    scores_for_norm.append(value)

                all_processed_count += 1
                processed_count += 1
                reporter.update(i + 1)
                print(f"Entry {i + 1} of {len(processor.data)} (processing #{all_processed_count}): done.")

                processor.checkpoint(i)

                if NUM_BATCHES > 0 and batch > NUM_BATCHES:
                    print(f"Session halted at batch {batch} per configuration.")

            run_concurrent(pending_indices, _process_entry, max_workers=LLM_CONCURRENCY, on_result=_on_result)

            if processed_count > 0:
                print(f"Processed {processed_count} entries for {source}\n")
            else:
                print(f"No entries needed processing for {source}\n")
            
            # Normalize scores and select winner for the current file's data
            if scores_for_norm:
                lowest = min(scores_for_norm) if scores_for_norm else 0
                highest = max(scores_for_norm) if scores_for_norm else 1
                score_range = highest - lowest
                if score_range > 0:
                    for entry_to_norm in processor.data:
                        if "reply_1_score" in entry_to_norm:
                            entry_to_norm["reply_1_score"] = round((entry_to_norm["reply_1_score"] - lowest) / score_range, 6)
                        if "reply_2_score" in entry_to_norm:
                            entry_to_norm["reply_2_score"] = round((entry_to_norm["reply_2_score"] - lowest) / score_range, 6)
                        
                        # Flag for human review
                        if "reply_1_score" in entry_to_norm and "reply_2_score" in entry_to_norm:
                            entry_to_norm["outlier"] = flag_for_human_review(entry_to_norm["reply_1_score"], entry_to_norm["reply_2_score"])
                            # Select winning reply
                            if not entry_to_norm["outlier"]:
                                if entry_to_norm["reply_1_score"] >= entry_to_norm["reply_2_score"]:
                                    entry_to_norm["winning_reply"] = "reply_1"
                                else:
                                    entry_to_norm["winning_reply"] = "reply_2"
                                
                                # Replace original output with the winning reply's text
                                winning_reply_key = entry_to_norm["winning_reply"]
                                winning_text = entry_to_norm[winning_reply_key]
                                answer_key = get_answer_key(entry_to_norm)
                                entry_to_norm[answer_key] = winning_text

        if EXPORT_ALPACA:
            all_data_for_export.extend(processor.data)

    usage = client.get_usage_stats()
    print(f"TOKENS {usage['prompt_tokens']}/{usage['completion_tokens']}", flush=True)
    print(f"Data processing complete. Full output saved to: {OUTPUT_PATH}")
    print(f"Token usage: {usage['total_tokens']:,} total ({usage['prompt_tokens']:,} prompt / {usage['completion_tokens']:,} completion)")
    # Optional Alpaca Export
    if EXPORT_ALPACA and all_data_for_export:
        print("\nExporting to Alpaca format...")
        # Filter out entries flagged for review
        safe_entries = [e for e in all_data_for_export if not e.get("outlier", False) and e.get("winning_reply")]
        question_key = get_question_key(safe_entries[0]) if safe_entries else "instruction"
        # Use the winning_reply key ("reply_1" or "reply_2") to get the actual response text for alpaca export
        alpaca_dataset = [
            {"instruction": entry[question_key], "input": "", "output": entry[entry["winning_reply"]]} for entry in safe_entries
        ]
        alpaca_dataset = exact_dedup(
            alpaca_dataset, key_fn=lambda e: (e["instruction"].strip().lower(), e["output"].strip().lower()),
            required_fn=lambda e: [e["output"]],
        )
        alpaca_dataset = maybe_decontaminate(
            alpaca_dataset, text_fn=lambda e: f"{e['instruction']} {e['output']}",
            enabled=DEFAULT_CONFIG.get("DECONTAMINATION_ENABLED", False),
        )

        eval_ratio = EVAL_SPLIT_RATIO if EVAL_SPLIT_ENABLED else 0
        train_data, eval_data = split_eval(alpaca_dataset, eval_ratio)

        alpaca_filename = os.path.join(OUTPUT_PATH, f"{DATASET_NAME}-alpaca.json")
        alpaca_filename, eval_path = save_split(train_data, eval_data, alpaca_filename)
        print(f"Alpaca formatted dataset with {len(alpaca_dataset)} entries saved to: {alpaca_filename}")
        if eval_path:
            print(f"Eval split saved to: {eval_path} ({len(eval_data)} entries, {len(train_data)} train)")

if __name__ == '__main__':
    main()