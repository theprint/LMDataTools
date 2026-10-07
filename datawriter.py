# datawriter.py
"""
DataWriter - Generate non-conversational text content with procedural personas.
"""

import os
import json
from datetime import datetime
from datacore.llm.client import LLMClient, run_concurrent
from datacore.config.settings import config
from datacore.config.loader import load_tool_config
from datacore.progress import ProgressReporter
from datacore.io.json_ops import save_json
from datacore.io.split import split_eval, save_split
from datacore.cleaning.dedup import exact_dedup
from datacore.cleaning.decontamination import maybe_decontaminate
from datacore.personas.generator import PersonaGenerator
from datacore.topics import get_random_topic

# ============================================================================
# CONFIGURATION
# ============================================================================

# Default configuration
DEFAULT_CONFIG = {
    "DOCUMENT_COUNT": 500,
    "MIN_TOKENS": 200,
    "MAX_TOKENS": 10000,
    "TEMPERATURE": 0.8,
    "DATASET_NAME": "my-writer-dataset",
    "JOB_ID": "default-job",
    "ADD_SUMMARY": False,
    "SAVE_INTERVAL": 50,
    "LLM_CONCURRENCY": 8,
    "EVAL_SPLIT_ENABLED": False,
    "EVAL_SPLIT_RATIO": 0.05,
    "DECONTAMINATION_ENABLED": False,
}

DEFAULT_CONFIG = load_tool_config(DEFAULT_CONFIG, tool_name="datawriter")

DOCUMENT_COUNT = DEFAULT_CONFIG["DOCUMENT_COUNT"]
MIN_TOKENS = DEFAULT_CONFIG["MIN_TOKENS"]
MAX_TOKENS = DEFAULT_CONFIG["MAX_TOKENS"]
TEMPERATURE = DEFAULT_CONFIG["TEMPERATURE"]
DATASET_NAME = DEFAULT_CONFIG["DATASET_NAME"]
JOB_ID = DEFAULT_CONFIG["JOB_ID"]
ADD_SUMMARY = DEFAULT_CONFIG["ADD_SUMMARY"]
SAVE_INTERVAL = DEFAULT_CONFIG["SAVE_INTERVAL"]
LLM_CONCURRENCY = int(DEFAULT_CONFIG.get("LLM_CONCURRENCY", 8))
EVAL_SPLIT_ENABLED = bool(DEFAULT_CONFIG.get("EVAL_SPLIT_ENABLED", False))
EVAL_SPLIT_RATIO = float(DEFAULT_CONFIG.get("EVAL_SPLIT_RATIO", 0.05))
DECONTAMINATION_ENABLED = bool(DEFAULT_CONFIG.get("DECONTAMINATION_ENABLED", False))

OUTPUT_PATH = "." # Save files to the current job directory

# Topic tier weights (must sum to 1.0)
TIER_WEIGHTS = [
    (1, 0.20),  # Tier 1: 20%
    (2, 0.35),  # Tier 2: 35%
    (3, 0.10),  # Tier 3: 10%
    (4, 0.15),  # Tier 4: 15%
    (5, 0.10),  # Tier 5: 10%
    (6, 0.10),  # Tier 6: 10%
]

# ============================================================================
# END CONFIGURATION
# ============================================================================


def generate_unique_id(length=8):
    """Generate a simple unique ID using timestamp."""
    from random import choice
    import string
    timestamp = datetime.now().strftime("%y%m%d%H%M%S")
    suffix = ''.join(choice(string.ascii_letters + string.digits) for _ in range(length - len(timestamp)))
    return timestamp + suffix


if __name__ == "__main__":
    # Initialize
    client = LLMClient(base_url=config.LLM_BASE_URL, default_model=os.getenv("LLM_MODEL_NAME", config.LLM_MODEL))
    persona_gen = PersonaGenerator(client=client)

    # Validate token range
    if MIN_TOKENS >= MAX_TOKENS:
        raise ValueError(f"MIN_TOKENS ({MIN_TOKENS}) must be less than MAX_TOKENS ({MAX_TOKENS}).")

    # ── Resume from checkpoint ────────────────────────────────────────────────
    checkpoint_path = os.path.join(OUTPUT_PATH, f"{DATASET_NAME}-checkpoint.json")
    all_entries = []
    resume_from = 0
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                ckpt = json.load(f)
            all_entries = ckpt.get("entries", [])
            resume_from = ckpt.get("generated_count", 0)
            print(f"[datawriter] Resuming from document {resume_from + 1}, "
                  f"{len(all_entries)} documents already generated.")
        except Exception as e:
            print(f"[datawriter] Warning: could not read checkpoint ({e}), starting from scratch.")
            all_entries = []
            resume_from = 0

    print(f"Generating {DOCUMENT_COUNT} documents...")
    print(f"Output directory: {OUTPUT_PATH}\n")
    doc_reporter = ProgressReporter(total=DOCUMENT_COUNT, phase="Generating documents")

    def _generate_one(i):
        # Generate persona and document type
        system_prompt, doc_type = persona_gen.generate_writer_persona()

        # Generate writing style
        style = persona_gen.generate_writing_style()

        # Select topic with tier weighting
        topic_string, tier = get_random_topic(tier_weights=TIER_WEIGHTS)

        full_system_prompt = f"{system_prompt} Always respond as that persona, in a {style} style. Incorporate these contextual elements in a natural way, without forced mentions."
        token_range_guidance = f"Your response should be between {MIN_TOKENS} and {MAX_TOKENS} tokens in length. "

        user_prompt = (
            f"Write a detailed {doc_type} on the topic: {topic_string} "
            f"{token_range_guidance}"
            f"Give it your own unique perspective, matching your persona. "
            f"You can include anecdotes, examples, and insights to make it engaging. "
            f"Or you can keep it more straightforward if that fits your style better. "
            f"You should not quote your persona description directly; it is there for stylistic context "
            f"so you can model your response according to the age, gender and linguistic style of the persona. "
            f"The current date is {datetime.now().strftime('%m/%d/%Y')}. "
            f"You do not need to cite sources, but ensure the information is accurate and well-researched. "
            f"Use markdown formatting where appropriate. "
            f"Do not acknowledge the task, include any notes or comments, only respond with the in-character text."
        )

        response = client.call(
            prompt=user_prompt,
            system_prompt=full_system_prompt,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )

        return {
            "persona": {"description": system_prompt, "style": style},
            "doc_type": doc_type,
            "topic": topic_string,
            "tier": tier,
            "prompt": user_prompt,
            "text": response,
            "_tool": "datawriter",
            "_version": "2.0",
        }

    # Batched so the checkpoint's generated_count stays meaningful under concurrency:
    # a crash mid-batch regenerates at most one batch of documents on resume.
    pending = [i for i in range(DOCUMENT_COUNT) if i >= resume_from]
    for i in range(resume_from):
        doc_reporter.update(i + 1)

    print(f"Generating {len(pending)} documents (concurrency={LLM_CONCURRENCY})...")
    for batch_start in range(0, len(pending), LLM_CONCURRENCY):
        batch = pending[batch_start:batch_start + LLM_CONCURRENCY]
        entries = run_concurrent(batch, _generate_one, max_workers=LLM_CONCURRENCY)

        for i, entry in zip(batch, entries):
            doc_reporter.update(i + 1)
            print(f"Generated document {i + 1} of {DOCUMENT_COUNT}: a tier {entry['tier']} {entry['doc_type']}")
            print(f"  {entry['text'][:100]}...\n", flush=True)
            all_entries.append(entry)

        if SAVE_INTERVAL > 0:
            save_json({"generated_count": batch[-1] + 1, "entries": all_entries}, checkpoint_path)
            print(f"  [checkpoint] Saved {len(all_entries)} documents.", flush=True)

    # Generate summaries if requested
    if ADD_SUMMARY:
        print(f"=== Generating summaries for {len(all_entries)} documents ===", flush=True)
        def _summarize_one(entry):
            text_to_summarize = entry['text']
            if len(text_to_summarize) > 12000:  # Rough char estimate for ~3k tokens
                text_to_summarize = text_to_summarize[:12000] + "\n\n[Text truncated for summarization]"

            summary_user_prompt = (
                f"Summarize the following text concisely, ensuring key points and sentiments are carried over. "
                f"A full page should be summarized in a paragraph, and individual paragraphs in a single sentence. "
                f"Do not acknowledge the task, include any notes or comments, only respond with the summary.\n\n"
                f"Text to summarize:\n\n{text_to_summarize}"
            )

            try:
                summary_response = client.call(
                    prompt=summary_user_prompt,
                    system_prompt="You are a helpful assistant tasked with summarizing text concisely.",
                    temperature=0.5,
                    max_tokens=600
                )
                return summary_response.strip() if summary_response and summary_response.strip() else None
            except Exception as e:
                return f"[Summary generation failed - error: {str(e)}]"

        def _on_summary(i, entry, summary):
            if summary is None:
                entry["summary"] = "[Summary generation failed - empty response]"
                print(f"  Warning: Empty summary response for document {i + 1}\n", flush=True)
            else:
                entry["summary"] = summary
                print(f"  [{i + 1}/{len(all_entries)}] Summary: {summary[:100]}...\n", flush=True)

        run_concurrent(all_entries, _summarize_one, max_workers=LLM_CONCURRENCY, on_result=_on_summary)

    # Dataset-level dedup + eval split
    all_entries = exact_dedup(
        all_entries, key_fn=lambda e: e["text"].strip().lower(), required_fn=lambda e: [e["text"]]
    )
    all_entries = maybe_decontaminate(all_entries, text_fn=lambda e: e["text"], enabled=DECONTAMINATION_ENABLED)
    train_data, eval_data = split_eval(all_entries, EVAL_SPLIT_RATIO if EVAL_SPLIT_ENABLED else 0)

    # Save results
    unique_id = generate_unique_id()
    filename = f"{DATASET_NAME}_{unique_id}_{DOCUMENT_COUNT}.json"
    filepath = os.path.join(OUTPUT_PATH, filename)

    filepath, eval_path = save_split(train_data, eval_data, filepath)

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    usage = client.get_usage_stats()
    print(f"TOKENS {usage['prompt_tokens']}/{usage['completion_tokens']}", flush=True)

    print(f"\n=== Saved {DOCUMENT_COUNT} generated documents ===")
    print(f"File: {filepath}")
    if eval_path:
        print(f"Eval split: {eval_path} ({len(eval_data)} entries, {len(train_data)} train)")
    print(f"Token usage: {usage['total_tokens']:,} total ({usage['prompt_tokens']:,} prompt / {usage['completion_tokens']:,} completion)")