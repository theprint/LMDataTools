# dataconvo.py
"""
DataConvo - Expands existing single-turn conversations into multi-turn dialogues.
"""
import json
import random
import os
from datacore.llm.client import LLMClient, run_concurrent
from datacore.config.settings import config
from datacore.config.loader import load_tool_config
from datacore.progress import ProgressReporter
from datacore.io.json_ops import save_json
from datacore.io.formats import extract_first_turn
from datacore.io.split import split_eval, save_split
from datacore.cleaning.dedup import exact_dedup
from datacore.cleaning.decontamination import maybe_decontaminate
from datacore.personas.loader import get_persona
from datacore.personas.prompt_manager import inject_persona_into_prompt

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
    "LLM_SETTINGS": {
        "base_url": None,
        "llm_model": None
    }
}

DEFAULT_CONFIG = load_tool_config(DEFAULT_CONFIG, tool_name="dataconvo")

# ============================================================================
# PROMPTS
# ============================================================================

USER_SYSTEM_PROMPT = "You are a typical user asking for help. Ask questions, provide context, and react naturally."
ASSISTANT_SYSTEM_PROMPT = "You are a helpful AI assistant. Continue the conversation naturally."

# ============================================================================
# MAIN LOGIC
# ============================================================================

def main():
    """
    Main function to generate the conversation dataset.
    """
    cfg = DEFAULT_CONFIG
    llm_settings = cfg.get("LLM_SETTINGS", {})
    client = LLMClient(
        base_url=llm_settings.get("base_url"),
        default_model=llm_settings.get("llm_model")
    )

    # Find the uploaded file
    import_path = cfg.get("IMPORT_PATH", "import")
    source_files = [f for f in os.listdir(import_path) if f.endswith(('.json', '.jsonl'))]
    if not source_files:
        print(f"Error: No source file found in the '{import_path}' directory.")
        return

    source_file_path = os.path.join(import_path, source_files[0])
    print(f"[dataconvo] Loading source data from: {source_file_path}")
    with open(source_file_path, 'r', encoding='utf-8') as f:
        source_data = [json.loads(line) for line in f] if source_file_path.endswith('.jsonl') else json.load(f)

    print(f"[dataconvo] Found {len(source_data)} conversations to expand.")

    # ── Resume from checkpoint ────────────────────────────────────────────────
    checkpoint_path = os.path.join(os.getcwd(), f"{cfg['DATASET_NAME']}-checkpoint.json")
    expanded_conversations = []
    resume_from = 0
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                ckpt = json.load(f)
            expanded_conversations = ckpt.get("conversations", [])
            resume_from = ckpt.get("last_source_index", -1) + 1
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
                persona_description=persona_data["description"]
            )
            print(f"[dataconvo] Using persona '{cfg['PERSONA_NAME']}' for assistant replies.")
        except (ValueError, FileNotFoundError) as e:
            print(f"[dataconvo] Warning: Could not load persona. {e}. Proceeding without persona.")

    # Determine number of rounds for each entry
    round_weights = cfg.get("ROUND_WEIGHTS", {"rounds_1": 25, "rounds_2": 50, "rounds_3": 25})
    num_rounds_choices = [1] * round_weights["rounds_1"] + [2] * round_weights["rounds_2"] + [3] * round_weights["rounds_3"]

    concurrency = int(cfg.get("LLM_CONCURRENCY", 8))
    save_interval = cfg.get("SAVE_INTERVAL", 100)

    def _expand_one(i_entry):
        i, entry = i_entry
        initial_user_message, initial_assistant_message = extract_first_turn(entry)
        if not initial_user_message or not initial_assistant_message:
            return None

        conversation_history = [
            {"role": "user", "content": initial_user_message},
            {"role": "assistant", "content": initial_assistant_message}
        ]

        num_additional_rounds = random.choice(num_rounds_choices)
        for _ in range(num_additional_rounds):
            user_followup_prompt = (
                "You are playing the role of a typical user. Your task is to generate ONLY the user's next reply. "
                "It is critical that you do NOT respond as an assistant. Do not be helpful, analytical, or use a formal tone. Do not offer solutions or summarize the conversation. "
                "Instead, ask a simple follow-up question, express confusion, or react naturally and informally to what the assistant just said. "
                f"\n\n## Conversation History:\n{json.dumps(conversation_history, indent=2)}\n\n"
                "## Your Reply (as the user):"
            )
            user_followup = client.call(prompt=user_followup_prompt, system_prompt=USER_SYSTEM_PROMPT).strip()
            conversation_history.append({"role": "user", "content": user_followup})

            assistant_response_prompt = f"You are the assistant. Based on the last user message and the full conversation history, generate your next helpful response.\n\n## Conversation History:\n{json.dumps(conversation_history, indent=2)}"
            assistant_response = client.call(prompt=assistant_response_prompt, system_prompt=assistant_system_prompt).strip()
            conversation_history.append({"role": "assistant", "content": assistant_response})

        sharegpt_conversation = [
            {"from": "human" if turn["role"] == "user" else "gpt", "value": turn["content"]}
            for turn in conversation_history
        ]
        return {
            "conversations": sharegpt_conversation,
            "_tool": "dataconvo",
            "_version": "2.0",
        }

    # Batched so checkpointing (last_source_index) stays meaningful under concurrency:
    # a crash mid-batch re-does at most one batch on resume rather than losing the
    # exact position — expansion is deterministic-enough (re-running just produces a
    # different random conversation for those few entries), so that's an acceptable cost.
    pending = [(i, entry) for i, entry in enumerate(source_data) if i >= resume_from]
    print(f"  Expanding {len(pending)} entries (concurrency={concurrency})...")

    for batch_start in range(0, len(pending), concurrency):
        batch = pending[batch_start:batch_start + concurrency]
        results = run_concurrent(batch, _expand_one, max_workers=concurrency)

        last_index_in_batch = batch[-1][0]
        for (i, _entry), conversation in zip(batch, results):
            reporter.update(i + 1)
            if conversation is None:
                print(f"    - Skipping entry {i + 1}: could not extract a user/assistant message pair.")
                continue
            expanded_conversations.append(conversation)
            print(f"  Processed entry {i + 1} of {len(source_data)}.")

        if save_interval > 0:
            save_json({"last_source_index": last_index_in_batch, "conversations": expanded_conversations}, checkpoint_path)
            print(f"    - Checkpoint saved: {len(expanded_conversations)} conversations, up to source item {last_index_in_batch + 1}.")

    # Dataset-level dedup: two source entries can legitimately expand into very
    # similar conversations if the model happens to pick the same follow-up angle.
    expanded_conversations = exact_dedup(
        expanded_conversations,
        key_fn=lambda e: tuple((t["from"], t["value"].strip().lower()) for t in e["conversations"]),
        required_fn=lambda e: [t["value"] for t in e["conversations"]],
    )
    expanded_conversations = maybe_decontaminate(
        expanded_conversations,
        text_fn=lambda e: " ".join(t["value"] for t in e["conversations"]),
        enabled=cfg.get("DECONTAMINATION_ENABLED", False),
    )

    eval_ratio = cfg.get("EVAL_SPLIT_RATIO", 0.05) if cfg.get("EVAL_SPLIT_ENABLED") else 0
    train_data, eval_data = split_eval(expanded_conversations, eval_ratio)

    # Save the final dataset
    output_path = os.path.join(os.getcwd(), f"{cfg['DATASET_NAME']}.json")
    output_path, eval_path = save_split(train_data, eval_data, output_path)

    # Clean up checkpoint file
    checkpoint_path = os.path.join(os.getcwd(), f"{cfg['DATASET_NAME']}-checkpoint.json")
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    usage = client.get_usage_stats()
    print(f"TOKENS {usage['prompt_tokens']}/{usage['completion_tokens']}", flush=True)
    print(f"\n[dataconvo] Conversation generation complete.")
    print(f"[dataconvo] Dataset saved to {output_path}")
    if eval_path:
        print(f"[dataconvo] Eval split saved to {eval_path} ({len(eval_data)} entries, {len(train_data)} train)")
    print(f"[dataconvo] Token usage: {usage['total_tokens']:,} total ({usage['prompt_tokens']:,} prompt / {usage['completion_tokens']:,} completion)")

if __name__ == '__main__':
    main()