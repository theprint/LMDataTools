# LM Data Tools

This is a collection of data synthesis tools for generating training data for fine-tuning Large Language Models (LLMs). It provides an intuitive interface to run and manage various data generation tasks, from creating persona-based datasets to scraping web content for Q&A pairs.

[![LM Data Tools — Watch the Trailer](docs/images/lmdatatools-trailer-thumb.jpg)](https://youtu.be/ctGEgq_3W80)

> **[▶ Watch the 84-second trailer on YouTube](https://youtu.be/ctGEgq_3W80)** — see how one prompt moves through all 10 pipelines into a verified, fine-tune-ready dataset.

## Features

*   **Web-Based UI**: A clean and simple interface built with FastAPI to configure and run data synthesis jobs.
*   **Asynchronous Job Processing**: Handles multiple jobs in the background without blocking the UI.
*   **Real-Time Progress Tracking**: Monitor the status and progress of running jobs in real-time.
*   **Job Cancellation**: Cancel any running job from the UI; the subprocess is cleanly terminated and the job is marked as cancelled.
*   **Token Usage Tracking**: Completed jobs display total prompt and completion token counts in the UI and persist them in `metadata.json`.
*   **Schema Provenance**: Every output entry includes `_tool` and `_version` fields for traceability when mixing datasets.
*   **Automatic Retry**: Transient LLM errors (rate limits, timeouts, 5xx) are retried up to 3 times with jittered exponential backoff.
*   **Concurrent Generation**: Generation tools issue multiple LLM calls in flight at once (`LLM_CONCURRENCY`, default 8) instead of one request at a time — a large speedup against continuous-batching local servers (vLLM, SGLang) and rate-limited hosted APIs alike.
*   **Structured Quality Scoring**: Quality/confidence scores are requested as schema-constrained JSON rather than parsed out of free-form text, with automatic fallback for providers that don't support it.
*   **Checkpoint Resume**: Long-running jobs save intermediate checkpoints. If interrupted, they resume from where they left off instead of starting over.
*   **Tool-Calling Trace Synthesis**: DataCall injects validated `single`, `parallel`, `multi_hop`, `error_recovery`, and `no_tool` traces in ChatML (primary, unsloth-compatible dict arguments + per-entry `tools[]`) or ShareGPT (flattened `function_call`/`observation`) format, with per-tool call and success:failure telemetry persisted in `metadata.json`, dataset cards, and UI job cards.
*   **Tool-Calling Verification & Eval CLI**: `python -m datacore.tools.verify` validates serialized datasets, dry-runs Hugging Face `apply_chat_template` checks, and evaluates OpenAI-compatible endpoints on held-out `_eval` splits.
*   **Deduplication & Decontamination**: Generated datasets are deduplicated (exact match everywhere; near-duplicate TF-IDF checking in DataDoubler) with optional benchmark decontamination before the final file is written.
*   **Validation Split**: Optionally hold out a percentage of the finished dataset (default 5%) as a separate `_eval` file, kept out of the training file and reported in the dataset card.
*   **ChatML & Multi-Format Support**: Supports Alpaca, ShareGPT, ChatML (OpenAI messages schema), and Q&A formats across pipelines.
*   **Hugging Face Dataset Cards**: Each completed job generates a `README.md` with YAML front-matter, field descriptions, and an LLM-written summary — plus a Tool-Calling Quality & Coverage report for DataCall runs.
*   **Modular Toolset**: A suite of distinct tools for different synthetic data needs.
*   **Flexible LLM Configuration**: Supports various LLM providers, including OpenAI, Gemini, OpenRouter, and local models (e.g., via LM Studio, Ollama).
*   **Secure Credential Management**: API keys and other sensitive information are handled securely and not exposed in configuration files.

## The Tools

The suite includes the following tools, each tailored for a specific data generation task:

*   **DataBird**: Procedurally generates question-and-answer datasets based on a list of topics. Supports configurable dataset sizes, persona-styled answers, and checkpoint resume.
*   **DataQA**: Scrapes content from a list of source URLs (or uploaded files) and generates question-and-answer pairs based on the scraped information. Supports checkpoint resume across sources and chunks.
*   **DataConvo**: Generates multi-round conversations from a starting dataset (or expands existing `DataCall` traces while preserving Turn 1's tool calls). Supports an optional **`USE_TOOLS`** toggle (for `ChatML`/`ShareGPT` output) with configurable `Tool-Call Turn Probability`, toolset modes, checkpoint resume (including metrics), and `TOOL_STATS` telemetry.
*   **DataThink**: Adds inline `<think>...</think>` reasoning blocks to existing datasets (including `ChatML` and tool-bearing traces, injecting reasoning before tool calls and final answers). Supports three modes: `insert_reasoning`, `regenerate`, and `generate_new`, plus an optional **`USE_TOOLS`** toggle (`ChatML`/`ShareGPT`) to synthesize reasoning + validated tool traces from scratch.
*   **DataPersona**: Rewrites an existing dataset from the perspective of a defined "persona." Generates two candidate responses and selects the best one.
*   **DataWriter**: Generates a specified number of long-form documents on various subjects, useful for creating pre-training or document-based datasets. Supports checkpoint resume.
*   **DataMix**: Combines multiple datasets — from Hugging Face or local files — into a new dataset, allowing you to specify weights, subsets, and formats for each source. Preserves tool-calling traces intact (with uniform `tools` schema when mixed with plain rows) when targeting `ChatML` or `ShareGPT`.
*   **DataDoubler**: Expands a Q&A dataset by generating rephrased question variants with fresh answers. Each run doubles the working set (up to 16× original size). Supports persona-styled answers and checkpoint resume.
*   **DataCall**: Injects validated tool-calling traces (`single`, `parallel`, `multi_hop`, `error_recovery`, and `no_tool`) into existing datasets for agent fine-tuning. Supports three toolset modes (`builtin` 19-tool standard catalog, `custom` uploaded `tools.json`, and `synthesize` LLM-generated domain toolset), requires `ChatML` or `ShareGPT` output format, supports checkpoint resume (including metrics), and records per-tool call/success:failure telemetry. Note: **Min/Max Tools Offered** controls the size of each entry's `tools[]` menu (relevant tools plus unused distractors for the model to ignore, recommended `min >= 4`), *not* how many tools are called — the call count is determined by the interaction pattern.
*   **Reformat**: Converts a dataset between Alpaca, ShareGPT, ChatML, and Q&A formats — including lossless tool-bearing `ChatML ↔ ShareGPT` conversion (refusing lossy downgrades to `Alpaca`/`Q&A`).

Note: personas can be incorporated into the responses of DataBird, DataQA, DataConvo, DataDoubler, and DataCall.

## Getting Started

Follow these steps to get the DataSynthesis Suite up and running on your local machine.

### 1. Prerequisites

*   Python 3.8+
*   Pip for package management

### 2. Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/theprint/LMDataTools
    cd LMDataTools
    ```

2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up your environment:**
    ```bash
    cp .env.example .env
    ```
    Open `.env` and fill in your API key(s) for the LLM provider you want to use. For local models (LM Studio, Ollama), no key is needed — just set `LLM_PROVIDER=local` and the correct `LLM_BASE_URL_LOCAL`.

### 3. Running the Application

**Option A — Docker (recommended):**
```bash
docker compose up -d --build
```
This exposes the web UI on port `8910` and bind-mounts `./jobs` (outputs, metadata, `user_settings.json`) plus read-only catalogs (`./personas.json`, `./topics.json`, `./tools.json`).

**Option B — Local Python:**
1.  **Start the web server:**
    ```bash
    python webapp.py
    ```
    Or using Uvicorn for more control:
    ```bash
    uvicorn webapp:app --host 0.0.0.0 --port 8910 --reload
    ```

2.  **Access the web interface:**
    Open your web browser and navigate to `http://localhost:8910`.

## How to Use

1.  **Select a Tool**: From the main page, choose one of the available data synthesis tools.
2.  **Configure LLM Settings**: In the "LLM Settings" section, select your provider (e.g., OpenAI, Local), enter the Base URL, and provide an API key if required. You can fetch available models directly from your endpoint.
3.  **Set Job Parameters**: Fill in the specific parameters for the selected tool, such as the dataset name, topics, or source URLs.
4.  **Start the Job**: Click the "Run" button to start the data generation process.
5.  **Monitor Progress**: In the sidebar, you can see the real-time status and progress of your job. As will most loading bars, they are a bit wonky.
6.  **Download Output**: Once a job is completed, you can download the generated dataset as a `.zip` file directly from the jobs list.

### Verifying & Evaluating Tool-Calling Datasets

Use `datacore.tools.verify` to validate generated datasets (and catch silent `apply_chat_template` drops before training) or score a model checkpoint on a held-out `_eval` split:

```bash
# Validate schema, quality guards, pattern conformance, and optional HF chat template
python -m datacore.tools.verify check path/to/dataset.json [--tokenizer <hf_model_id>] [--output report.json]

# Evaluate any OpenAI-compatible endpoint on a held-out ChatML eval split
python -m datacore.tools.verify eval path/to/dataset_eval.json \
  --base-url http://localhost:1234/v1 \
  --model your-model-id \
  [--concurrency 4] [--output eval_report.json]
```

## Project Structure

```
LMDataTools/
├── datacore/             # Shared utilities (LLM client, config, personas, I/O, tools)
│   ├── cleaning/         # Text cleaning, dedup, and decontamination helpers
│   ├── io/               # Dataset I/O: format converters, loaders, splits, README cards
│   ├── llm/              # Unified LLM client with retry, concurrency, structured outputs
│   ├── personas/         # Persona loader and generator
│   └── tools/            # Tool-calling trace engine (Phase 1 / 2 / 2.1)
│       ├── schema.py     # Canonical Trace dataclasses, JSON-Schema validation, serializers
│       ├── registry.py   # Standard catalog (tools.json) and BYO toolset loader
│       ├── synthesizer.py# TraceSynthesizer, quality guards, coverage balancing, toolset gen
│       ├── metrics.py    # Thread-safe ToolMetrics, error detection, TOOL_STATS protocol
│       └── verify.py     # Dataset/template checker and OpenAI-compatible eval CLI
├── docs/
│   └── tool-calling-design.md  # Tool-calling architecture and phase status
├── tests/                # Unit and offline verification tests
├── webapp/               # Frontend static files (HTML, CSS, JS)
├── jobs/                 # Workspace for all jobs, logs, and outputs (gitignored)
├── databird.py           # Script for the DataBird tool
├── datacall.py           # Script for the DataCall tool
├── dataconvo.py          # Script for the DataConvo tool
├── datadoubler.py        # Script for the DataDoubler tool
├── datamix.py            # Script for the DataMix tool
├── datapersona.py        # Script for the DataPersona tool
├── dataqa.py             # Script for the DataQA tool
├── datathink.py          # Script for the DataThink tool
├── datawriter.py         # Script for the DataWriter tool
├── reformat.py           # Script for the Reformat tool
├── webapp.py             # Main FastAPI application and backend logic
├── personas.json         # Pre-defined personas for the DataPersona tool
├── topics.json           # Tiered list of topics for the DataBird/DataWriter tools
├── tools.json            # Standard 19-tool catalog for DataCall
├── Dockerfile            # Container image definition
├── docker-compose.yml    # Local Docker deployment (port 8910)
├── .env.example          # Environment variable template (copy to .env)
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

This project was created by Rasmus Rasmussen: [Blog](https://rasmusrasmussen.com) | [LinkedIn](https://www.linkedin.com/in/theprint/) | [GitHub](https://github.com/theprint) | [Huggingface](https://huggingface.co/theprint) | [Bluesky](https://bsky.app/rasmusrasmussen.com)
