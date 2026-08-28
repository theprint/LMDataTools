# Tool-Calling Traces — Design

Goal: generate datasets suitable for **agent-friendly fine-tuning** — conversations
where the assistant calls tools (one or several, in parallel or in sequence),
receives results, and answers. Traces must be **coherent** (tools fit the topic)
while allowing **variation** (which tools, how many, parallel vs sequential, or none).

Three-layer build:

1. **Engine in `datacore/tools/`** — canonical schema, tool registry/catalog, and the
   LLM synthesizer. Reusable by any tool.
2. **`datacall.py`** — standalone transformer that injects traces into an existing
   dataset (the dataconvo / datadoubler pattern). First shippable deliverable.
3. **`USE_TOOLS` toggle** in conversation-producing generators (dataconvo, datathink)
   as a fast follow, once the engine exists.

This document specifies **Phase 1 only**: the data contract + catalog. No synthesizer,
no `datacall.py`, no webapp wiring yet — those target the stable contract Phase 1 lays down.

---

## Why ChatML is the primary target

Tool calling is multi-turn and supports parallelism. ChatML / OpenAI messages models
this natively and is the de-facto chat-template standard (Hermes, Qwen, Llama-3.1):

- assistant turn carries a **list** of `tool_calls`, each with a unique `id`
- each call is answered by a `role:"tool"` message keyed by `tool_call_id`
- the available tools are declared in a top-level `tools` array

ShareGPT's `function_call` / `observation` convention is one-call-per-turn; parallel
calls get **flattened to sequential** pairs on downgrade. Alpaca / flat Q&A cannot
express traces — tool-bearing data is **restricted to chatml/sharegpt** output. The webapp
disables all tool-related UI when an incompatible output format (alpaca / qa) is selected.

**Trainer target: unsloth** (HuggingFace `apply_chat_template`). This pins two conventions:
tool-call `arguments` are a **dict**, not a JSON string (the OpenAI wire format's
stringified arguments cause errors/odd behavior in Transformers), and the `tools` catalog
is a list of JSON-schema dicts. The catalog is stored **per entry** so each record is
self-contained (`apply_chat_template(messages, tools=entry["tools"])`).

| Target    | Tool support                                    | Role               |
|-----------|-------------------------------------------------|--------------------|
| ChatML    | native `tool_calls[]` + `role:"tool"` + `tools[]` | **primary**        |
| ShareGPT  | `function_call` / `observation` (glaive/axolotl) | secondary, flattened |
| Alpaca/QA | none                                            | refused / skipped  |

---

## Canonical schema (`datacore/tools/schema.py`)

Internal representation stays compatible with the existing `_conversations` fast-path in
`datacore/io/formats.py`, so serialization is mostly a matter of emitting extra fields.

- `ToolDefinition`: `name`, `description`, `parameters` (JSON Schema), `domain`, `tags[]`
- `ToolCall`: `id`, `name`, `arguments` (dict)
- `ToolResult`: `tool_call_id`, `name`, `content` (string — simulated API output, usually JSON)
- A trace is a list of turns where:
  - a user turn is `{role: user, content}`
  - an assistant **call** turn is `{role: assistant, content?, tool_calls: [ToolCall, ...]}`
    (list ⇒ parallel calls in one response)
  - a **result** turn is `{role: tool, tool_call_id, name, content}` (one per call)
  - the trace ends on an assistant text turn that uses the results
- Multi-hop = repeated (assistant-call → results) groups before the final answer.
- The plan is a small **call graph**: groups that fire together, ordered by dependency.

### Validation
- `validate_arguments(call, tool_def)` — arguments conform to the tool's JSON Schema.
- `validate_trace(trace)` — every call has exactly one matching result id; every result
  references a real call; calls reference declared tools; trace ends on assistant text.

---

## Registry (`datacore/tools/registry.py` + `tools.json`)

Mirrors `datacore/personas/loader.py`:

- `get_tool(name)`, `list_tools(domain=None, tags=None)`
- `load_toolset(path)` — bring-your-own schemas from the import dir
- `tools.json` holds the **standard package** (catalog below): each entry is an
  OpenAI-style function schema plus `domain` / `tags` metadata.

Two catalog modes for coverage across arbitrary topics:
- **builtin** — the standard package (common archetypes).
- **synthesize** — an upfront pass invents a coherent toolset fitting the corpus topics,
  then traces are generated against it. (Phase 2 concern; noted here for context.)

---

## Format serialization (`datacore/io/formats.py` extensions)

- `to_chatml`: emit `assistant.tool_calls` (id, `function.name`, `function.arguments`
  as a **dict** — see trainer note), `role:"tool"` results (with `name`), top-level
  `tools[]` as JSON-schema dicts. `content: null` on pure call turns.
- `to_sharegpt`: emit `function_call` / `observation` turns; flatten parallel calls to
  sequential pairs; declare tools in the system turn.
- `apply_output_format`: route tool-bearing data only to chatml/sharegpt; refuse (or
  skip with a clear warning) for alpaca/qa.
- `detect_format`: recognize tool-bearing chatml (messages with `tool_calls` / `tool`
  role) and sharegpt (`function_call` / `observation` froms).
- Tool-aware reader so downstream tools (dataconvo, datamix, reformat) don't choke on
  traces when re-ingesting.

### Golden fixtures
Two locked traces — one **parallel**, one **multi-hop** — serialized to both chatml and
sharegpt, to pin the contract before the synthesizer is built.

---

## Standard tool package (finalized — 19 tools)

Principle: cover the **archetypes** of tool interaction, not every tool. If the archetypes
are present, the call *patterns* transfer even when a user's real agent has different
concrete tools. Membership was cross-referenced against the built-in tool surfaces of two
real agents — [OpenClaw](https://docs.openclaw.ai/tools) and Hermes Agent — so the set
mirrors vocabulary models will actually meet downstream.

Concrete names are representatives, not an exhaustive API surface. Grouped by archetype:

### Read / retrieve
| Tool | Key args | Archetype |
|------|----------|-----------|
| `web_search` | query, num_results? | open-web search |
| `fetch_url` | url | fetch a specific resource |
| `kb_search` | query, top_k? | private RAG retrieval |
| `get_document` | doc_id | fetch a retrieved doc (hop partner) |
| `search_files` | pattern, path? | grep/find across files |
| `read_file` | path | read a file (hop partner) |
| `query_database` | sql | structured query |

### Compute
| Tool | Key args | Archetype |
|------|----------|-----------|
| `execute_python` | code | run code / data analysis |
| `run_shell` | command | synchronous shell command |
| `calculator` | expression | cheap compute; the call-vs-decline boundary |

### Mutate (working state)
| Tool | Key args | Archetype |
|------|----------|-----------|
| `write_file` | path, content | create / overwrite a file |
| `edit_file` | path, patch | targeted edit / apply-patch |

### Async / long-running
| Tool | Key args | Archetype |
|------|----------|-----------|
| `start_process` | command | launch a long-running job → returns job_id |
| `check_process` | job_id | poll status / output of a job |
| `sleep` | seconds | wait primitive between launch and poll |

### Manage / schedule / delegate
| Tool | Key args | Archetype |
|------|----------|-----------|
| `manage_cron` | action (create/update/delete), schedule, command | scheduled-task CRUD |
| `delegate_task` | task, context? | hand work to a sub-agent (decompose & delegate) |

### Ground / external API
| Tool | Key args | Archetype |
|------|----------|-----------|
| `get_current_datetime` | timezone? | ground time-relative questions |
| `get_weather` | location, date? | representative parameterized external API |

### Designed-for pairings
- **Parallel** (one assistant turn, multiple calls): `web_search` ×2 + `kb_search` +
  `search_files` — the canonical example.
- **Multi-hop**: `web_search`→`fetch_url`; `kb_search`→`get_document`;
  `search_files`→`read_file`→`edit_file`; `query_database`→`calculator`;
  `start_process`→`sleep`→`check_process` (the async pattern, which makes a lone
  `sleep` coherent).

### Deliberately excluded
- **Thin wrappers over a single external API call** that teach no new call pattern:
  `image_generate`, `send_message`, `x_search`, `music_generate`, `tts`, `get_stock_price`.
  (`get_weather` is the *one* retained representative of this whole class.)
- **BYO / runtime-specific**: maps/directions, vision/computer-use, specific SaaS
  (Jira/Slack/Notion), session/gateway meta-tools, OAuth/pagination/upload mechanics.
