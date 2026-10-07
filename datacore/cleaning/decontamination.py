# datacore/cleaning/decontamination.py
"""
Optional benchmark-decontamination check.

Flags/removes dataset entries that overlap significantly with common eval
benchmarks (MMLU, GSM8K, HellaSwag, TruthfulQA), using the 13-gram overlap
method used in GPT-3/Llama-style decontamination write-ups: if a generated
entry shares an unusually long word sequence with a benchmark question, it's
treated as contaminated rather than independently generated.

Off by default everywhere. This is a **global** Preferences toggle, not a
per-tool setting — enabling it downloads (once per benchmark, cached on disk
by the `datasets` library) and scans a real corpus, which takes real time and
isn't something every run needs.
"""

from typing import Any, Callable, Iterable, List, Optional, Set, Tuple

NGRAM_SIZE = 13

# (dataset_id, subset, split) — kept small and well-known rather than exhaustive.
DEFAULT_BENCHMARKS: List[Tuple[str, Optional[str], str]] = [
    ("cais/mmlu", "all", "test"),
    ("openai/gsm8k", "main", "test"),
    ("Rowan/hellaswag", None, "validation"),
    ("truthful_qa", "generation", "validation"),
]

MAX_EXAMPLES_PER_BENCHMARK = 2000

# Process-local cache: the benchmark corpus is loaded at most once per tool
# run (each tool invocation is its own subprocess), not once globally, but
# still avoids re-downloading/re-shingling across multiple calls within the
# same run (e.g. dataqa validating pairs from several chunks).
_shingle_cache: Optional[Set[str]] = None


def _shingles(text: str, n: int = NGRAM_SIZE) -> Set[str]:
    words = text.lower().split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def load_benchmark_shingles(
    benchmarks: Optional[List[Tuple[str, Optional[str], str]]] = None,
    max_examples_per_benchmark: int = MAX_EXAMPLES_PER_BENCHMARK,
) -> Set[str]:
    """Download (disk-cached via the `datasets` library) and shingle a preset
    of common eval benchmarks into one combined n-gram set.

    A benchmark that fails to load (no network, HF outage, renamed dataset)
    is logged and skipped rather than failing the whole check — decontamination
    is a best-effort safety net, not something that should crash a job over
    a single unreachable benchmark.
    """
    from datasets import load_dataset

    benchmarks = benchmarks or DEFAULT_BENCHMARKS
    all_shingles: Set[str] = set()

    for name, subset, split in benchmarks:
        try:
            ds = load_dataset(name, subset, split=split) if subset else load_dataset(name, split=split)
        except Exception as exc:
            print(f"[decontamination] Could not load benchmark '{name}': {exc}")
            continue

        count = 0
        for row in ds:
            text = " ".join(str(v) for v in row.values() if isinstance(v, str))
            all_shingles |= _shingles(text)
            count += 1
            if count >= max_examples_per_benchmark:
                break
        print(f"[decontamination] Loaded {count} example(s) from {name}")

    return all_shingles


def check_contamination(
    data: List[Any],
    text_fn: Callable[[Any], str],
    benchmark_shingles: Set[str],
    overlap_threshold: int = 1,
) -> Tuple[List[Any], int]:
    """Remove entries whose text shares >= overlap_threshold n-gram shingles
    with the benchmark corpus. Returns (clean_data, removed_count).
    """
    if not benchmark_shingles or not data:
        return data, 0

    clean = []
    removed = 0
    for entry in data:
        text = text_fn(entry) or ""
        if len(_shingles(text) & benchmark_shingles) >= overlap_threshold:
            removed += 1
            continue
        clean.append(entry)

    if removed:
        noun = "entry" if removed == 1 else "entries"
        print(
            f"[decontamination] Removed {removed} {noun} overlapping known eval "
            f"benchmarks; {len(clean)} remain."
        )
    return clean, removed


def maybe_decontaminate(
    data: List[Any],
    text_fn: Callable[[Any], str],
    enabled: bool,
    overlap_threshold: int = 1,
) -> List[Any]:
    """One-call integration point for tools: no-op unless *enabled*, and
    lazily loads/caches the benchmark corpus only the first time it's
    actually needed within this process — so a disabled (the default) run
    pays zero cost for this feature.
    """
    global _shingle_cache
    if not enabled or not data:
        return data

    if _shingle_cache is None:
        print("[decontamination] Loading benchmark corpus (first use this run — this adds time)...")
        _shingle_cache = load_benchmark_shingles()

    clean, _ = check_contamination(data, text_fn, _shingle_cache, overlap_threshold)
    return clean
