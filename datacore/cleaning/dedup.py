# datacore/cleaning/dedup.py
"""
Dataset-level deduplication.

Applied once over the **full accumulated output list** right before the
eval split (see datacore/io/split.py) — as distinct from the narrower
per-response dedup some tools already do while parsing a single LLM call's
output (e.g. dataqa.extract_qa_pairs), which only catches duplicates the
model repeats within one reply.
"""

from typing import Any, Callable, Dict, Iterable, List, Optional

from datacore.cleaning.validation import is_blank_response

MAX_NEAR_DEDUP_ITEMS = 20_000


def exact_dedup(
    data: List[Dict[str, Any]],
    key_fn: Callable[[Dict[str, Any]], Any],
    required_fn: Optional[Callable[[Dict[str, Any]], Iterable[Any]]] = None,
) -> List[Dict[str, Any]]:
    """Remove exact duplicates using ``key_fn(entry)`` as the identity.

    Keeps the first occurrence of each key. ``key_fn`` should return a
    hashable, case/whitespace-normalized value (e.g.
    ``lambda e: (e["question"].strip().lower(), e["answer"].strip().lower())``).

    If ``required_fn`` is given, it returns the response values of an entry
    that must carry content (e.g. ``lambda e: [e["answer"]]``). Entries where
    any of them is blank (see ``is_blank_response``) are dropped in the same
    pass, before ``key_fn`` runs, so blanks never reach it.
    """
    seen = set()
    deduped = []
    blank = 0
    for entry in data:
        if required_fn is not None and any(is_blank_response(v) for v in required_fn(entry)):
            blank += 1
            continue
        key = key_fn(entry)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entry)

    if blank:
        noun = "entry" if blank == 1 else "entries"
        print(f"[dedup] Removed {blank} {noun} with a blank response.")
    duplicates = len(data) - blank - len(deduped)
    if duplicates:
        print(f"[dedup] Removed {duplicates} exact duplicate(s); {len(deduped)} entries remain.")
    return deduped


def near_dedup(
    data: List[Dict[str, Any]],
    text_fn: Callable[[Dict[str, Any]], str],
    threshold: float = 0.92,
    max_items: int = MAX_NEAR_DEDUP_ITEMS,
) -> List[Dict[str, Any]]:
    """Remove near-duplicates via pairwise TF-IDF cosine similarity.

    Off by default in most tools (opt in via config) since it's O(n^2) in
    both time and memory — the full similarity matrix for *n* items is
    ``n*n`` floats. Above ``max_items`` the check is skipped entirely with a
    warning rather than risking a multi-GB allocation on a large dataset.

    For each pair with similarity >= *threshold*, the later entry is
    dropped and kept out of further comparisons (so a cluster of near-dupes
    collapses to one representative, not just pairwise removal).
    """
    if len(data) < 2:
        return data
    if len(data) > max_items:
        print(
            f"[dedup] Skipping near-duplicate check: {len(data)} entries exceeds the "
            f"{max_items}-entry safety cap for pairwise similarity."
        )
        return data

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    texts = [text_fn(e) or "" for e in data]
    try:
        vectors = TfidfVectorizer(stop_words="english", min_df=1).fit_transform(texts)
    except ValueError:
        # e.g. every text is empty/stopwords-only — nothing meaningful to compare
        return data

    sims = cosine_similarity(vectors)
    np.fill_diagonal(sims, 0.0)

    keep = np.ones(len(data), dtype=bool)
    for i in range(len(data)):
        if not keep[i]:
            continue
        dup_idx = np.where((sims[i] >= threshold) & keep)[0]
        dup_idx = dup_idx[dup_idx > i]
        keep[dup_idx] = False

    removed = int((~keep).sum())
    if removed:
        print(
            f"[dedup] Removed {removed} near-duplicate(s) (similarity >= {threshold}); "
            f"{int(keep.sum())} entries remain."
        )
    return [e for e, k in zip(data, keep) if k]
