# datacore/io/split.py
"""
Deterministic train/eval split, applied once at the end of a tool's
pipeline — after dedup, before (or during) final-format output.

Off by default across every tool (``EVAL_SPLIT_ENABLED = False``). When
enabled, ``EVAL_SPLIT_RATIO`` defaults to 0.05 (5%): enough for a stable
held-out signal on a few hundred to a few thousand examples, without
sacrificing much of a synthetic run's generation budget to data that never
trains on.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

from datacore.io.json_ops import save_json

DEFAULT_EVAL_SPLIT_RATIO = 0.05


def split_eval(
    data: List[Dict[str, Any]],
    ratio: float,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split *data* into ``(train, eval)`` via a deterministic seeded shuffle.

    Returns ``(data, [])`` unchanged if *ratio* is <= 0 or there are too few
    entries to split meaningfully (< 2). Ratio is capped at 0.5 — eval
    should never end up the majority split even if misconfigured.
    """
    if ratio <= 0 or len(data) < 2:
        return data, []

    ratio = min(ratio, 0.5)
    eval_count = max(1, round(len(data) * ratio))
    eval_count = min(eval_count, len(data) - 1)  # always leave >= 1 train example

    import random
    indices = list(range(len(data)))
    random.Random(seed).shuffle(indices)
    eval_idx = set(indices[:eval_count])

    train = [d for i, d in enumerate(data) if i not in eval_idx]
    eval_ = [d for i, d in enumerate(data) if i in eval_idx]
    print(f"[split] {len(train)} train / {len(eval_)} eval (target ratio {ratio:.0%})")
    return train, eval_


def save_split(
    train_data: List[Dict[str, Any]],
    eval_data: List[Dict[str, Any]],
    base_filepath: str,
) -> Tuple[str, Optional[str]]:
    """Save train/eval data next to each other as ``<stem>_train<ext>`` /
    ``<stem>_eval<ext>``.

    If *eval_data* is empty (split disabled or too little data), saves a
    single file at *base_filepath* unchanged — fully backward compatible
    with tools/README generation that expect one output file.

    Returns ``(train_path, eval_path)`` — ``eval_path`` is ``None`` in the
    single-file case.
    """
    if not eval_data:
        save_json(train_data, base_filepath)
        return base_filepath, None

    root, ext = os.path.splitext(base_filepath)
    train_path = f"{root}_train{ext}"
    eval_path = f"{root}_eval{ext}"
    save_json(train_data, train_path)
    save_json(eval_data, eval_path)
    return train_path, eval_path
