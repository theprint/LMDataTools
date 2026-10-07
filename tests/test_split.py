# tests/test_split.py
"""
Tests for datacore/io/split.py — the deterministic train/eval split applied
at the end of every tool's pipeline, and the paired-file writer that backs
the README's split-awareness (see datacore/io/readme.py:_find_split_pair).

Run directly:  python tests/test_split.py
Or via pytest: pytest tests/test_split.py
"""

import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datacore.io.split import split_eval, save_split  # noqa: E402


# ---------------------------------------------------------------------------
# split_eval
# ---------------------------------------------------------------------------

def test_split_eval_basic_ratio():
    data = [{"i": i} for i in range(100)]
    train, eval_ = split_eval(data, 0.1, seed=42)
    assert len(train) == 90
    assert len(eval_) == 10


def test_split_eval_no_overlap_and_full_coverage():
    data = [{"i": i} for i in range(50)]
    train, eval_ = split_eval(data, 0.2, seed=1)
    train_ids = {e["i"] for e in train}
    eval_ids = {e["i"] for e in eval_}
    assert train_ids.isdisjoint(eval_ids)
    assert train_ids | eval_ids == set(range(50))


def test_split_eval_is_deterministic_for_same_seed():
    data = [{"i": i} for i in range(100)]
    _, eval_a = split_eval(data, 0.1, seed=42)
    _, eval_b = split_eval(data, 0.1, seed=42)
    assert [e["i"] for e in eval_a] == [e["i"] for e in eval_b]


def test_split_eval_different_seeds_can_differ():
    data = [{"i": i} for i in range(200)]
    _, eval_a = split_eval(data, 0.1, seed=1)
    _, eval_b = split_eval(data, 0.1, seed=2)
    assert [e["i"] for e in eval_a] != [e["i"] for e in eval_b]


def test_split_eval_disabled_returns_data_unchanged():
    data = [{"i": i} for i in range(10)]
    train, eval_ = split_eval(data, 0)
    assert train is data
    assert eval_ == []


def test_split_eval_too_few_entries_skips_split():
    train, eval_ = split_eval([{"i": 1}], 0.5)
    assert eval_ == []


def test_split_eval_ratio_capped_at_half():
    data = [{"i": i} for i in range(10)]
    train, eval_ = split_eval(data, 0.9)  # requesting 90% eval gets capped to 50%
    assert len(eval_) <= 5


def test_split_eval_always_leaves_at_least_one_train_example():
    data = [{"i": i} for i in range(4)]
    train, eval_ = split_eval(data, 0.5)
    assert len(train) >= 1


# ---------------------------------------------------------------------------
# save_split
# ---------------------------------------------------------------------------

def test_save_split_writes_train_eval_pair():
    tmpdir = tempfile.mkdtemp()
    try:
        base = os.path.join(tmpdir, "mydata-1.0k-alpaca.json")
        train_path, eval_path = save_split([{"a": 1}], [{"b": 2}], base)

        assert train_path == os.path.join(tmpdir, "mydata-1.0k-alpaca_train.json")
        assert eval_path == os.path.join(tmpdir, "mydata-1.0k-alpaca_eval.json")
        assert os.path.exists(train_path) and os.path.exists(eval_path)

        with open(train_path) as f:
            assert json.load(f) == [{"a": 1}]
        with open(eval_path) as f:
            assert json.load(f) == [{"b": 2}]
    finally:
        shutil.rmtree(tmpdir)


def test_save_split_single_file_when_no_eval_data():
    tmpdir = tempfile.mkdtemp()
    try:
        base = os.path.join(tmpdir, "single.json")
        train_path, eval_path = save_split([{"a": 1}], [], base)

        assert train_path == base
        assert eval_path is None
        assert os.path.exists(base)
        with open(base) as f:
            assert json.load(f) == [{"a": 1}]
    finally:
        shutil.rmtree(tmpdir)


if __name__ == "__main__":
    import inspect
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL  {name}: {e}")
    print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
    sys.exit(1 if failures else 0)
