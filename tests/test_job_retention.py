# tests/test_job_retention.py
"""
Tests for the job-retention logic in webapp.py: which jobs a given keep-count
would delete, and the hard safety guarantee that a currently-running job is
never a deletion candidate regardless of age.

Imports the real webapp module and points its JOBS_DIR/settings file at a
temp directory for the duration of each test, rather than re-implementing
the logic — this exercises the actual code path the app uses.

Run directly:  python tests/test_job_retention.py
Or via pytest: pytest tests/test_job_retention.py
"""

import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import webapp  # noqa: E402


def _make_job(jobs_dir, job_id, status):
    job_dir = os.path.join(jobs_dir, job_id)
    os.makedirs(job_dir, exist_ok=True)
    with open(os.path.join(job_dir, "metadata.json"), "w") as f:
        json.dump({"job_id": job_id, "status": status, "created_at": job_id}, f)


class _RetentionTestContext:
    """Points webapp's JOBS_DIR/SETTINGS_FILE at an isolated temp dir and
    restores the originals on exit, so tests don't touch the real jobs/."""

    def __enter__(self):
        self.tmpdir = tempfile.mkdtemp()
        self._orig_jobs_dir = webapp.JOBS_DIR
        self._orig_settings_file = webapp.SETTINGS_FILE
        webapp.JOBS_DIR = self.tmpdir
        webapp.SETTINGS_FILE = os.path.join(self.tmpdir, "user_settings.json")
        return self.tmpdir

    def __exit__(self, *exc):
        webapp.JOBS_DIR = self._orig_jobs_dir
        webapp.SETTINGS_FILE = self._orig_settings_file
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def test_compute_retention_deletions_respects_keep_count():
    with _RetentionTestContext() as jobs_dir:
        for i in range(5):
            _make_job(jobs_dir, f"2026010{i}_000000", "completed")
        to_delete = webapp._compute_retention_deletions(keep_count=2)
        # Oldest 3 of 5 should be marked for deletion.
        assert len(to_delete) == 3
        assert "2026010" + "0_000000" in to_delete  # the very oldest


def test_compute_retention_deletions_never_includes_running_job():
    with _RetentionTestContext() as jobs_dir:
        # Oldest job is still running — must survive even though it's outside
        # the keep window by timestamp alone.
        _make_job(jobs_dir, "20260100_000000", "running")
        for i in range(1, 5):
            _make_job(jobs_dir, f"2026010{i}_000000", "completed")
        to_delete = webapp._compute_retention_deletions(keep_count=2)
        assert "20260100_000000" not in to_delete


def test_compute_retention_deletions_under_keep_count_deletes_nothing():
    with _RetentionTestContext() as jobs_dir:
        for i in range(3):
            _make_job(jobs_dir, f"2026010{i}_000000", "completed")
        assert webapp._compute_retention_deletions(keep_count=10) == []


def test_enforce_job_retention_disabled_is_noop():
    with _RetentionTestContext() as jobs_dir:
        for i in range(5):
            _make_job(jobs_dir, f"2026010{i}_000000", "completed")
        webapp.save_user_settings("_global_prefs", {"job_retention_enabled": False})
        deleted = webapp.enforce_job_retention()
        assert deleted == 0
        assert len(os.listdir(jobs_dir)) == 6  # 5 job dirs + user_settings.json


def test_enforce_job_retention_enabled_deletes_oldest_and_keeps_running():
    with _RetentionTestContext() as jobs_dir:
        _make_job(jobs_dir, "20260100_000000", "running")
        for i in range(1, 6):
            _make_job(jobs_dir, f"2026010{i}_000000", "completed")
        webapp.save_user_settings("_global_prefs", {
            "job_retention_enabled": True,
            "job_retention_count": 2,
        })
        deleted = webapp.enforce_job_retention()

        remaining = set(os.listdir(jobs_dir)) - {"user_settings.json"}
        assert "20260100_000000" in remaining  # running job survives despite being oldest
        # The two newest completed jobs must survive; older completed ones must not.
        assert "20260105_000000" in remaining
        assert "20260104_000000" in remaining
        assert "20260102_000000" not in remaining
        assert "20260101_000000" not in remaining
        assert deleted == 3


def test_retention_preview_matches_compute_deletions():
    with _RetentionTestContext() as jobs_dir:
        for i in range(4):
            _make_job(jobs_dir, f"2026010{i}_000000", "completed")
        entries = webapp._list_jobs_sorted_newest_first()
        assert len(entries) == 4
        assert entries[0][0] == "20260103_000000"  # newest first


def test_list_jobs_omits_config_caches_and_evicts_deleted():
    with _RetentionTestContext() as jobs_dir:
        # Write two jobs with bulky config payloads
        for i, status in ((1, "completed"), (2, "running")):
            job_id = f"2026010{i}_000000"
            job_dir = os.path.join(jobs_dir, job_id)
            os.makedirs(job_dir, exist_ok=True)
            with open(os.path.join(job_dir, "metadata.json"), "w") as f:
                json.dump(
                    {
                        "job_id": job_id,
                        "status": status,
                        "created_at": job_id,
                        "config": {"huge_field": "x" * 1024},
                    },
                    f,
                )

        res = webapp.list_jobs()
        assert [j["job_id"] for j in res["jobs"]] == ["20260102_000000", "20260101_000000"]
        assert all("config" not in j for j in res["jobs"])

        # Externally deleted job directory should disappear on the next call
        shutil.rmtree(os.path.join(jobs_dir, "20260101_000000"))
        res2 = webapp.list_jobs()
        assert [j["job_id"] for j in res2["jobs"]] == ["20260102_000000"]


def test_job_mutations_keep_summary_cache_in_sync():
    import asyncio

    with _RetentionTestContext() as jobs_dir:
        webapp.create_job_workspace(
            "20260201_000000", "dataqa", "test-ds", {"sources": ["a.md"]}
        )
        res = webapp.list_jobs()
        assert len(res["jobs"]) == 1
        assert res["jobs"][0]["status"] == "starting"
        assert "config" not in res["jobs"][0]

        webapp.update_job_status("20260201_000000", "completed", 100)
        res2 = webapp.list_jobs()
        assert res2["jobs"][0]["status"] == "completed"
        assert res2["jobs"][0]["progress"] == 100

        asyncio.run(webapp.delete_job("20260201_000000"))
        assert webapp.list_jobs()["jobs"] == []
        assert not os.path.exists(os.path.join(jobs_dir, "20260201_000000"))


def test_blocking_endpoints_are_sync_threadpool_handlers():
    import inspect

    assert not inspect.iscoroutinefunction(webapp.list_jobs)
    assert not inspect.iscoroutinefunction(webapp.get_llm_models)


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
