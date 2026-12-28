"""Check the async speculative decoding fuzzer against a vLLM checkout named by VLLM_SRC.

The clean run must pass and reach the paths it models.
Every injected defect must fail in every seed.
A missing VLLM_SRC is an error, not a skip, so a run without vLLM cannot look like a pass.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FUZZER = Path(__file__).resolve().parent.parent / "async-spec-decode" / "fuzz_async_spec.py"

# The configuration the README documents, with a sliding-window group.
RUN = ["--window", "8", "--spec-k", "2", "--depth", "3", "--seeds", "6", "--steps", "300"]


def run(*args: str) -> tuple[int, dict]:
    src = os.environ.get("VLLM_SRC")
    if not src:
        pytest.fail("set VLLM_SRC to a vLLM checkout")
    src = str(Path(src).resolve())
    env = {
        **os.environ,
        "PYTHONPATH": src,
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    }
    proc = subprocess.run(
        [sys.executable, str(FUZZER), *args],
        cwd=src, env=env, capture_output=True, text=True, timeout=900,
    )
    lines = proc.stdout.strip().splitlines()
    assert lines, f"no summary line (exit {proc.returncode}):\n{proc.stderr[-3000:]}"
    return proc.returncode, json.loads(lines[-1])


def test_clean_run_reaches_every_modeled_path():
    code, s = run(*RUN)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("checked_reads", "rejected_drafts", "rows_behind_optimistic_start",
                "resumed_or_hit", "aborts", "cache_resets"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("no_rollback", "holding other KV"),
        ("swa_ignore_in_flight", "from a free block"),
        ("worker_no_rollback", "the worker has"),
    ],
)
def test_injected_defect_is_caught_in_every_seed(mutation, message):
    code, s = run(*RUN, "--mutate", mutation)
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]
    assert any(message in e for e in s["errors"]), s["errors"]


# The CPU offload tier, with transfers that finish up to three steps late and small sync loads.
OFFLOAD = [*RUN, "--offload", "--lag", "3", "--sync-load-bytes", "1024"]


def test_offload_run_is_clean_and_reaches_every_transfer_path():
    code, s = run(*OFFLOAD)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("store_jobs", "load_jobs", "sync_loads", "flushed_jobs", "resumed_or_hit"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"


def test_ignoring_jobs_to_flush_is_caught_in_every_seed():
    # The scheduler reuses a block only after it asked the worker to flush the store reading it.
    code, s = run(*OFFLOAD, "--mutate", "ignore_flush")
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]
    assert any("after it was overwritten" in e for e in s["errors"]), s["errors"]


# Async loads only, a fifth of the transfers fail; the window gives two groups, so a
# failed load is reported by request rather than by block.
FAILING = [*RUN, "--offload", "--lag", "3", "--fail-rate", "0.2"]


@pytest.mark.parametrize("window", ["8", "0"])
def test_failed_transfers_run_clean(window):
    code, s = run(*FAILING, "--window", window)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("failed_loads", "failed_stores", "load_jobs"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"


@pytest.mark.parametrize("window", ["8", "0"])
def test_hiding_a_failed_load_is_caught_in_every_seed(window):
    code, s = run(*FAILING, "--window", window, "--mutate", "hide_failed_loads")
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]
    assert any("holding a load in flight" in e for e in s["errors"]), s["errors"]
