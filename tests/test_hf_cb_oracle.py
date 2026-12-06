"""Check the transformers continuous batching fuzzer against the installed transformers.

The clean runs must pass and reach the features they claim to cover, every injected defect must fail,
and the CPU swap pool crash must still reproduce.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent / "hf-continuous-batching"
CRASH = "crash at generation/continuous_batching/cache_allocators/cache_pool.py:48 via _reserve_cpu_blocks"


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, str(HERE / script), *args],
                          cwd=HERE, env=env, capture_output=True, text=True, timeout=900)


def summary(proc: subprocess.CompletedProcess) -> dict:
    lines = proc.stdout.strip().splitlines()
    assert lines, f"no summary line (exit {proc.returncode}):\n{proc.stderr[-3000:]}"
    return json.loads(lines[-1])


# A clean pass only means something for the features the run actually reached.
REACHED = [
    "kv_rows_checked", "sliding_wrap_reads", "sliding_wrap_writes", "slot_reuse_by_other_request", "prefix_hits",
    "dedup_swaps", "cached_block_evictions", "forks", "soft_resets", "chunked_prefill_steps", "cancels", "drained",
]


def test_clean_run_has_no_mismatch_and_reaches_the_features():
    proc = run("fuzz_hf_cb.py", "--seeds", "0:60", "--no-cpu-offload")
    s = summary(proc)
    assert proc.returncode == 0, s["first_failures"]
    assert s["status"] == {"pass": 60}
    assert set(s["layouts"]) == {"full_attention", "sliding_attention", "hybrid"}
    for counter in REACHED:
        assert s["counters"].get(counter, 0) > 0, counter


def test_cpu_offload_run_fails_only_on_the_known_crash():
    proc = run("fuzz_hf_cb.py", "--seeds", "0:60")
    s = summary(proc)
    assert s["counters"]["cpu_offloads"] > 0
    assert s["counters"]["cpu_restores"] > 0
    assert s["status"].get("pass", 0) > 0
    for kind in s["fail_kinds"]:
        assert kind.startswith(CRASH), kind


INJECTED = {
    "double_alloc": {"read", "write"},
    "ring_off_by_one": {"read"},
    "release_ignores_refcount": {"read", "write"},
}


@pytest.mark.parametrize("inject", INJECTED)
def test_injected_defect_is_caught(inject):
    proc = run("fuzz_hf_cb.py", "--seeds", "0:30", "--no-cpu-offload", "--inject", inject)
    s = summary(proc)
    assert proc.returncode == 1
    assert s["status"].get("fail", 0) > 0
    assert set(s["fail_kinds"]) <= INJECTED[inject], s["fail_kinds"]


def test_minimal_repro_reports_defect():
    proc = run("repro_cpu_swap_reserve_crash.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr[-3000:]
    assert "Cannot pop 2 leaves from a tree with 1 leaves" in proc.stdout
