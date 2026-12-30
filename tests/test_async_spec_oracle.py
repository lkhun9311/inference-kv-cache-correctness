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


def vllm_src() -> Path:
    src = os.environ.get("VLLM_SRC")
    if not src:
        pytest.fail("set VLLM_SRC to a vLLM checkout")
    return Path(src).resolve()


def fuzz(*args: str) -> subprocess.CompletedProcess:
    src = str(vllm_src())
    env = {
        **os.environ,
        "PYTHONPATH": src,
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    }
    return subprocess.run(
        [sys.executable, str(FUZZER), *args],
        cwd=src, env=env, capture_output=True, text=True, timeout=900,
    )


def run(*args: str) -> tuple[int, dict]:
    proc = fuzz(*args)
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
    assert s["evicted_under_load"] == 0, s["totals"]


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


def test_sliding_window_chunk_with_a_null_block_reproduces_vllm_77321():
    # Four 2-token blocks per CPU chunk and a 5-token window: a chunk is stored while its
    # leading window blocks are already null, and a shorter prefix hit later loads one.
    # vllm#77329 (required_suffix_blocks) refuses such chunks.
    # The marker moved from offloading/state.py to offloading/scheduler/state.py upstream.
    offloading = Path(os.environ["VLLM_SRC"], "vllm/distributed/kv_transfer/kv_connector/v1/offloading")
    fixed = any("required_suffix_blocks" in f.read_text() for f in offloading.rglob("*.py"))
    code, s = run(
        "--offload", "--lag", "3", "--spec-k", "2", "--sync", "--block-size", "2",
        "--window", "5", "--num-blocks", "64", "--blocks-per-chunk", "4",
        "--seeds", "2", "--steps", "300",
    )
    if fixed:
        assert (code, s["mismatches"]) == (0, 0), s["errors"]
    else:
        assert s["mismatches"] == 1, s["errors"]
        assert "group 1 reads position 19" in s["errors"][0], s["errors"]


def test_acking_a_transfer_before_its_data_moves_is_caught_in_every_seed():
    # The scheduler frees a store's source block, or runs a loading request, once the worker
    # reports the job done; reporting it at submission lets both happen mid-transfer.
    code, s = run(*RUN, "--offload", "--lag", "3", "--mutate", "ack_early")
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]


# Preemption stores only, with enough requests and output for preemptions to be common.
PREEMPT = [*RUN, "--offload", "--lag", "3", "--max-seqs", "8", "--max-tokens", "32",
           "--max-prompt", "20", "--store-trigger", "on_preemption"]


def on_preemption_supported() -> bool:
    worker = vllm_src() / "vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py"
    return "ON_PREEMPTION" in worker.read_text()


def test_preemption_store_run_is_clean_or_refused():
    if not on_preemption_supported():
        proc = fuzz(*PREEMPT)
        assert proc.returncode == 2, proc.stdout[-2000:]
        assert "no on_preemption store trigger" in proc.stderr, proc.stderr[-2000:]
        return
    code, s = run(*PREEMPT)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("preemption_stores", "store_jobs", "flushed_jobs", "load_jobs"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"


def test_unfenced_preemption_store_is_caught_in_every_seed():
    # A preempted request's blocks are free when its store is created, so a block this
    # step already reuses must be flushed in this step; the mutation drops that flush.
    if not on_preemption_supported():
        pytest.skip("this vLLM has no on_preemption store trigger")
    code, s = run(*PREEMPT, "--mutate", "preempt_store_unfenced")
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]
    assert any("after it was overwritten" in e for e in s["errors"]), s["errors"]


def offload_source(name: str) -> str:
    return Path(vllm_src(), "vllm/distributed/kv_transfer/kv_connector/v1/offloading", name).read_text()


def refused_without(flag: str, *args: str) -> bool:
    """True if this vLLM predates the contract `flag` needs; the fuzzer must then refuse it."""
    needs = {"--reject-rate": ("worker.py", "_rejected_loads"), "--fatal-rate": ("common.py", "fatal_jobs")}
    name, marker = needs[flag]
    if marker in offload_source(name):
        return False
    proc = fuzz(*args)
    assert proc.returncode == 2 and f"{flag} needs a vLLM" in proc.stderr, proc.stderr[-2000:]
    return True


# A fifth of the loads are refused at submission (vLLM's worker reports them since `_rejected_loads`).
REJECTING = [*RUN, "--offload", "--lag", "3", "--reject-rate", "0.2"]


@pytest.mark.parametrize("window", ["8", "0"])
def test_rejected_loads_run_clean(window):
    args = (*REJECTING, "--window", window)
    if refused_without("--reject-rate", *args):
        return
    code, s = run(*args)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("rejected_loads", "load_jobs"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"
    assert s["evicted_under_load"] == 0, s["totals"]


@pytest.mark.parametrize("window", ["8", "0"])
def test_dropping_a_rejected_load_from_finished_recving_is_caught_in_every_seed(window):
    args = (*REJECTING, "--window", window, "--mutate", "drop_rejected_load")
    if refused_without("--reject-rate", *args):
        return
    code, s = run(*args)
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]
    assert all("not marked received" in e for e in s["errors"]), s["errors"]


# One finishing transfer in fifty fails fatally: a fatal store kills the store direction, and a
# fatal load ends its seed as the crash vLLM's worker raises.
FATAL = [*RUN, "--offload", "--lag", "3", "--fatal-rate", "0.02"]


def test_fatal_transfers_run_clean():
    if refused_without("--fatal-rate", *FATAL):
        return
    code, s = run(*FATAL)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("fatal_stores", "rejected_stores", "fatal_load_crashes", "load_jobs"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"
    assert s["crashes"] == s["totals"]["fatal_load_crashes"], s
    assert s["evicted_under_load"] == 0, s["totals"]


def test_releasing_a_fatal_store_is_caught_in_every_seed():
    args = (*FATAL, "--mutate", "release_fatal_store")
    if refused_without("--fatal-rate", *args):
        return
    code, s = run(*args)
    assert code == 1 and s["mismatches"] == s["seeds"], s["totals"]
    assert all("fatal store job" in e for e in s["errors"]), s["errors"]
