"""Check the Mamba state fuzzer against a vLLM checkout named by VLLM_SRC.

The clean run must pass and reach every path it models.
Every injected defect must fail, including the revert of a fix vLLM merged.
A missing VLLM_SRC is an error, not a skip, so a run without vLLM cannot look like a pass.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent / "mamba-state"

# Sub-block hits, copy-on-write, prefill checkpoints and draft verification together.
FULL = [
    "--block-size", "8", "--hash-block-size", "4", "--checkpoint-align", "4",
    "--spec-k", "2", "--num-blocks", "64",
]


def vllm_src() -> Path:
    src = os.environ.get("VLLM_SRC")
    if not src:
        pytest.fail("set VLLM_SRC to a vLLM checkout")
    return Path(src).resolve()


def run(*args: str) -> tuple[int, dict]:
    src = vllm_src()
    env = {
        **os.environ,
        "PYTHONPATH": str(src),
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    }
    proc = subprocess.run(
        [sys.executable, str(HERE / "fuzz_mamba.py"), *args],
        cwd=src, env=env, capture_output=True, text=True, timeout=900,
    )
    lines = proc.stdout.strip().splitlines()
    assert lines, f"no summary line (exit {proc.returncode}):\n{proc.stderr[-3000:]}"
    return proc.returncode, json.loads(lines[-1])


def test_clean_run_reaches_every_modeled_path():
    code, s = run("--seeds", "4", "--steps", "150", *FULL)
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("checked_reads", "resumed_or_hit", "cow_copies", "checkpoints",
                "verify_rows", "postprocess_copies", "precopies"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"


@pytest.mark.parametrize(
    ("mutation", "args", "message"),
    [
        ("skip_precopy", ["--seeds", "3", "--steps", "40"], "reads temporal state"),
        ("skip_postprocess", ["--seeds", "4", "--steps", "150", *FULL], "reads temporal state"),
        ("revert_67717", ["--seeds", "6", "--steps", "200", *FULL], "reads"),
    ],
)
def test_injected_defect_is_caught(mutation, args, message):
    code, s = run(*args, "--mutate", mutation)
    assert code == 1 and s["mismatches"] > 0, s["totals"]
    assert any(message in e for e in s["errors"]), s["errors"]


def test_revert_70068_changes_nothing():
    # The bookkeeping added by vllm#67717 already keeps that block out of the cache.
    args = ["--seeds", "4", "--steps", "150", *FULL]
    assert run(*args, "--mutate", "revert_70068") == run(*args)


def test_padded_one_token_prompt_reproduces_vllm_69887(tmp_path):
    # A one-token prompt that joins a running decode is padded with placeholder drafts.
    # Its first forward keeps the state after the placeholders.
    # Exactly the seeds that produce such a row fail.
    # This fails against a vLLM that carries the guard of the open vllm#69887.
    out = tmp_path / "padded.json"
    code, s = run("--seeds", "10", "--steps", "300", *FULL, "--json", str(out))
    results = json.loads(out.read_text())["results"]
    padded = {r["seed"] for r in results if r["stats"].get("padded_prefill_rows", 0)}
    failed = {r["seed"] for r in results if r["error"]}
    assert padded and padded == failed, (padded, failed)
    assert code == 1 and all("reads temporal state" in e for e in s["errors"]), s["errors"]


@pytest.mark.parametrize(
    "args",
    [
        ["--seeds", "0"],
        ["--block-size", "8", "--hash-block-size", "3"],
    ],
)
def test_bad_arguments_are_rejected(args):
    src = vllm_src()
    proc = subprocess.run(
        [sys.executable, str(HERE / "fuzz_mamba.py"), *args],
        cwd=src, env={**os.environ, "PYTHONPATH": str(src)},
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 2, proc.stderr[-2000:]


def test_offload_clean_with_the_proposed_worker_order():
    # vllm#59410 drains stores before the step zeroes or copies blocks.
    code, s = run(
        "--seeds", "4", "--steps", "200", "--num-blocks", "32", "--offload", "--drain-first",
    )
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    for key in ("store_jobs", "offload_stored_states", "load_jobs", "offload_loaded_states"):
        assert s["totals"].get(key, 0) > 0, f"{key} never reached: {s['totals']}"


def test_offload_on_main_reproduces_vllm_59409():
    # A deferred store reads its page after the next step zeroed or overwrote it,
    # so a later CPU hit loads a wrong state.
    # The same run with the store drained first, as vllm#59410 does, is clean.
    # vllm#59410 changed the worker, which this fuzzer models itself, so this passes on any vLLM.
    args = ["--seeds", "10", "--steps", "300", "--num-blocks", "32", "--offload"]
    code, s = run(*args)
    assert code == 1 and s["mismatches"] > 0, s["totals"]
    assert all("reads temporal state" in e for e in s["errors"]), s["errors"]
    code, s = run(*args, "--drain-first")
    assert (code, s["mismatches"]) == (0, 0), s["errors"]


def test_async_run_is_clean_and_runs_ahead_of_the_scheduler():
    code, s = run(
        "--seeds", "4", "--steps", "200", "--async", "--block-size", "8",
        "--hash-block-size", "4", "--checkpoint-align", "4",
    )
    assert (code, s["mismatches"]) == (0, 0), s["errors"]
    # Rows whose input the scheduler has not seen show the output lag is modeled.
    assert s["totals"].get("rows_ahead_of_scheduler", 0) > 0, s["totals"]
