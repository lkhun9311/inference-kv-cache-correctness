"""Check the real-worker CPU probe against a vLLM checkout named by VLLM_SRC.

The unmodified offload stack must still stop where the README records it, and the worker logic above the
copy engine must still complete one store and one load with the host memmove engine plugged in.
If the unmodified stack starts completing a store on CPU, the first test fails so the record gets redone.
A missing VLLM_SRC is an error, not a skip, so a run without vLLM cannot look like a pass.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = Path(__file__).resolve().parent.parent / "real-worker" / "probe_cpu_worker.py"

# Each unmodified layer: the vLLM file where it stops, and a token of the statement that raises there.
EXPECTED_STOPS = {
    "CPUOffloadingSpec.get_worker": ("vllm/v1/kv_offload/cpu/spec.py", "raise Exception"),
    "CPUOffloadingWorker with the default runtime": ("vllm/v1/kv_offload/cpu/platforms/factory.py", "raise RuntimeError"),
    "CPUOffloadingWorker with CudaRuntime, one store": ("vllm/v1/kv_offload/cpu/engines/torch.py", "Stream()"),
    "torch engine with torch.cpu and vLLM's copy op, one store": (
        "vllm/v1/kv_offload/cpu/engines/torch.py", "torch.accelerator.current_stream()"),
    "same, compute-stream wait removed, one store": ("vllm/v1/kv_offload/cpu/engines/torch.py", ".record("),
    "ops.swap_blocks_batch on CPU pointers": ("vllm/_custom_ops.py", "swap_blocks_batch"),
}


def vllm_src() -> Path:
    src = os.environ.get("VLLM_SRC")
    if not src:
        pytest.fail("set VLLM_SRC to a vLLM checkout")
    return Path(src).resolve()


@pytest.fixture(scope="module")
def summary() -> dict:
    src = str(vllm_src())
    env = {**os.environ, "PYTHONPATH": src, "PYTHONDONTWRITEBYTECODE": "1", "VLLM_TARGET_DEVICE": "cpu"}
    proc = subprocess.run([sys.executable, str(PROBE)], cwd=src, env=env, capture_output=True, text=True, timeout=600)
    lines = proc.stdout.strip().splitlines()
    assert proc.returncode == 0 and lines, f"probe failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}"
    return json.loads(lines[-1])


def test_unmodified_stack_stops_where_recorded(summary):
    assert not summary["cuda_available"], "this check is about a CPU-only torch"
    assert not summary["unmodified_store_completed"], "vLLM now stores on CPU: redo the record and run step 2 of #20"
    stops = {p["layer"]: p for p in summary["unmodified"]}
    for layer, (path, token) in EXPECTED_STOPS.items():
        probe = stops[layer]
        assert not probe["ran"], f"{layer} ran: {probe}"
        frame = probe["vllm_frame"]
        assert frame and frame["at"].startswith(path + ":") and token in frame["code"], f"{layer}: {probe}"


def test_worker_logic_completes_one_store_and_one_load_with_host_engine(summary):
    run = summary["substituted"]
    assert run["ran"], run
    assert run["steps"]["store_queued"]["completed"] == {}, "an on_compute store must wait for the next step"
    assert run["steps"]["store_submitted"]["completed"] == {"1": 1}
    assert run["steps"]["load"]["completed"] == {"2": 1}
    assert run["steps"]["load"]["finished_recving"] == ["r1"]
    assert all(step["failed"] == [] for step in run["steps"].values()), run["steps"]
    assert run["steps"]["store_queued"]["finished_recving"] == run["steps"]["store_submitted"]["finished_recving"] == []
    assert run["cpu_chunk_holds_store_canary"] and run["other_cpu_chunks_zero"]
    assert run["gpu_block_holds_loaded_canary"] and run["other_gpu_blocks_zero"]
