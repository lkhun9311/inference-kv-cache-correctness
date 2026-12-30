"""Can vLLM's real OffloadingConnector worker complete one store and one load on CPU tensors?

Run it from a vLLM checkout:

    PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 VLLM_TARGET_DEVICE=cpu python probe_cpu_worker.py

Part 1 drives the unmodified stack and records where each layer stops, as the file and line of the
deepest vLLM frame and of the deepest frame overall.
Part 2 plugs a host memmove copy engine in through vLLM's own `CopyEngine` interface and runs one
store and one load through the real `OffloadingConnectorWorker`.
The bytes of part 2 are moved by `ctypes.memmove` in this file, not by vLLM's copy op.
The last line of stdout is a JSON summary.
"""

import ctypes
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

NUM_GPU_BLOCKS = 8
NUM_CPU_CHUNKS = 8
PAGE_BYTES = 256
NUM_TENSORS = 2
VLLM_ROOT = Path.cwd().resolve()


def where(exc: BaseException) -> dict:
    frames = traceback.extract_tb(exc.__traceback__)
    in_vllm = [f for f in frames if Path(f.filename).resolve().is_relative_to(VLLM_ROOT / "vllm")]

    def fmt(f):
        path = Path(f.filename).resolve()
        if path.is_relative_to(VLLM_ROOT):
            rel = path.relative_to(VLLM_ROOT)
        elif "site-packages" in path.parts:
            rel = Path(*path.parts[path.parts.index("site-packages") + 1:])
        else:
            rel = path.name
        return {"at": f"{rel}:{f.lineno}", "code": (f.line or "").strip()}

    out = {
        "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}",
        "vllm_frame": fmt(in_vllm[-1]) if in_vllm else None,
        "deepest_frame": fmt(frames[-1]) if frames else None,
    }
    # An error raised while handling another one hides where the first one stopped.
    if exc.__context__ is not None and not exc.__suppress_context__:
        out["while_handling"] = where(exc.__context__)
    return out


def canary(tensor_idx: int, block: int, tag: int) -> torch.Tensor:
    # Every byte of a page names its tensor, its block and a tag, so a misplaced copy shows up.
    base = (tensor_idx * 64 + block * 8 + tag) % 251
    return (torch.arange(PAGE_BYTES, dtype=torch.int32) + base).remainder(256).to(torch.uint8).view(torch.int8)


def kv_caches():
    from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor

    tensors = [torch.zeros(NUM_GPU_BLOCKS, PAGE_BYTES, dtype=torch.int8) for _ in range(NUM_TENSORS)]
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(t, PAGE_BYTES) for t in tensors],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=PAGE_BYTES) for i in range(NUM_TENSORS)]],
    ), tensors


def offloading_config():
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    align = CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT
    return OffloadingConfig(
        groups=(),
        worker_kv_bytes_per_block=PAGE_BYTES * NUM_TENSORS,
        enable_kv_cache_events=False,
        # The spec rounds each chunk up to its alignment, so the budget must cover that padding.
        extra_config={"cpu_bytes_to_use": NUM_CPU_CHUNKS * -(-PAGE_BYTES * NUM_TENSORS // align) * align},
        engine_id="kvcc-real-worker-probe",
        model=OffloadingModelConfig(name="probe", dtype="float16"),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=0, world_size=1, local_world_size=1, tp_size=1, pp_size=1, pcp_size=1, dcp_size=1,
            data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
    )


def make_cpu_worker(caches, runtime):
    # vLLM main builds the worker from an endpoint; older vLLM takes the KV caches directly.
    from vllm.v1.kv_offload.cpu import worker as cpu_worker

    try:
        from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
    except ImportError:
        LocalCPUEndpoint = None
    if LocalCPUEndpoint is None:
        return cpu_worker.CPUOffloadingWorker(caches, 1, NUM_CPU_CHUNKS, runtime=runtime)
    return cpu_worker.CPUOffloadingWorker(LocalCPUEndpoint(caches, 1, NUM_CPU_CHUNKS, runtime=runtime))


def store_once(worker, caches):
    from vllm.v1.kv_offload.base import GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    ptrs = resolve_device_pointers(GPULoadStoreSpec([3], group_sizes=(1,), block_indices=(0,)), caches)
    ok = worker.submit_store(1, ptrs, CPULoadStoreSpec([5]))
    return ok, [(r.job_id, r.success) for r in worker.get_finished()]


def probe_unmodified() -> list[dict]:
    from vllm import _custom_ops as ops
    from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyEngine, TorchCopyStream, TorchEngineConfig
    from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
    from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    class TorchOnCpu(DeviceRuntime):
        # vLLM's own torch engine and copy op, with the CPU device module in place of torch.cuda.
        capabilities = RuntimeCapabilities(cpu_offload=True)
        stream_cls = TorchCopyStream

        def create_copy_engine(self, *, device_to_cpu, host_memory_is_pinned, page_sizes):
            engine = TorchCopyEngine(TorchEngineConfig(device_module=torch.cpu, copy_fn=ops.swap_blocks_batch),
                                     device_to_cpu=device_to_cpu)
            engine.new_stream = lambda: self.stream_cls(engine)
            return engine

    class NoComputeWait(TorchCopyStream):
        # Only the wait on the compute stream is removed; the events and the copy op stay vLLM's.
        def wait_for_compute(self):
            pass

    class TorchOnCpuNoComputeWait(TorchOnCpu):
        stream_cls = NoComputeWait

    def spec_gate():
        caches, _ = kv_caches()
        return CPUOffloadingSpec(offloading_config()).get_worker(caches)

    def default_runtime():
        caches, _ = kv_caches()
        return make_cpu_worker(caches, None)

    def cuda_runtime():
        from vllm.v1.kv_offload.cpu.platforms.cuda import CudaRuntime

        caches, _ = kv_caches()
        return store_once(make_cpu_worker(caches, CudaRuntime()), caches)

    def torch_engine_on_cpu():
        caches, _ = kv_caches()
        return store_once(make_cpu_worker(caches, TorchOnCpu()), caches)

    def torch_engine_on_cpu_without_compute_wait():
        caches, _ = kv_caches()
        return store_once(make_cpu_worker(caches, TorchOnCpuNoComputeWait()), caches)

    def copy_op():
        src, dst = torch.ones(8, dtype=torch.int8), torch.zeros(8, dtype=torch.int8)
        ptr = lambda t: torch.tensor([t.data_ptr()], dtype=torch.int64)  # noqa: E731
        ops.swap_blocks_batch(ptr(src), ptr(dst), torch.tensor([8], dtype=torch.int64))
        return torch.equal(src, dst)

    probes = [
        ("platform runtime", lambda: type(get_device_runtime()).__name__ + " " + repr(get_device_runtime().capabilities)),
        ("CPUOffloadingSpec.get_worker", spec_gate),
        ("CPUOffloadingWorker with the default runtime", default_runtime),
        ("CPUOffloadingWorker with CudaRuntime, one store", cuda_runtime),
        ("torch engine with torch.cpu and vLLM's copy op, one store", torch_engine_on_cpu),
        ("same, compute-stream wait removed, one store", torch_engine_on_cpu_without_compute_wait),
        ("ops.swap_blocks_batch on CPU pointers", copy_op),
    ]
    out = []
    for name, fn in probes:
        try:
            out.append({"layer": name, "ran": True, "result": repr(fn())})
        except Exception as e:
            out.append({"layer": name, "ran": False, **where(e)})
    return out


def run_substituted() -> dict:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.kv_offload.base import GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
    from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    copies: list[tuple[int, int, int]] = []
    # (start, end) of every tensor a copy may touch; vLLM's planner does not bound-check chunk ids.
    allowed: list[tuple[int, int]] = []

    def inside(ptr: int, size: int) -> bool:
        return size >= 0 and any(lo <= ptr and ptr + size <= hi for lo, hi in allowed)

    class MemmoveStream(CopyStream):
        # Host memory has no second stream to order against, so the copy runs at submit.
        def wait_for_compute(self): pass
        def make_compute_wait(self): pass
        def wait_for(self, previous): pass
        def abort(self): pass
        def done(self): return True
        def synchronize(self): pass
        def elapsed_seconds(self): return None

        def submit(self, batch: CopyBatch, num_ops: int) -> None:
            for src, dst, size in zip(batch.src_ptrs[:num_ops], batch.dst_ptrs[:num_ops], batch.sizes[:num_ops], strict=True):
                src, dst, size = int(src), int(dst), int(size)
                if not (inside(src, size) and inside(dst, size)):
                    raise RuntimeError(f"copy {src:#x}->{dst:#x} ({size} B) leaves the KV tensors")
                ctypes.memmove(dst, src, size)
                copies.append((src, dst, size))

    class MemmoveEngine(CopyEngine):
        def __init__(self, device_to_cpu: bool):
            self.device_to_cpu = device_to_cpu

        def new_stream(self): return MemmoveStream()

        def new_batch(self, num_ops):
            return CopyBatch(np.zeros(num_ops, np.uint64), np.zeros(num_ops, np.uint64), np.zeros(num_ops, np.int64))

    class MemmoveRuntime(DeviceRuntime):
        capabilities = RuntimeCapabilities(cpu_offload=True)

        def create_copy_engine(self, *, device_to_cpu, host_memory_is_pinned, page_sizes):
            return MemmoveEngine(device_to_cpu)

    spec = CPUOffloadingSpec(offloading_config())
    spec._runtime = MemmoveRuntime()
    worker = OffloadingConnectorWorker(spec, None, KVCacheConfig(NUM_GPU_BLOCKS, [], []))
    caches, gpu = kv_caches()
    # register_kv_caches derives these caches from the model runner's views and then calls this.
    worker._init_worker(caches)
    real = worker.worker
    # vLLM main keeps the CPU tensors in the endpoint; older vLLM keeps them in each handler.
    cpu = list(real._endpoint._cpu_tensors if hasattr(real, "_endpoint") else real._store_handler.cpu_tensors)
    for t in gpu + cpu:
        allowed.append((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()))
    for t in range(NUM_TENSORS):
        gpu[t][3] = canary(t, 3, 1)
        gpu[t][6] = canary(t, 6, 2)

    def step(meta):
        # The connector's per-step calls, in the order the runner makes them.
        worker.handle_preemptions(meta)
        worker.start_kv_transfers(meta)
        worker.prepare_store_kv(meta)
        recv = worker.get_finished(set())[1]
        m = worker.build_connector_worker_meta()
        return {"completed": dict(m.completed_jobs) if m else {},
                "failed": sorted(m.failed_jobs) if m else [], "finished_recving": sorted(recv)}

    empty = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    store = OffloadingConnectorMetadata(load_jobs={}, store_jobs={
        1: TransferJob("r0", GPULoadStoreSpec([3], group_sizes=(1,), block_indices=(0,)), CPULoadStoreSpec([5]))})
    load = OffloadingConnectorMetadata(store_jobs={}, load_jobs={
        2: TransferJob("r1", CPULoadStoreSpec([5]), GPULoadStoreSpec([6], group_sizes=(1,), block_indices=(0,)))})

    steps = {"store_queued": step(store), "store_submitted": step(empty)}
    stored = all(torch.equal(cpu[t][5], canary(t, 3, 1)) for t in range(NUM_TENSORS))
    other_chunks = all(not cpu[t][c].any() for t in range(NUM_TENSORS) for c in range(len(cpu[t])) if c != 5)
    steps["load"] = step(load)
    loaded = all(torch.equal(gpu[t][6], canary(t, 3, 1)) for t in range(NUM_TENSORS))
    other_blocks = all(not gpu[t][b].any() for t in range(NUM_TENSORS) for b in range(NUM_GPU_BLOCKS) if b not in (3, 6))
    del cpu
    worker.shutdown()
    return {
        "ran": True,
        "steps": steps,
        "cpu_chunks": NUM_CPU_CHUNKS,
        "memmoves": len(copies),
        "bytes_moved": sum(c[2] for c in copies),
        "cpu_chunk_holds_store_canary": stored,
        "other_cpu_chunks_zero": other_chunks,
        "gpu_block_holds_loaded_canary": loaded,
        "other_gpu_blocks_zero": other_blocks,
    }


def main() -> int:
    commit = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True).stdout.strip()
    unmodified = probe_unmodified()
    for p in unmodified:
        print(f"[unmodified] {p['layer']}: " + (f"ran -> {p['result']}" if p["ran"] else
              f"{p['error']}\n    vllm: {p['vllm_frame']}\n    deepest: {p['deepest_frame']}"))
    try:
        substituted = run_substituted()
    except Exception as e:
        substituted = {"ran": False, **where(e)}
    print(f"[substituted, host memmove engine] {json.dumps(substituted)}")
    stores = [p for p in unmodified if "one store" in p["layer"]]
    summary = {
        "vllm_commit": commit,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "unmodified_store_completed": any(p["ran"] and "(1, True)" in p["result"] for p in stores),
        "unmodified": unmodified,
        "substituted": substituted,
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    sys.exit(main())
