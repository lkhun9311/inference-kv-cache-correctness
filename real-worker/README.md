# real-worker

Can vLLM's real `OffloadingConnectorWorker` and its CPU offload backend complete one store and one load on CPU tensors, with no CUDA, so that hand-written schedules can be checked byte for byte against a shadow?

Answer, on vLLM main `1a7544eed7` and on the pin `77b6d4ea22` with torch `2.14.0+cpu`: no.
Every path through the unmodified stack stops before the first byte moves.
The worker logic above the copy engine does run on CPU tensors, but only with a copy engine written here, so the bytes it moves are not moved by vLLM's code.
The three schedules of #20 (a delayed store, a flush, the vllm#59409 order) were therefore not run; the reason is below.

## Limits first

- The negative result covers one CPU-only torch build and two vLLM commits. Another torch build, or a vLLM that registers a CPU copy runtime, can change it; `tests/test_real_worker_cpu.py` fails when that happens.
- The positive run (part 2) moves bytes with `ctypes.memmove` from `probe_cpu_worker.py`, called through vLLM's `CopyEngine` and `CopyStream` interface. It shows that vLLM's worker computes the right addresses and sizes and reports the right completions for one store and one load. It says nothing about vLLM's copy op, its stream ordering, or when a copy reads its source.
- Part 2 copies at submit time and reports every transfer done at once. That is the earliest a store can read its source, not the latest, so it cannot show a store reading a block that was overwritten after submission.
- `register_kv_caches` is skipped: part 2 builds the `CanonicalKVCaches` by hand and calls `_init_worker`, the call `register_kv_caches` ends with. The layout derivation from the model runner's KV views, canonical mappings, the shared mmap region, pinning, and `block_size_factor > 1` are not exercised.
- The real `CPUOffloadingSpec` is constructed with the platform's runtime (`UnsupportedRuntime` on CPU), and its `_runtime` is replaced afterwards. Sizing decisions made in its constructor, such as whether to use the shared region, follow the CPU platform, not CUDA.
- One request, one KV group, one rank, two KV tensors of 8 blocks of 256 bytes, and the `on_compute` store trigger only.

## What needs CUDA

`probe_cpu_worker.py` drives each layer of the unmodified stack and records the deepest vLLM frame of the exception it stops on.
Line numbers are from the run on main; the pin's are in `results/probe-pin-77b6d4ea22.txt`.

| Layer | Stops at (main) | Why |
|---|---|---|
| `CPUOffloadingSpec.get_worker` | `vllm/v1/kv_offload/cpu/spec.py:439` (pin `:348`) | The platform runtime reports `cpu_offload=False`. |
| `CPUOffloadingWorker` with the default runtime | `vllm/v1/kv_offload/cpu/platforms/factory.py:23` | Only CUDA, ROCm and XPU register a runtime (`factory.py:59`, `:64`, `:69`); the CPU platform gets `UnsupportedRuntime`, whose `create_copy_engine` raises. |
| `CPUOffloadingWorker` with `CudaRuntime`, one store | `vllm/v1/kv_offload/cpu/engines/torch.py:42` | `CudaRuntime` configures the torch engine with `device_module=torch.cuda` (`platforms/cuda.py:209`); `torch.cuda.Stream()` needs CUDA. |
| vLLM's torch engine with `torch.cpu` as the device module, one store | `vllm/v1/kv_offload/cpu/engines/torch.py:48` | `wait_for_compute` calls `torch.accelerator.current_stream()`, which fails with no accelerator. It runs before every transfer (`cpu/worker.py:507`); `make_compute_wait` (`torch.py:51`) has the same call. |
| Same, with only `wait_for_compute` removed | `vllm/v1/kv_offload/cpu/engines/torch.py:60`, then `:78` | `torch.Event.record` on a CPU stream fails (the message varied between runs: `isValidDeviceType` or `cpu backend doesn't support events`). The handler catches the first error and calls `abort`, which records again and raises out of `submit_store`. |
| The copy op, `ops.swap_blocks_batch` | `vllm/_custom_ops.py:3240` (pin `:3185`) | `torch.ops._C_cache_ops.swap_blocks_batch` is implemented only in `csrc/cache_kernels.cu:106` (`cuMemcpyBatchAsync`); `csrc/cpu` has no implementation (0 matches). In this environment `vllm._C` is not built at all, so the attribute is missing for that reason first. |

So the CUDA dependence is the whole `CopyStream` implementation (streams, events, the compute-stream waits) plus the copy op.
Replacing any one of them leaves the next one failing, and replacing all of them replaces the copy itself.

## What runs on CPU tensors

Everything above the `CopyStream` interface is device independent.
vLLM's own tests rely on this: `tests/v1/kv_offload/cpu/test_worker.py:108` defines a `FakeCopyEngine` for the handler's failure paths.
Part 2 plugs a `DeviceRuntime` with a memmove `CopyEngine` into the real `CPUOffloadingSpec` and runs, unmodified, `OffloadingConnectorWorker` (`handle_preemptions`, `start_kv_transfers`, `prepare_store_kv`, `get_finished`, `build_connector_worker_meta`, `shutdown`), `CPUOffloadingWorker`, `SingleDirectionOffloadingHandler`, `CopyPlanner` and `resolve_device_pointers`.
Every copy is bounds-checked against the KV tensors before it runs, because the planner trusts the chunk ids it is given.

Result, the same on main and on the pin (`results/`):

| Step | Connector metadata | Completed jobs | `finished_recving` |
|---|---|---|---|
| 1 | store job 1: GPU block 3 to CPU chunk 5 | none (an `on_compute` store waits for the next step) | none |
| 2 | empty | job 1 | none |
| 3 | load job 2: CPU chunk 5 to GPU block 6 | job 2 | `r1` |

4 memmoves, 1024 bytes.
CPU chunk 5 holds the canary of GPU block 3 in both tensors, GPU block 6 holds it after the load, and every other chunk and block stays zero.

## Why the three schedules were not run

Each schedule asks when a copy reads its source relative to the writes around it: a store whose source is overwritten after submission, a flush that must finish before the forward, and a preemption drain that must come before the request updates zero or copy reused pages (vllm#59409, fixed in the V2 runner by vllm#59410).
On CPU that timing belongs to the substitute engine.
An engine that copies at submit, like part 2's, reads every source at the earliest moment, so a source overwritten after submission cannot reach the destination; an engine that copies late can be made to pass or fail each schedule by choosing when it copies.
These outcomes were not run; they follow from the engine choosing the timing, and a result would show the substitute's timing, not vLLM's.
That timing is what #18 has to measure on a GPU.

## Running it

From a vLLM checkout, with a CPU-only torch:

```bash
PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 VLLM_TARGET_DEVICE=cpu python /path/to/real-worker/probe_cpu_worker.py
VLLM_SRC=/path/to/vllm python -m pytest tests/test_real_worker_cpu.py
```

The last line of the probe's output is a JSON summary.
The test fails, rather than skips, without `VLLM_SRC`.
