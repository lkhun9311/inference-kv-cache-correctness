# inference-kv-cache-correctness

Checks whether an inference engine's KV cache manager ever lets a request read a slot that does not hold that request's KV.
The checks drive the engine's real manager code on CPU, with no GPU and no model.

## Limits first

- vLLM's KV cache manager and transformers 5.23.0 continuous batching are covered, each only on CPU and on the paths its chapter lists. Nothing here says anything about SGLang.
- In `swa-block-lifetime/`, the scheduler around the manager is simulated. It follows vLLM's `Scheduler` on the points listed in the chapter README, and it can still produce an input the real scheduler never would, so a finding is reduced to a reproduction before it is reported.
- A clean run means no mismatch on the paths the fuzzer reached, not that the manager is correct.
  Each chapter lists what it does not reach.

## What is here

| Directory | Engine | Question |
|---|---|---|
| [`swa-block-lifetime/`](swa-block-lifetime/) | vLLM | With full attention and sliding-window attention sharing one cache, does any step read a freed, null or overwritten block? |
| [`mamba-state/`](mamba-state/) | vLLM | In a hybrid attention + Mamba model with prefix caching, does any forward start from a recurrent state other than its own prefix's? Runs the real scheduler, optionally with the CPU offload connector. No new defect so far; it reproduces the open [vllm#59409](https://github.com/vllm-project/vllm/issues/59409) |
| [`hf-continuous-batching/`](hf-continuous-batching/) | transformers | Does any continuous-batching request read a KV slot holding another request's KV or its own stale KV? Drives the real `ContinuousBatchProcessor`. No KV mismatch in 600 seeds |

## Findings

| Finding | Status |
|---|---|
| transformers continuous batching with a CPU swap pool (`cpu_offload_space > 0`): `OffloadingManager._reserve_cpu_blocks` counts free blocks, then frees full trees into sectors without recounting, so it raises instead of declining | Found by this repo at transformers 5.23.0, unchanged on `main` `fbdb715c41`; 44 of 600 seeds. Reduced to [`repro_cpu_swap_reserve_crash.py`](hf-continuous-batching/repro_cpu_swap_reserve_crash.py). On one A10G through `generate_batch`, 6, 8 and 2 of 64 requests finish on main against 64 of 64 with the fix ([run](hf-continuous-batching/results/gpu-a10g-2026-12-06/verdict.json), [kit](hf-continuous-batching/gpu-kit/)). Reported as [transformers#51792](https://github.com/huggingface/transformers/issues/51792) |
| After a full-prompt async KV load, the rewound last prompt token reads the null block in a sliding-window group | Known upstream as [vllm#65550](https://github.com/vllm-project/vllm/issues/65550), found again independently: 130 of 200 `--full-load` seeds at vLLM `77b6d4ea22`. Reduced to [`repro_pd_full_prompt_load.py`](swa-block-lifetime/repro_pd_full_prompt_load.py). The fix PR [vllm#65584](https://github.com/vllm-project/vllm/pull/65584) works at the connector; a [review with a test](https://github.com/vllm-project/vllm/pull/65584#issuecomment-6972041093) found a start-up crash and a missed path in it, and the author adopted both |

## Running the checks

```bash
git clone https://github.com/vllm-project/vllm
git -C vllm checkout 77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc   # the commit CI and the results use
pip install "torch==2.14.0+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r vllm/requirements/common.txt pytest
VLLM_SRC=vllm pytest -q tests
```

The tests take about three minutes on four cores.
They check that each clean mode passes and reaches the feature it turns on, that each of six injected defects is caught (one of them, in most seeds, first by the held-block check), that the known defect still reproduces, and that flag combinations which cannot exercise anything are rejected.
CI runs them against vLLM `77b6d4ea22` and, without failing the build, against vLLM main.
