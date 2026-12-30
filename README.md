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
| [`mamba-state/`](mamba-state/) | vLLM | In a hybrid attention + Mamba model with prefix caching, does any forward start from a recurrent state other than its own prefix's? Runs the real scheduler, optionally with the CPU offload connector and async scheduling with speculative decoding. Reproduces [vllm#59409](https://github.com/vllm-project/vllm/issues/59409), fixed upstream on 2026-12-07, and found the padded one-token prompt defect below |
| [`async-spec-decode/`](async-spec-decode/) | vLLM | Under async scheduling with speculative decoding, does any step read or write a KV slot that does not hold this request's KV? Runs the real `AsyncScheduler`, optionally with the CPU offload connector. No mismatch in 972 seeds without offload. With offload and four GPU blocks per CPU chunk, it reproduces [vllm#77321](https://github.com/vllm-project/vllm/issues/77321), fixed upstream on 2026-12-24 |
| [`hf-continuous-batching/`](hf-continuous-batching/) | transformers | Does any continuous-batching request read a KV slot holding another request's KV or its own stale KV? Drives the real `ContinuousBatchProcessor`. No KV mismatch in 600 seeds |

## Findings

Each bug in this README and its chapters has one file in [`findings/`](findings/): its role, the failing and fix commits, one command and that command's raw output.

| Finding | Status |
|---|---|
| transformers continuous batching with a CPU swap pool (`cpu_offload_space > 0`): `OffloadingManager._reserve_cpu_blocks` counts free blocks, then frees full trees into sectors without recounting, so it raises instead of declining | Found by this repo at transformers 5.23.0, unchanged on `main` `fbdb715c41`; 44 of 600 seeds. Reduced to [`repro_cpu_swap_reserve_crash.py`](hf-continuous-batching/repro_cpu_swap_reserve_crash.py). On one A10G through `generate_batch`, 6, 8 and 2 of 64 requests finish on main against 64 of 64 with the fix ([run](hf-continuous-batching/results/gpu-a10g-2026-12-06/verdict.json), [kit](hf-continuous-batching/gpu-kit/)). Reported as [transformers#51792](https://github.com/huggingface/transformers/issues/51792), closed as completed on 2026-12-14 by [transformers#52068](https://github.com/huggingface/transformers/pull/52068), merged the same day |
| vLLM with fixed-width speculative decoding: a one-token prompt that joins a running decode is padded with placeholder drafts, runs as a first prefill chunk, and the Mamba/GDN state keeps the placeholders | Found by this repo at vLLM `04493a5832` once the checker modeled how the runner classifies padded rows. Found independently: the guard was already part of vllm#69887 (opened 2026-11-25 for a scheduling reason), and another user reported the same failure in that PR later the same day. On one A10G, 9/9 Falcon-H1 and 8/8 Qwen3.5 joining prompts diverge from running alone; with padding prevented, 8/9 and 7/8 match ([run](mamba-state/results/gpu-a10g-2026-12-07-padded-prompt/verdict.json)). An LLM-level regression test fails on main and passes three times with a one-line scheduler guard ([run](mamba-state/results/gpu-a10g-2026-12-08-regression-tests-r4/)). The same guard is in the open [vllm#69887](https://github.com/vllm-project/vllm/pull/69887); at its author's request the test is the draft [vllm#74948](https://github.com/vllm-project/vllm/pull/74948). Another user [reproduced](https://github.com/vllm-project/vllm/pull/69887#issuecomment-8082122440) the bug with Qwen4-35B-A3B and its MTP head on one H100 |
| After a full-prompt async KV load, the rewound last prompt token reads the null block in a sliding-window group | Known upstream as [vllm#65550](https://github.com/vllm-project/vllm/issues/65550), found again independently: 130 of 200 `--full-load` seeds at vLLM `77b6d4ea22`. Reduced to [`repro_pd_full_prompt_load.py`](swa-block-lifetime/repro_pd_full_prompt_load.py). The fix PR [vllm#65584](https://github.com/vllm-project/vllm/pull/65584) works at the connector; a [review with a test](https://github.com/vllm-project/vllm/pull/65584#issuecomment-6972041093) found a start-up crash and a missed path in it, and the author adopted both |

## Related fixes in vLLM, not found by these checks

The author also found and fixed the bugs below, all of the same kind: the KV offload connector reads or stores a block after the scheduler has freed it and given it to another request.
They were found by reading the connector against the scheduler or by running it end to end on one GPU, and were reproduced with vLLM's own tests, not by the fuzzers here.
They are listed because they are the same question asked at the connector.
Run at each fix's parent and at the fix, the fuzzers here catch none of them: none builds the HF3FS connector or an R-SWA group, and none resets the connector while a request runs; each ledger file names the configurations and seeds.

| Bug | Fix |
|---|---|
| [vllm#69269](https://github.com/vllm-project/vllm/issues/69269): the HF3FS connector can store another request's KV under a preempted request's block hashes, so a later request with that prefix loads the wrong KV as a cache hit | [vllm#69271](https://github.com/vllm-project/vllm/pull/69271), merged 2026-12-08, with a GPU test on one A10G |
| [vllm#72193](https://github.com/vllm-project/vllm/issues/72193): after a connector cache reset with running requests, `OffloadingConnector` stores sliding-window blocks that were freed and reused | [vllm#72220](https://github.com/vllm-project/vllm/pull/72220), merged 2026-12-07 |
| [vllm#72341](https://github.com/vllm-project/vllm/issues/72341): `OffloadingConnector` treats an R-SWA group as full attention, so a delayed store can copy reused KV under the old key | [vllm#75932](https://github.com/vllm-project/vllm/pull/75932), merged 2026-12-23 |

## Running the checks

```bash
git clone https://github.com/vllm-project/vllm
git -C vllm checkout 77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc   # the commit CI and the results use
pip install "torch==2.14.0+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r vllm/requirements/common.txt pytest
VLLM_SRC=vllm pytest -q tests
```

In the five `CI` runs of 2026-12-28 and 2026-12-29, the pytest step took 390 to 649 seconds per vLLM revision and 40 to 72 seconds for transformers, on GitHub's `ubuntu-latest` runners.
They check that each clean mode passes and reaches the feature it turns on, that each of six injected defects is caught (one of them, in most seeds, first by the held-block check), that the known defect still reproduces, and that flag combinations which cannot exercise anything are rejected.
CI runs them against vLLM `77b6d4ea22` and, without failing the build, against vLLM main.
