# inference-kv-cache-correctness

Checks whether an inference engine's KV cache manager ever lets a request read a slot that does not hold that request's KV.
The checks drive the engine's real manager code on CPU, with no GPU and no model.

## Limits first

- Only vLLM's `KVCacheManager` is covered so far. Hugging Face transformers continuous batching is next ([#3](https://github.com/lkhun9311/inference-kv-cache-correctness/issues/3)); nothing here says anything about it or about SGLang yet.
- In `swa-block-lifetime/`, the scheduler around the manager is simulated. It follows vLLM's `Scheduler` on the points listed in the chapter README, and it can still produce an input the real scheduler never would, so a finding is reduced to a reproduction before it is reported.
- A clean run means no mismatch on the paths the fuzzer reached, not that the manager is correct.
  Each chapter lists what it does not reach.

## What is here

| Directory | Engine | Question |
|---|---|---|
| [`swa-block-lifetime/`](swa-block-lifetime/) | vLLM | With full attention and sliding-window attention sharing one cache, does any step read a freed, null or overwritten block? |
| [`mamba-state/`](mamba-state/) | vLLM | In a hybrid attention + Mamba model with prefix caching, does any forward start from a recurrent state other than its own prefix's? Runs the real scheduler, optionally with the CPU offload connector. No new defect so far; it reproduces the open [vllm#59409](https://github.com/vllm-project/vllm/issues/59409) |

## Findings

| Finding | Status |
|---|---|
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
