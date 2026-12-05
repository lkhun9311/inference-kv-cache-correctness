# inference-kv-cache-correctness

Checks whether an inference engine's KV cache manager ever lets a request read a slot that no longer holds that request's KV.
The checks drive the engine's real manager code on CPU, with no GPU and no model.

## Limits first

- Only vLLM's `KVCacheManager` is covered so far. Hugging Face transformers continuous batching and SGLang are next, and nothing here says anything about them yet.
- The fuzzer simulates the scheduler around the manager. A defect the real scheduler cannot produce can still show up here, so every finding is reduced to a reproduction before it is reported.
- A clean run means no mismatch on the paths the fuzzer reached, not that the manager is correct.
  The chapter README lists what it does not reach.

## What is here

| Directory | Engine | Question |
|---|---|---|
| [`swa-block-lifetime/`](swa-block-lifetime/) | vLLM | With full attention and sliding-window attention sharing one cache, is any block read after it was freed or reused? |

## Findings

| Finding | Status |
|---|---|
| A full-prompt async KV load followed by the last-token rewind reads a freed sliding-window block | Known upstream as [vllm#65550](https://github.com/vllm-project/vllm/issues/65550). Found again independently, reduced to [`repro_pd_full_prompt_load.py`](swa-block-lifetime/repro_pd_full_prompt_load.py), which still reproduces at `7e29ac807a`. The fix PR [vllm#65584](https://github.com/vllm-project/vllm/pull/65584) crashed every NIXL scheduler at start-up; a [review with a test](https://github.com/vllm-project/vllm/pull/65584#issuecomment-6972041093) went to the PR and the author adopted it |
| MTP with lookahead hashes off reads empty history on re-prefill | 2 of 600 seeds at `2c1fc9b3d3`. vLLM marks the mode experimental and only the drafter reads it, so it lowers acceptance without changing outputs. Not reported |

## Running the checks

```bash
git clone https://github.com/vllm-project/vllm
pip install "torch==2.14.0+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r vllm/requirements/common.txt pytest
VLLM_SRC=$PWD/vllm pytest -q tests
```

The tests take about two minutes.
They check that clean runs have no mismatch, that each of five injected defects is caught, and that the known defect still reproduces.
CI runs them against a pinned vLLM commit and, without failing the build, against vLLM main.
