# Sliding-window KV block lifetime (vLLM)

Does vLLM's KV cache manager ever let a request read a block that no longer holds its own KV, when full attention and sliding-window attention share one cache?

This chapter checks that with a shadow-memory fuzzer, at vLLM main `2c1fc9b3d3`.

## How the check works

`fuzz.py` drives vLLM's real `KVCacheManager` (built with the helpers in `tests/v1/core/test_prefix_caching.py`) through random workloads.
The oracle does not reuse vLLM's allocation logic.
It records, for every physical slot, which request and position last wrote KV there.
Every simulated forward step then checks that each slot the step reads holds that request's KV for that position.
A freed block that is still read, two requests writing one block, or a prefix-cache hit on the wrong content all show up as a read mismatch.

Each seed draws a block size (2, 4 or 16), a full-attention block size (1, 2 or 4 times that), a window, a pool size (24 to 200 blocks) and a retention setting, then runs 200 scheduler steps.
Flags add features on top of that:

| Flag | Adds |
|---|---|
| (none) | full + sliding-window groups, prefix caching, preemption |
| `--spec` | speculative decoding, EAGLE lookahead |
| `--ext` | KV connector loads, sync and async, including failed loads |
| `--full-load` | with `--ext`, async loads that cover the whole prompt, as NIXL/Mooncake `do_remote_prefill` does |
| `--mtp` | multi-module MTP: `extra_retained_tokens` and re-prefill |
| `--no-lookahead-hash` | with `--mtp`, lookahead hashes off (marked experimental in vLLM) |
| `--mutate X` | injects a known defect, to prove the oracle catches it |

## Running it

From a vLLM checkout, with `PYTHONPATH` pointing at it:

```bash
python /path/to/swa-block-lifetime/fuzz.py --seeds 200 --ext --out ext.json
python /path/to/swa-block-lifetime/fuzz.py --seeds 50 --mutate early_free   # must report mismatches
```

The process exits non-zero when any seed mismatches.

## Results at `2c1fc9b3d3`

| Run (`results/`) | Seeds | Mismatching seeds |
|---|---:|---:|
| `baseline` | 1,000 | 0 |
| `retention` | 300 | 0 |
| `mixed-preempt` | 600 | 0 |
| `spec` | 600 | 0 |
| `ext` | 600 | 0 |
| `mtp` | 600 | 0 |
| `ext-mtp` | 300 | 0 |
| `full-load` | 200 | 56 |
| `mtp-no-lookahead-hash` | 600 | 2 |
| `ext-mtp-no-lookahead-hash` | 300 | 2 |

Every injected defect (`early_free`, `short_hit`, `group_alias`, `no_retain`, `ext_early_cache`) makes runs fail, so a zero is a real zero for the paths the fuzzer reaches.

## What the failures are

- `full-load`: a full-prompt async load on a plain sliding-window group, followed by the scheduler's rewind of the last prompt token, reads the null block at position N - W.
  This is the known vLLM issue #65550; the fuzzer found it again independently.
  `repro_pd_full_prompt_load.py` is the minimal CPU reproduction: it exits 1 while the defect is present, 0 once it is fixed, and 2 if the plain local prefill it compares against is itself broken.
- `*-no-lookahead-hash`: with MTP, block drop on, and lookahead hashes off, a re-prefill after a prefix hit reads empty history.
  Only the drafter reads it, so it lowers acceptance and does not change the output; the mode is marked experimental.

## Upstream

The fix PR for #65550 is vllm-project/vllm#65584.
On vLLM main at the time it crashed every NIXL scheduler at start-up, and the bidirectional reverse pull still hit the rewind.
A [review with both findings and a test](https://github.com/vllm-project/vllm/pull/65584#issuecomment-6972041093) went to the PR.
The author adopted both, and the lifecycle tests passed with it (171 passed, CPU).

## Rechecked at `7e29ac807a` (2026-12-05)

The test suite in `tests/` passes there: clean runs of 20 seeds per mode, five injected defects caught, the known defect reproduced.
Two things changed on the way:

- `--mutate no_retain` stopped failing, because vLLM now reads `extra_retained_tokens` from the manager instance when it frees blocks.
  The mutation now zeroes that attribute too.
- `--full-load` without `--ext` used to run clean because no load ever happened.
  It is now an argument error.

## Not covered

- Unequal group block sizes with MTP layers only in the sliding-window group.
- Local sub-block prefix hits combined with external loads (no partial-tail case was reached).
