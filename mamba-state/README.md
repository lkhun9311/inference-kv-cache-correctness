# mamba-state

Does any forward step in a hybrid (full attention + Mamba) model start from a recurrent state that does not summarize exactly the tokens the request has computed?

## Limits first

- Async scheduling with speculative decoding models the GPU computed count, which the worker corrects right after sampling, and the draft buffer, which starts zeroed. Pipeline parallelism is not modeled.
- The sweep below predates that model; the async and spec decode configurations have not been swept again since.
- The only KV connector modeled is `OffloadingConnector` with its CPU tier, one GPU block per chunk, and transfers that complete in the step they start. Sync loads are left off because of the known [vllm#70632](https://github.com/vllm-project/vllm/issues/70632).
- The worker side is a model of vLLM's V2 GPU model runner (`mamba_hybrid.py`, `mamba_utils.py`), written by reading that code. A modeling error can hide a defect or report a false one, so a finding is reduced to a reproduction before it is reported.
- ReplaySSM trackers and DCP are not modeled.
- Block sizes are scaled down (4 to 16 tokens) so that block boundaries, hits and preemption happen often.
- A clean run means no mismatch on the paths the fuzzer reached, not that the cache is correct.

## How it works

`fuzz_mamba.py` runs vLLM's real `Scheduler` on CPU with one full-attention group and one Mamba group.
A fake worker applies each `SchedulerOutput` the way the GPU runner does:

1. It updates the block tables. New and resumed requests overwrite the table. Running requests append to it.
2. It zeroes new blocks and applies copy-on-write copies.
3. It runs the align pre-copy from the previous running column to the new one.
4. It runs the forward. A prefill row writes its final state, and a draft-verify row writes one state per token. A row still inside the prompt runs the prefill kernels, drafts included, unless it has prior state and one real token. Prefill checkpoints go to their detached blocks.
5. After sampling, it runs the align postprocess, which saves a block-end state that accepted drafts crossed.

With `--offload`, the real `OffloadingConnector` and CPU manager run on the scheduler side.
The worker copies the shadow of each store's source blocks into CPU chunks when the store is submitted.
Before #59410, that happened at the next step's `pre_forward`, after the step zeroed and copied blocks; the fuzzer models that order by default.
It also writes CPU chunks back into each async load's destination blocks after the forward.
`--drain-first` submits stores before the step's writes instead, as [vllm#59410](https://github.com/vllm-project/vllm/pull/59410) does (merged on 2026-12-07).

With `--async`, the real `AsyncScheduler` schedules step k+1 before it sees step k's output, as the engine does.
The worker keeps its own token list per request and runs the steps in order, as the GPU does.

Block sizes, hash size and hit alignment are resolved with the functions `EngineCore` uses, so the scheduler, the request hasher and the connector agree.

A shadow keeps, for every physical block, the token prefix its temporal (SSM) state summarizes.
It keeps the conv window separately, because under speculative decoding the two follow different column rules.
Before every forward, the state the kernel will read must equal the state of this request's own computed tokens.
A forward or copy must also never write the null block or a block the scheduler does not hold.

The workload mixes shared-prefix prompts, follow-up turns that extend a finished conversation, aborts, preemption under block pressure, and occasional `reset_prefix_cache(reset_running_requests=True)`.

## Results at vLLM `77b6d4ea22`

No mismatch in 141 configurations and 2,820 seeds of 300 steps ([`results/sweep-77b6d4ea22.json`](results/sweep-77b6d4ea22.json)).
The configurations vary the Mamba and hash block sizes (sub-block hits), the retention interval (sparse, dense and segmented), prefill checkpoints, 0 to 3 draft tokens, block pressure and batch size.
48 of them add the CPU offload tier with `--drain-first`, and 29 rerun the configurations without drafts under `--async`.

| | Without connector (64 configs) | With offload (48 configs) | Async (29 configs) |
|---|---|---|---|
| Checked reads | 984,361 | 684,504 | 442,486 |
| Preemptions | 17,595 | 16,772 | 7,273 |
| Copy-on-write copies | 89,062 | 39,864 | 22,292 |
| Postprocess copies | 113,218 | 90,725 | |
| Prefill checkpoints | 72,874 | 44,810 | 26,233 |
| Mamba states loaded from the CPU tier | | 67,727 | 7,500 |
| Rows the worker ran ahead of the scheduler's output | | | 358,769 |

## Known defects it reaches

| Defect | Where it shows | Upstream |
|---|---|---|
| A one-token prompt that joins a running decode is padded with `-1` placeholder drafts; with nothing computed it runs the prefill kernels, which keep the state after the placeholders, and only the token count is rolled back | every seed that produced such a row (`padded_prefill_rows`) failed; confirmed on an A10G ([padded prompts](results/gpu-a10g-2026-12-07-padded-prompt/verdict.json), [regression test](results/gpu-a10g-2026-12-08-regression-tests-r4/)) | found independently by this repo (another user reported it in the PR the same day); the guard is in the open [vllm#69887](https://github.com/vllm-project/vllm/pull/69887), regression test [offered there](https://github.com/vllm-project/vllm/pull/69887#issuecomment-7504240945) |
| A deferred store reads its page after the next step zeroed or overwrote it, so a later CPU hit loads a wrong state | `--offload --num-blocks 32` on the worker order before #59410: 3 of 20 seeds. Clean with `--drain-first` | [vllm#59409](https://github.com/vllm-project/vllm/issues/59409), fixed by [#59410](https://github.com/vllm-project/vllm/pull/59410), merged 2026-12-07 |
| With sync loads, the Mamba pre-copy runs before the load fills the hit block | found by reading the runner, not modeled | [vllm#70632](https://github.com/vllm-project/vllm/issues/70632), fix [#70633](https://github.com/vllm-project/vllm/pull/70633), both open |
| `reset_prefix_cache(reset_running_requests=True)` raises while a connector still holds blocks, including a loaded request that is not yet rescheduled | counted as `reset_refused` | [vllm#60552](https://github.com/vllm-project/vllm/issues/60552), fix [#60573](https://github.com/vllm-project/vllm/pull/60573), both open |

## The oracle catches injected defects

| Mutation | What it breaks | Seeds caught (20 seeds, 300 steps, `--block-size 8 --hash-block-size 4 --checkpoint-align 4 --spec-k 2`) |
|---|---|---|
| `skip_precopy` | the runner does not move the state to a new running block | 20 |
| `skip_postprocess` | the runner does not save a block-end state crossed by accepted drafts | 20 |
| `revert_67717` | undoes vLLM [#67717](https://github.com/vllm-project/vllm/pull/67717), so a block a mid-block resume ran past is cached as a block-end state | 3 |

Reverting [#70068](https://github.com/vllm-project/vllm/pull/70068) changes nothing: its check ran 65 times in one probe run, but the bookkeeping added by #67717 already keeps that block out of the cache.
A test checks that the run with this revert prints the same summary as the clean run.

`ignore_in_flight` frees blocks as if no step were in flight, and the oracle does not catch it.
At vLLM `77b6d4ea22` it changed the freeing input 583 times in 2 seeds, yet no read went wrong in four `--async` configurations of 10 seeds and 300 steps each, with and without drafts.
This fake worker runs each step before the next one is scheduled, as the GPU does, so a block freed early is not reused until the step that read it has run.
Whether a draft rollback could make such a free unsafe is not yet checked.

## GPU kits

Findings are checked on one A10G Spot instance with the kits here; each run's results directory keeps the logs, `status.txt` with every step's exit code, and the instance's termination record.

| Kit | What it runs | Runs |
|---|---|---|
| [`gpu-kit/`](gpu-kit/) | each one-token prompt alone and joining a decode, on main and with padding prevented, on three hybrid models | [`gpu-a10g-2026-12-07-padded-prompt`](results/gpu-a10g-2026-12-07-padded-prompt/) |
| [`gpu-kit-logprobs/`](gpu-kit-logprobs/) | the same comparison with top-5 logprobs, to choose the tolerance of the regression test | [`gpu-a10g-2026-12-07-logprob-tolerance`](results/gpu-a10g-2026-12-07-logprob-tolerance/) |
| [`gpu-kit-test/`](gpu-kit-test/) | the e2e and scheduler regression tests, tests only on main and with the fix | [r2](results/gpu-a10g-2026-12-07-regression-tests-r2/), [r3](results/gpu-a10g-2026-12-07-regression-tests-r3/), [r4](results/gpu-a10g-2026-12-08-regression-tests-r4/) |

## Running

From a vLLM checkout:

```bash
VLLM_TARGET_DEVICE=cpu PYTHONPATH=. python path/to/fuzz_mamba.py \
  --block-size 8 --hash-block-size 4 --checkpoint-align 4 --spec-k 2 --seeds 20 --steps 300
```

The last line of output is a JSON summary. `--mutate` injects one of the defects above.
