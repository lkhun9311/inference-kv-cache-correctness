# mamba-state

Does any forward step in a hybrid (full attention + Mamba) model start from a recurrent state that does not summarize exactly the tokens the request has computed?

## Limits first

- Synchronous scheduling only. Async scheduling, KV connectors and pipeline parallelism are not modeled.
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
4. It runs the forward. A prefill row writes its final state, and a draft-verify row writes one state per token. Prefill checkpoints go to their detached blocks.
5. After sampling, it runs the align postprocess, which saves a block-end state that accepted drafts crossed.

A shadow keeps, for every physical block, the token prefix its temporal (SSM) state summarizes.
It keeps the conv window separately, because under speculative decoding the two follow different column rules.
Before every forward, the state the kernel will read must equal the state of this request's own computed tokens.
A forward or copy must also never write the null block or a block the scheduler does not hold.

The workload mixes shared-prefix prompts, follow-up turns that extend a finished conversation, aborts, preemption under block pressure, and occasional `reset_prefix_cache(reset_running_requests=True)`.

## Results at vLLM `77b6d4ea22`

No mismatch in 112 configurations and 2,480 seeds of 300 steps ([`results/sweep-77b6d4ea22.json`](results/sweep-77b6d4ea22.json)).
The configurations vary the Mamba and hash block sizes (sub-block hits), the retention interval (sparse, dense and segmented), prefill checkpoints, 0 to 3 draft tokens, block pressure and batch size.
Over the 64 configurations of the second sweep (drafts of 0 to 3 tokens), the shadow checked 1,016,181 reads, through 9,224 preemptions, 93,841 copy-on-write copies, 117,143 postprocess copies and 69,961 checkpoints.

## The oracle catches injected defects

| Mutation | What it breaks | Seeds caught (20 seeds, 300 steps, `--block-size 8 --hash-block-size 4 --checkpoint-align 4 --spec-k 2`) |
|---|---|---|
| `skip_precopy` | the runner does not move the state to a new running block | 20 |
| `skip_postprocess` | the runner does not save a block-end state crossed by accepted drafts | 20 |
| `revert_67717` | undoes vLLM [#67717](https://github.com/vllm-project/vllm/pull/67717), so a block a mid-block resume ran past is cached as a block-end state | 3 |

Reverting [#70068](https://github.com/vllm-project/vllm/pull/70068) changes nothing: its check ran 65 times in one probe run, but the bookkeeping added by #67717 already keeps that block out of the cache.

## Running

From a vLLM checkout:

```bash
VLLM_TARGET_DEVICE=cpu PYTHONPATH=. python path/to/fuzz_mamba.py \
  --block-size 8 --hash-block-size 4 --checkpoint-align 4 --spec-k 2 --seeds 20 --steps 300
```

The last line of output is a JSON summary. `--mutate` injects one of the defects above.
