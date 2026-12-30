# async-spec-decode

Under async scheduling with speculative decoding, does any step read or write a KV slot that does not hold this request's KV?

## Limits first

- The drafter is `ngram_gpu`, which writes no KV. EAGLE and MTP drafters, which write KV past the query, are not modeled.
- One pipeline stage, no structured output, no dynamic draft length. The only KV connector is the CPU offload tier (`--offload`), with one worker.
- Copy-on-write copies for sub-block prefix hits are not modeled; a seed that receives one stops and is counted as unsupported.
- The worker side is a model of vLLM's V2 GPU model runner, written by reading that code and reviewed against it. A modeling error can hide a defect or report a false one.
- A clean run means no mismatch on the paths the fuzzer reached, not that the cache is correct.

## How it works

`fuzz_async_spec.py` runs vLLM's real `AsyncScheduler` (or `Scheduler` with `--sync`) on CPU with a full-attention group and, with `--window`, a sliding-window group.
The scheduler counts every scheduled draft as computed; the rejections reach it one or more steps later.
`--depth` sets `async_scheduling_depth`, the number of steps in flight, and the loop processes outputs in the order `step_with_batch_queue` does.

A fake worker applies each `SchedulerOutput` the way the V2 runner does:

1. It overwrites the block tables of new and resumed requests and appends to the others.
2. It keeps the GPU computed count, corrected by the rejected drafts right after sampling (`post_update`), and the optimistic CPU mirror the scheduler sends (`update_requests`).
3. Each row reads its own last sampled token and its own drafts. Draft slots of a row that starts inside the prefill are placeholders the sampler rejects.
4. Every row writes its KV, then every row runs attention, then every row samples, as one batched forward does.
5. Drafts come from an n-gram proposer that follows `ngram_gpu`; a recovered token never equals the draft it replaces.

A shadow records, for every physical slot, which group wrote which token's KV.
Each slot a row reads must hold this request's KV for that position, and no row may read or write a free or null block.
The CPU mirror must never be below the GPU count and must classify the row as prefill or decode the same way.

### The CPU offload tier

With `--offload`, the scheduler runs vLLM's real `OffloadingConnector` with its real CPU manager, and the fake worker models the connector's worker side on the shadow.
A store is submitted at the start of the step after the one that queued it, as `prepare_store_kv` defers it.
Each transfer finishes up to `--lag` steps after it starts and moves its data only when it finishes, so a store reads its source blocks as late as the worker allows.
Only a job in `jobs_to_flush` and a sync load finish before the step's forward: that is all the scheduler may rely on.
Stores, loads and sync loads each run on one handler that chains its transfers (`SingleDirectionOffloadingHandler`), so within each kind they finish in order, and flushing a job finishes the ones before it.
`--sync-load-bytes` sets `sync_load_budget_bytes`; it is 0 by default, so without it no load is sync.
A store fails if a source block changed between its submission and its end, and a load fails if it writes a block its request no longer holds.
Each slot a row then reads is checked as before, so a load that brought wrong KV shows up at the read.
`--mutate ignore_flush` makes the worker ignore `jobs_to_flush`; with `--lag 3` it is caught in every seed.

An async load leaves its destination blocks undefined until it finishes, so any read, write or zeroing of one before then is a mismatch.
`--fail-rate P` fails each async transfer with probability P.
A failed store leaves its CPU chunk undefined, so a later load of that chunk writes garbage.
A failed load leaves its destination undefined and is reported as vLLM's worker does: by block (`invalid_block_ids`) when there is one group and vLLM has `_supports_block_error_recovery`, by request (`failed_recving`) otherwise; the scheduler runs with `kv_load_failure_policy="recompute"`.
`--mutate hide_failed_loads` reports a failed load as finished but not as failed; it is caught in every seed, with one group and with two.
`--mutate ack_early` reports every async transfer done when it is submitted, while its data still moves later; it is caught in every seed, as a store reading an overwritten block or a read of a block still loading.

`--reject-rate P` makes the worker refuse to submit each load with probability P, as `submit_load` returning False does: nothing is copied, and vLLM's worker reports the load failed (by block or by request, as above) and in `finished_recving` of the same step.
vLLM's CPU worker refuses a load only after its load direction failed fatally, which then raises; the flag exercises the connector's handling of a refusal, which the `OffloadingWorker` contract allows any backend.
A refused sync load raises in vLLM's worker, so it ends the seed as an expected crash (`rejected_sync_load_crashes`).
A request waiting for KV must have a load in flight or be marked received within `depth + 3` steps of its load leaving the worker.
`--mutate drop_rejected_load` leaves a refused load out of `finished_recving`; the request is never marked received, and it is caught in every seed, with one group and with two.

`--fatal-rate P` fails each finishing transfer fatally with probability P, as the CPU handler does once its copy mechanism gives up.
A fatal store kills the store direction for the rest of the seed: it and every store still queued are reported with `fatal=True`, and every later store is refused (`rejected_stores`).
The scheduler must quarantine a fatal store's chunks: a chunk that is back in the CPU manager's free pool, or handed to a new store, is a mismatch.
A fatal store that a cache reset already flushed is not quarantined; vLLM frees its chunks and warns to restart the engine, and the fuzzer counts it (`fatal_stores_after_reset`).
A fatal load makes vLLM's worker raise, because the copy may still write its destination; the fuzzer ends the seed there as an expected crash (`fatal_load_crashes`, and `crashes` in the summary), not a mismatch.
`--mutate release_fatal_store` makes the CPU manager free a fatal store's chunks as if the store had only failed; it is caught in every seed.
Both flags need a vLLM that handles these outcomes (`_rejected_loads` in the offload worker, `fatal_jobs` in its metadata); on an older one the fuzzer refuses them.

`evicted_under_load` in the summary counts the CPU chunks the scheduler hands to a new store while a load that is not being flushed still reads them.
It should be 0, since a load pins its chunks until it completes.
With those pins dropped (a local probe, not a mutation), it rose to 4 and 7 in two 6-seed runs (`--lag 8`, `--cpu-bytes` 16384 and 32768), and the reads caught the wrong KV.

At vLLM main `1a7544eed7`, 324 configurations of 6 seeds and 300 steps found no mismatch: block size 2, 4 and 8, window none, 5 and 16, 0 or 2 drafts, async depth 2 or 3 or the sync scheduler, lag 0, 2 and 5, and 24 or 64 blocks.
Rerun on 2026-12-30 with the fuzzer as of `2e19c90`, they ran 410,374 stores, 56,950 loads and 39,354 flushed jobs, and checked 44,820,501 reads ([`results/offload-324-1a7544eed7.jsonl`](results/offload-324-1a7544eed7.jsonl), made by `sweep.py offload-324`, 37 minutes with 6 parallel jobs on a shared machine).
The first run of this sweep (407,335 stores, 64,104 loads, 39,870 flushed jobs, 45,240,671 reads) predates chaining transfers in order and left no raw output, so those numbers were replaced; neither run had sync loads.
With `--offload`, each reset also resets the connector, as the engine's clearing pause does (`reset_connector=True`); the connector then flushes its in-flight stores.
A reset while a load is in flight is refused before it reaches the connector (vllm#60552), so the loads a connector reset would flush are not reached.
`--blocks-per-chunk K` puts K GPU blocks in one CPU chunk; a group's first block sits at slot `block_index % K` of its first chunk, as `iter_pointer_groups` lays it out.
With K = 4, 2-token blocks and a 5-token window, the pinned vLLM stores a sliding-window chunk whose leading blocks are already null, and a shorter prefix hit later loads one of them into a block the window reads.
That is [vllm#77321](https://github.com/vllm-project/vllm/issues/77321), reported by another user and fixed by [vllm#77329](https://github.com/vllm-project/vllm/pull/77329) (`required_suffix_blocks`).
Its parent `00a9b287c5` failed 3 of 480 seeds across eight configurations; `ad8d071d51` failed none of the same 480, and vLLM main `1a7544eed7` none of 360 across six ([`results/vllm-77321-*.jsonl`](results/), made by `sweep.py vllm-77321` and `sweep.py vllm-77321-main`).
`test_sliding_window_chunk_with_a_null_block_reproduces_vllm_77321` expects seed 1 to fail on a vLLM without the fix and seeds 0 and 1 to pass with it.

`--store-trigger on_preemption` sets the offload extra config `store_trigger`, so the connector stores a request's computed chunks only when it is preempted; it needs `--offload`.
The fuzzer refuses it on a vLLM whose offload worker has no ON_PREEMPTION branch in `handle_preemptions`, such as `77b6d4ea22`.
The worker queues a preemption store in the step that created it, as `handle_preemptions` does: flushed stores and loads are submitted and waited on first, then the other stores are submitted before the forward.
The store's source blocks are already free, so a block this step reuses must be in that step's `jobs_to_flush`; a later reuse is fenced the same way.
The fuzzer counts each step's `preempted_req_ids` (`preemptions`) and the preemption stores the worker received (`preemption_stores`).
`--mutate preempt_store_unfenced` drops a new preemption store from the step's `jobs_to_flush`, as a scheduler that scanned the fences before creating the store would; the store then reads a block the forward has overwritten.
With `--max-seqs 8 --max-tokens 32 --max-prompt 20 --lag 3` and the window, at vLLM main `1a7544eed7` the mutation is caught in 6 of 6 seeds and in 17 of 20; in the other three seeds no preemption store had a source block the same step wrote.
One clean run of 20 seeds had 318 preemptions, 244 preemption stores, 153 flushed jobs and 399 loads, and checked 419,917 reads.
32 configurations of 6 seeds with the same request mix (window none or 8, async or sync, lag 0 or 3, 1 or 2 blocks per chunk, fail rate 0 or 0.2) found no mismatch in 4,601 preemptions, 2,923 preemption stores and 5,644,251 checked reads ([`results/on-preemption-32-1a7544eed7.jsonl`](results/on-preemption-32-1a7544eed7.jsonl), made by `sweep.py on-preemption-32`).
This README first gave 4,648, 2,958 and 5,643,459 from a run with no raw output; the fuzzer as committed in `f4cc422` gives 4,602, 2,911 and 5,646,853, so that run used a version of the fuzzer that was never committed.
What the model cannot express yet: more than one worker, and partial (torn) transfers.

## Results at vLLM `04493a5832`

No mismatch in 162 configurations and 972 seeds of 300 steps ([`results/sweep-04493a5832.tsv`](results/sweep-04493a5832.tsv)).
The configurations vary the block size (2, 4, 8), the window (none, 5, 16), the number of drafts (1, 2, 4), the async depth (2, 3, 4), the acceptance rate and block pressure.

| | Count |
|---|---|
| Checked reads | 43,777,217 |
| Draft rows | 1,657,057 |
| Rejected drafts | 732,750 |
| Rows the worker started behind the scheduler's optimistic count | 310,676 |
| Resumed requests and prefix-cache hits | 174,252 |
| Aborts | 5,384 |
| Prefix-cache resets | 2,954 |

Each injected defect is caught in every seed of a 6-seed run: the scheduler keeping rejected drafts as computed (`no_rollback`), sliding-window blocks freed without the in-flight allowance (`swa_ignore_in_flight`, with `--window`), and the worker not rolling back (`worker_no_rollback`).

## Running

From a vLLM checkout:

```bash
VLLM_TARGET_DEVICE=cpu PYTHONPATH=. python path/to/fuzz_async_spec.py \
  --window 8 --spec-k 2 --depth 3 --seeds 20 --steps 300
```

The last line of output is a JSON summary. `--mutate` injects one of the defects above.
