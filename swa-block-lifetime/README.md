# Sliding-window KV block lifetime (vLLM)

Does vLLM's KV cache manager ever let a request read a slot that is not backed by its own KV, when full attention and sliding-window attention share one cache?

Checked at vLLM main `77b6d4ea22` (2026-12-05).

## How the check works

`fuzz.py` drives vLLM's real `KVCacheManager` (built with the helpers in `tests/v1/core/test_prefix_caching.py`) from a simulated scheduler.
There is one full-attention group and two sliding-window groups, with block sizes that may differ.

The oracle does not reuse vLLM's allocation logic.
It records, for every physical slot, which group and which token prefix last wrote KV there.
Every simulated forward step writes its tokens and then checks every slot it reads:

- the block is not the null block and is held (`ref_cnt > 0`);
- the slot holds KV for this group and this token prefix.

A read of a freed or null block, a block overwritten by another request with different content, or a prefix-cache hit on wrong content shows up as a mismatch.
Two requests with the same prefix legitimately share KV, so sharing alone is not flagged.

Each seed draws a block size (2, 4 or 16), a full-attention block size (1, 2 or 4 times that), a window, a pool size (24 to 200 blocks) and a retention setting, then runs `--steps` scheduler steps (200 by default).
Flags add features on top of that:

| Flag | Adds |
|---|---|
| (none) | prefix caching, chunked prefill, preemption |
| `--spec` | speculative decoding with `k` of 0, 1 or 3; half the seeds with `k > 0` use an EAGLE-style drafter (lookahead slots `k`, hash lookahead 1), 212 of 600 in the published run |
| `--mtp` | multi-module MTP: prefill lookahead and hash lookahead `k`, `extra_retained_tokens = k - 1`, re-prefill of rejected positions |
| `--ext` | KV connector loads, sync and async, including failed loads |
| `--full-load` | with `--ext`, P/D remote prefill: the decode instance loads the whole prompt asynchronously |
| `--mutate X` | injects a known defect, to prove the oracle catches it |

The lookahead values follow vLLM's speculator configs (`EagleSpeculatorConfig`, `MultiModuleMTPSpeculatorConfig`).
The simulated scheduler follows `Scheduler` where it matters for the manager: it defers a request when `_reserve_prefill_lookahead` leaves no tokens, reserves `num_lookahead_tokens` on every allocation except while an async load is pending, preempts the newest running request when an allocation fails, keeps a request waiting when admission fails, sets `shared_prefix_boundary` from the cache lookup, trims accepted drafts to the output budget, and rewinds the last prompt token after a full-prompt load.
An async load writes into the blocks it was given when it started, as NIXL does, and MTP re-prefills at most the inputs the drafter cached from its previous query.

## Running it

From a vLLM checkout, with `PYTHONPATH` pointing at it:

```bash
python /path/to/swa-block-lifetime/fuzz.py --seeds 600 --ext --out ext.json
python /path/to/swa-block-lifetime/fuzz.py --seeds 20 --mutate dangling_free   # must report mismatches
```

The process exits 1 when any seed mismatches, and 2 for a combination that cannot exercise what it asks for (for example `--full-load` without `--ext`, or a mutation with fewer than 5 seeds or 50 steps).

## Results at `77b6d4ea22`

| Run (`results/`) | Seeds | Mismatching seeds | Reached |
|---|---:|---:|---|
| `baseline` | 1,000 | 0 | 323M slot reads, 44K finished requests, 27K preemptions |
| `spec` | 600 | 0 | 95K accepted drafts |
| `mtp` | 600 | 0 | 57K re-prefills, 7K deferred chunks |
| `ext` | 600 | 0 | 6,734 async loads |
| `spec-ext` | 300 | 0 | 3,626 async loads, 46K accepted drafts |
| `mtp-ext` | 300 | 0 | 4,258 async loads, 29K re-prefills |
| `full-load` | 200 | 130 | 711 completed remote prefills |

Six injected defects make runs fail: `early_free`, `dangling_free`, `short_hit`, `group_alias`, `no_retain` (with `--mtp`) and `ext_early_cache` (with `--ext`).
`dangling_free` frees blocks early but leaves them in the block table, so their old KV often survives; in 16 of 20 seeds the held-block check is the first to fire.

## The `full-load` failures

All 130 have the same shape: the request that just finished a full-prompt load is rewound to its last prompt token, and that token reads the null block at the first position of its window in a sliding-window group.
The decode instance loads all `L` prompt tokens; the manager drops the window's head; the scheduler then rewinds to `L - 1` so the last token can be recomputed, and that token's window reaches one slot further back than the manager kept.
This is vLLM issue [#65550](https://github.com/vllm-project/vllm/issues/65550), found again independently.

`repro_pd_full_prompt_load.py` reduces it to the manager calls: exit 1 while the manager reads the null block, 2 if the local-prefill control is itself broken.
The upstream fix PR [#65584](https://github.com/vllm-project/vllm/pull/65584) stops connectors from transferring the last token, so they no longer produce this input.
The manager still accepts it, so this script keeps exiting 1 after that fix; it documents a precondition the connectors have to uphold.
On the vLLM main of the time, #65584 crashed every NIXL scheduler at start-up and the bidirectional reverse pull still hit the rewind.
A [review with both findings and a test](https://github.com/vllm-project/vllm/pull/65584#issuecomment-6972041093) went to the PR, and the author adopted both.

## Not covered

- The drafter's own KV. Every group here is a target-model group, and a slot's identity is its token prefix only, so a drafter KV that depends on tokens after its position is not modeled.
- A local prefix hit that ends inside a block followed by an external load of the partial tail (`ext_partial_tail` is 0 in every run).
- Mamba, chunked local attention, R-SWA and HiSparse managers.
- Anything the real scheduler does that this one does not: encoder budgets, priority preemption, async scheduling, pipeline parallelism.

## History

The first version ran against an older local vLLM commit and pinned flags vLLM has since removed (EAGLE block drop, disabled lookahead hashes).
Two reviews of this repository on 2026-12-05 found harness defects that could hide or invent failures: no held-block check, speculative decoding that ran past the output budget, rejected admissions that dropped the request, no preemption under allocation pressure, async loads that wrote into whatever the table held when they finished, MTP re-prefill past what the drafter cached, and full-load runs that transferred generated output.
Those results were removed; the table above is from the fixed harness.
