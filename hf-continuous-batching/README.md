# Continuous batching KV cache (Hugging Face transformers)

Does any request in transformers continuous batching read a KV slot that holds another request's KV, or stale KV of its own?
Issue [#3](https://github.com/lkhun9311/inference-kv-cache-correctness/issues/3).

Checked at transformers 5.23.0 (torch 2.14.0+cpu).
The checked functions are unchanged on `main` at `fbdb715c41` (2026-12-05) for the finding below; the rest of `main` was not re-run.

## Limits first

- Only the index-based cache path is driven: `read_index` / `write_index` with SDPA masks.
  The decode fast path (`fill_block_table` plus flash `flash_attn_with_kvcache`) needs CUDA or XPU and is not run.
- Synchronous batching only.
  Async batching (`ContinuousBatchingAsyncIOs`) needs device streams and events, so the in-flight offload rollback is not covered.
- No padding: CUDA graphs and compile are off, so padded index slots (read and write trash) are not exercised.
- No tensor parallelism, no warmup, no logits processors.
- The model forward is replaced by the harness; sampling is a deterministic function of the token prefix.
- The CPU swap pool is a plain tensor: pinned memory needs an accelerator, so `torch.empty(pin_memory=True)` inside `offloading_manager` is replaced by an unpinned allocation.
  The pool's bookkeeping is untouched.
- A clean run means no mismatch on the paths reached, counted below, not that the code is correct.

## How it works

`fuzz_hf_cb.py` builds the real `ContinuousBatchProcessor` with the real `PagedAttentionCache`, full and sliding allocators, `CachePool`, `FIFOScheduler` / `PrefillFirstScheduler` and `OffloadingManager`, from a tiny `PretrainedConfig` with no weights.
Each step calls the real `prepare_next_batch`, then a fake forward, then the real `update_batch`.

The fake forward calls the real `PagedAttentionCache.update` for every layer.
Its key and value states encode a token identity per row (a hash of the request's token prefix up to that position, plus a layer and K/V tag), so the cache tensor itself is the shadow memory.
That covers every real copy too: fork copies, CPU offload and restore, de-duplication swaps.

Checks per forward:

| Check | Fails when |
|---|---|
| read | a K or V row returned by `cache.update` for a request is not that request's identity for the position the attention expects (full: `0..p`; sliding: the last `window - 1` plus the query) in that layer |
| write | a write slot is outside the writer's own blocks, in another live request's block table, in a hashed (shareable) block, written twice in one batch, or sliding padding does not go to the write trash |
| mask | the SDPA mask lets a query see a key other than its own causal (and in-window) keys |
| input | the batch feeds a token other than the one the harness generated for that position |
| leak | after the run drains, a block table, a sector or a CPU swap block is still held |

Identical prefixes legitimately share KV, so sharing alone is not flagged.

Each seed draws a layout (full only, sliding only, hybrid), 1 to 4 layers, a window of 2 to 14, page size 4 or 8, 3 to 16 blocks, a batch token budget of 4 to 64, a scheduler, block sharing on or off, a CPU swap pool of 0 to 16 sectors, a safety margin and a vocabulary of 3, 5 or 50.
Prompts come from three shared families or are random; requests may ask for 1 or 2 children (forks) and are cancelled at random.

```bash
python fuzz_hf_cb.py --seeds 0:600 --no-cpu-offload
python fuzz_hf_cb.py --seeds 0:600
python fuzz_hf_cb.py --seeds 0:100 --no-cpu-offload --inject ring_off_by_one
pytest -q tests/test_hf_cb_oracle.py   # from the repository root
```

## Results (600 seeds each, transformers 5.23.0)

Summaries are in [`results/`](results/).

| Run | Pass | Fail |
|---|---|---|
| `--no-cpu-offload` | 600 | 0 |
| with CPU swap pool | 556 | 44, all the crash below |

No read, write, mask, input or leak mismatch in either run.
What the clean `--no-cpu-offload` run reached:

| Counter | Value |
|---|---|
| layouts full / sliding / hybrid | 156 / 147 / 297 |
| forwards | 38,631 |
| KV rows checked (per layer, K and V) | 2,866,823 |
| sliding reads after the ring wrapped | 87,156 |
| sliding writes past the window (ring reuse) | 92,280 |
| slot writes reusing a slot another request wrote (block reuse) | 202,024 |
| prefix-cache hits / tokens | 819 / 6,548 |
| de-duplication swaps | 412 |
| cached-block evictions | 870 |
| forks / soft resets / cancels | 4,848 / 2,888 / 1,519 |
| chunked prefill steps | 16,304 |

The CPU swap pool run additionally reached 774 CPU offloads and 742 restores without a KV mismatch.

## Finding: CPU swap pool reservation crashes instead of declining

Not a KV mismatch: a crash on the CPU offload path (only with `cpu_offload_space > 0`; the default is 0).

`OffloadingManager._reserve_cpu_blocks` (`offloading_manager.py:321`) computes the sectors it needs from the free block count, then, when free sectors are short, calls `CachePool.try_to_free_sectors()` (line 333).
That call turns every fully free block tree back into a sector (`cache_pool.py:115`, `delete_full_trees` at 73), so blocks it just counted as free are gone, but the sector count is not recomputed.
`get_free_blocks` (line 341) then pops more leaves than exist and `RegularTrees.pop_leaves` raises `ValueError` (`cache_pool.py:48`).
The caller expects `None` (does not fit, soft reset instead).
Free full trees appear whenever a restored request returns its CPU blocks (`offloading_manager.py:266`).

Path: `prepare_next_batch` (`continuous_api.py:508` or `520`) → `offload_requests` → `_offload_to_cpu` (`offloading_manager.py:206`) → `_reserve_cpu_blocks` → `ValueError`, caught by the generation loop (`continuous_api.py:1143`), which fails every request.
By then the victims' GPU blocks were already freed.

Reached end to end in 44 of 600 seeds.
Reduced to [`repro_cpu_swap_reserve_crash.py`](repro_cpu_swap_reserve_crash.py): a two-sector pool, one block freed back, a reservation for two blocks raises `Cannot pop 2 leaves from a tree with 1 leaves` instead of returning `None` (exit 1).

Upstream: reported as [transformers#51792](https://github.com/huggingface/transformers/issues/51792) on 2026-12-06, after a search for an existing report (`_reserve_cpu_blocks`, `try_to_free_sectors`, `pop_leaves`, `Cannot pop`, `OffloadingManager`, `cpu_offload_space`, `CachePool`) found none.
On one A10G, `generate_batch` finishes 6, 8 and 2 of 64 requests on main at `cpu_offload_space` 0.002, 0.004 and 0.008 GiB, and 64 of 64 with the fix: [`gpu-kit/`](gpu-kit/), [`results/gpu-a10g-2026-12-06/`](results/gpu-a10g-2026-12-06/).
`_reserve_cpu_blocks` is identical on `main` at `fbdb715c41`.
The issue was closed as completed on 2026-12-14 by [transformers#52068](https://github.com/huggingface/transformers/pull/52068) (`e1fed11e0e`, merged 2026-12-14), which frees the free sectors before counting free blocks.
No release up to 5.27.1 contains it; see [`../findings/transformers-51792.md`](../findings/transformers-51792.md).

## Injected defects

Each is a monkeypatch of the real code; 100 seeds each, `--no-cpu-offload`.

| Defect | Patch | Caught |
|---|---|---|
| `double_alloc` | `CachePool.get_free_blocks` leaves the last handed-out block in the free list | 100 / 100 (write 84, read 16) |
| `ring_off_by_one` | sliding `get_read_indices` starts at `past % window` after the ring wraps | 65 / 100 (read 65); a seed without a sliding layer cannot catch it |
| `release_ignores_refcount` | `BlockLedger.release` frees a block another request still references | 46 / 100 (write 35, read 11); a seed without block sharing cannot catch it |
