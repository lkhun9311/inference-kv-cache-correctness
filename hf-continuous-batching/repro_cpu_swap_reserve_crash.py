"""Minimal reproduction: the CPU swap pool reservation crashes instead of declining.

`OffloadingManager._reserve_cpu_blocks` sizes the new sectors it needs from the free block count, then, if sectors
are short, calls `CachePool.try_to_free_sectors()`.
That call turns every fully free block tree back into a free sector, so the free blocks it just counted are gone, but
the sector count is not recomputed.
`get_free_blocks` then pops more leaves than exist and raises ValueError.
The caller expects None ("does not fit", fall back to soft reset); the ValueError instead leaves
`offload_requests` and ends the generation loop for every request.

This script drives the real OffloadingManager and CachePool on CPU.
Exit 1 when the defect reproduces, 0 when the reservation behaves, 2 when the setup is not the one described.
"""

import sys

import torch
from transformers import PretrainedConfig
from transformers.generation.configuration_utils import ContinuousBatchingConfig
from transformers.generation.continuous_batching import offloading_manager as om_module
from transformers.generation.continuous_batching.cache import PagedAttentionCache
from transformers.generation.continuous_batching.distributed import DistributedHelper
from transformers.generation.continuous_batching.initialization import resolve_continuous_batching_config
from transformers.generation.continuous_batching.scheduler import FIFOScheduler


class NoPinTorch:
    """Pinned memory needs an accelerator; on CPU the pool is a plain tensor, which changes no bookkeeping."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def empty(*args, pin_memory=False, **kwargs):
        return torch.empty(*args, **kwargs)


def main() -> int:
    cfg = PretrainedConfig(num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, head_dim=4,
                           hidden_size=4, vocab_size=8, layer_types=["full_attention"])
    cfg._attn_implementation = "sdpa"
    cb = ContinuousBatchingConfig(page_size=4, num_blocks=8, max_batch_tokens=8, max_memory_percent=0.5)
    cb = resolve_continuous_batching_config(cfg, cb, None, False, device=torch.device("cpu"))
    dh = DistributedHelper(None, None)
    cache = PagedAttentionCache(cfg, cb, "cpu", dh, dtype=torch.float32)
    om_module.torch = NoPinTorch()
    # A CPU swap pool of exactly two sectors.
    om = om_module.OffloadingManager(cache, FIFOScheduler(cache, None, 8), 2 * cache.bytes_per_sector / 1024**3,
                                     0.8, None, dh)
    om_module.torch = torch
    pool, alloc = om._cpu_pool, cache.cache_allocators["full_attention"]
    if pool is None or pool.num_sectors != 2 or alloc.blocks_per_sector != 1:
        print(f"unexpected setup: pool={pool and pool.num_sectors} blocks_per_sector={alloc.blocks_per_sector}")
        return 2

    # Two offloaded requests take one CPU block each, so both sectors are in use.
    first = om._reserve_cpu_blocks({"full_attention": 1})
    om._reserve_cpu_blocks({"full_attention": 1})
    # The first one is restored: restore_scheduled_requests gives its CPU block back with free_blocks.
    pool.free_blocks(alloc.index, first["full_attention"])
    print(f"before: free sectors={pool.num_free_sectors}, free blocks={pool.count_free_blocks(alloc.index)}")

    # A new victim needs two blocks; only one is free, so the right answer is None (soft reset instead).
    try:
        got = om._reserve_cpu_blocks({"full_attention": 2})
    except ValueError as e:
        print(f"DEFECT: _reserve_cpu_blocks raised {type(e).__name__}: {e}")
        return 1
    print(f"ok: reservation returned {got}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
