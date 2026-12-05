"""Minimal reproduction of vLLM #65550 at the KV cache manager.

A full-prompt async KV load leaves the recomputed last token's window unbacked.

Sequence, as the scheduler drives it on a P/D decode instance (NIXL do_remote_prefill):
1. get_num_new_matched_tokens returns the whole prompt L, load_kv_async=True.
2. allocate_slots(req, 0, num_external_computed_tokens=L, delay_cache_blocks=True).
   The sliding-window group frees everything below L - (window - 1).
3. The load finishes; _update_waiting_for_remote_kv sees num_computed == L and rewinds to L - 1
   so the last prompt token is recomputed and the first output token can be sampled.
4. Position L - 1 attends to [L - window, L - 1].
   Position L - window was already freed in step 2, so its block-table entry is the null block.

The control path (plain local prefill of the same prompt) keeps that block.
Steps 1 and 3 are driven by hand here, so this checks the KV cache manager, not the scheduler or a connector.
The upstream fix (#65584) makes connectors stop the transfer short of the last token, so they no longer
produce this input; the manager itself still accepts it, and this script keeps exiting 1 after that fix.
Exit 1 when the manager reads the null block here, 0 when it does not, 2 when the control path is itself broken.
Run from a vLLM checkout with PYTHONPATH pointing at it.
"""

import sys

import torch
from tests.v1.core.test_prefix_caching import _swa_layer, make_kv_cache_manager, make_request
from tests.v1.core.utils import new_kv_cache_group
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

BLOCK = 16
WINDOW = 128
# L - WINDOW + 1 is a multiple of BLOCK, so position L - WINDOW sits in the last fully skipped block.
L = WINDOW - 1 + BLOCK


def invalid(why: str) -> int:
    # Exit 1 means the bad read was seen; a setup failure must not look like that.
    print(f"setup failed: {why}; result is invalid")
    return 2


def build():
    spec = dict(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full"], AttentionSpec(**spec)),
            new_kv_cache_group(["swa"], _swa_layer(sliding_window=WINDOW, **spec)),
        ],
    )
    return make_kv_cache_manager(config, max_model_len=4096, enable_caching=True, hash_block_size=BLOCK)


def unbacked_reads(manager, req) -> list[int]:
    """Positions the last prompt token reads in the sliding-window group that map to the null block."""
    pos = req.num_computed_tokens
    table = manager.get_blocks(req.request_id).blocks[1]
    return [p for p in range(pos - WINDOW + 1, pos + 1) if table[p // BLOCK].is_null]


def external_full_prompt_load() -> list[int]:
    manager = build()
    req = make_request("pd", list(range(L)), BLOCK, sha256)
    blocks, num_hit, _ = manager.get_computed_blocks(req)
    if num_hit != 0:
        sys.exit(invalid("unexpected local cache hit"))
    # Calls with side effects stay out of assert, which python -O removes.
    allocated = manager.allocate_slots(req, 0, num_hit, blocks, num_external_computed_tokens=L, delay_cache_blocks=True)
    if allocated is None:
        sys.exit(invalid("allocation failed"))
    req.num_computed_tokens = L
    # Scheduler._update_waiting_for_remote_kv after a successful load.
    manager.cache_blocks(req, req.num_computed_tokens)
    req.num_computed_tokens = L - 1
    if manager.allocate_slots(req, 1) is None:
        sys.exit(invalid("allocation failed"))
    return unbacked_reads(manager, req)


def local_prefill() -> list[int]:
    manager = build()
    req = make_request("local", list(range(L)), BLOCK, sha256)
    blocks, num_hit, _ = manager.get_computed_blocks(req)
    if manager.allocate_slots(req, L - 1, num_hit, blocks) is None:
        sys.exit(invalid("allocation failed"))
    req.num_computed_tokens = L - 1
    if manager.allocate_slots(req, 1) is None:
        sys.exit(invalid("allocation failed"))
    return unbacked_reads(manager, req)


def main() -> int:
    init_none_hash(sha256)
    control = local_prefill()
    bad = external_full_prompt_load()
    print(f"block={BLOCK} window={WINDOW} prompt={L} recomputed position={L - 1}")
    print(f"local prefill: unbacked reads {control}")
    print(f"full-prompt async load: unbacked reads {bad}")
    if control:
        # The control must be clean, or the result says nothing about the load path.
        print("control path has unbacked reads; result is invalid")
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
