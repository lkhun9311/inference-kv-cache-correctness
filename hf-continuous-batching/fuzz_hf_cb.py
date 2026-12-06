"""Fuzz Hugging Face transformers continuous batching with a shadow-memory oracle.

The real ContinuousBatchProcessor, PagedAttentionCache, cache allocators, scheduler and OffloadingManager run on CPU.
Only the model forward is replaced: for every layer the harness calls the real `PagedAttentionCache.update` with key
and value states that encode a token identity, so the cache tensor itself is the shadow memory.
A token identity is a hash of the request's token prefix up to that position, so a legitimately shared prefix block
holds the same identity for every request that reads it.

Checks on every simulated forward:
  - read: every key and value row returned by `cache.update` to a request holds that request's identity for the
    position the attention expects there (full: positions 0..p; sliding: the last window), in that layer;
  - write: every write slot lies inside one of the writer's own blocks, in no other live request's block table, in no
    hashed (de-duplication) block, and no two requests write the same slot in one batch;
  - mask: the SDPA attention mask lets each query see exactly its own causal (and sliding-window) keys;
  - input: the batch feeds each request the token the harness generated for that position.
After the run drains, every sector must be back in the pool and the CPU swap pool must be empty.

Usage: python fuzz_hf_cb.py --seeds 0:600 [--inject NAME]
The last stdout line is a JSON summary; exit 1 means at least one seed failed.
"""

import argparse
import hashlib
import json
import random
import sys
import traceback
from collections import Counter
from contextlib import contextmanager

import torch
from transformers import GenerationConfig, LogitsProcessorList, PretrainedConfig
from transformers.generation.configuration_utils import ContinuousBatchingConfig
from transformers.generation.continuous_batching import offloading_manager as om_module
from transformers.generation.continuous_batching.cache import PagedAttentionCache
from transformers.generation.continuous_batching.cache_allocators import cache_allocator as ca_module
from transformers.generation.continuous_batching.cache_allocators import cache_pool as cp_module
from transformers.generation.continuous_batching.cache_allocators import sliding_attention as sa_module
from transformers.generation.continuous_batching.cb_logits_processors import ContinuousBatchingLogitsProcessorList
from transformers.generation.continuous_batching.continuous_api import (
    BackgroundThreadStatus,
    ContinuousBatchProcessor,
    OutputRouter,
)
from transformers.generation.continuous_batching.distributed import DistributedHelper
from transformers.generation.continuous_batching.initialization import resolve_continuous_batching_config
from transformers.generation.continuous_batching.requests import RequestState
from transformers.generation.continuous_batching.scheduler import SCHEDULER_MAPPING

FULL = "full_attention"
SLIDING = "sliding_attention"
EOS = 0
HEAD_DIM = 4
NUM_KV_HEADS = 2


class Mismatch(AssertionError):
    """An oracle check failed: `kind` names the check, the message says where."""

    def __init__(self, kind: str, msg: str) -> None:
        super().__init__(f"[{kind}] {msg}")
        self.kind = kind


# ---------------------------------------------------------------------------------------------------------------- #
# Token identities and their encoding in the cache tensor.
# ---------------------------------------------------------------------------------------------------------------- #


def next_identity(parent: int, token: int) -> int:
    """Chains the identity of a prefix with the next token; 45 bits so it encodes exactly in float32."""
    h = hashlib.blake2b(digest_size=8)
    h.update(parent.to_bytes(8, "little"))
    h.update(token.to_bytes(8, "little", signed=True))
    return (int.from_bytes(h.digest(), "little") & ((1 << 45) - 1)) | 1  # never 0, the zeroed cache


def encode(identities: list[int], layer: int, is_value: bool) -> torch.Tensor:
    """Returns states of shape [1, heads, len, head_dim] whose rows are (id low, id mid, id high, tag)."""
    rows = []
    for ident in identities:
        lo, mid, hi = ident & 0x7FFF, (ident >> 15) & 0x7FFF, ident >> 30
        rows.append([[lo, mid, hi, (layer + 1) * 8 + head * 2 + int(is_value)] for head in range(NUM_KV_HEADS)])
    t = torch.tensor(rows, dtype=torch.float32).reshape(len(identities), NUM_KV_HEADS, HEAD_DIM)
    return t.transpose(0, 1).unsqueeze(0)


def decode(states: torch.Tensor) -> list[tuple[int, int]]:
    """Inverse of encode for states of shape [1, heads, len, head_dim]: (identity, tag) per row and head 0.
    Heads other than 0 must carry the same identity, or the row is reported as identity -1."""
    s = states[0].to(torch.int64)
    out = []
    for r in range(s.shape[1]):
        ids = {int(s[h, r, 0]) | (int(s[h, r, 1]) << 15) | (int(s[h, r, 2]) << 30) for h in range(s.shape[0])}
        tags = [int(s[h, r, 3]) - h * 2 for h in range(s.shape[0])]
        out.append((ids.pop() if len(ids) == 1 else -1, tags[0] if len(set(tags)) == 1 else -1))
    return out


# ---------------------------------------------------------------------------------------------------------------- #
# Injected defects: each is a monkeypatch of the real code that the oracle must catch.
# ---------------------------------------------------------------------------------------------------------------- #


def _inject_double_alloc():
    """The free list forgets to drop the last block it hands out, so the block can go to a second request."""
    orig = cp_module.CachePool.get_free_blocks

    def bad(self, index, num_blocks):
        blocks = orig(self, index, num_blocks)
        if blocks:
            self._free_blocks[index].add_leaves([blocks[-1]])
        return blocks

    return cp_module.CachePool, "get_free_blocks", bad


def _inject_ring_off_by_one():
    """The sliding-window read starts one slot early once the ring has wrapped."""
    orig = sa_module.SlidingAttentionCacheAllocator.get_read_indices

    def bad(self, request_id, past_length, query_length):
        if past_length < self.sliding_window:
            return orig(self, request_id, past_length, query_length)
        start = past_length % self.sliding_window
        idx = self._token_indices_to_physical_indices(request_id, start, self.sliding_window - 1)
        return idx + [self.sentinel_index] * query_length

    return sa_module.SlidingAttentionCacheAllocator, "get_read_indices", bad


def _inject_release_ignores_refcount():
    """Releasing a shared block frees it even though another request still references it."""

    def bad(self, block_id, no_cache=False):
        self.shared_ref_counts.pop(block_id, None)
        if block_id in self.block_to_hash:
            block_hash = self.block_to_hash.pop(block_id)
            self.hash_to_block.pop(block_hash)
        self.cached_blocks.pop(block_id, None)
        return True

    return ca_module.BlockLedger, "release", bad


INJECTIONS = {
    "double_alloc": _inject_double_alloc,
    "ring_off_by_one": _inject_ring_off_by_one,
    "release_ignores_refcount": _inject_release_ignores_refcount,
}


@contextmanager
def patched(name: str | None):
    if name is None:
        yield
        return
    owner, attr, func = INJECTIONS[name]()
    orig = owner.__dict__[attr]
    setattr(owner, attr, func)
    try:
        yield
    finally:
        setattr(owner, attr, orig)


class _NoPinTorch:
    """Delegates to torch but drops pin_memory, which needs an accelerator, so the CPU swap pool can exist on CPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def empty(*args, pin_memory=False, **kwargs):
        return torch.empty(*args, **kwargs)


# ---------------------------------------------------------------------------------------------------------------- #
# Harness.
# ---------------------------------------------------------------------------------------------------------------- #


def random_setup(rng: random.Random) -> dict:
    layout = rng.choice(["full", "sliding", "hybrid", "hybrid"])
    num_layers = rng.randint(1, 3) if layout != "hybrid" else rng.randint(2, 4)
    if layout == "full":
        layer_types = [FULL] * num_layers
    elif layout == "sliding":
        layer_types = [SLIDING] * num_layers
    else:
        layer_types = [rng.choice([FULL, SLIDING]) for _ in range(num_layers)]
        layer_types[rng.randrange(num_layers)] = FULL
        layer_types[rng.randrange(num_layers)] = SLIDING
        if FULL not in layer_types:
            layer_types[0] = FULL
    return {
        "layer_types": layer_types,
        "sliding_window": rng.randint(2, 14),
        "page_size": rng.choice([4, 4, 8]),
        "num_blocks": rng.randint(3, 16),
        "max_batch_tokens": rng.choice([4, 8, 16, 32, 64]),
        "scheduler": rng.choice(list(SCHEDULER_MAPPING)),
        "allow_block_sharing": rng.random() < 0.8,
        "cpu_offload_sectors": rng.choice([0, 0, 1, 2, 4, 16]),
        "safety_margin": rng.choice([0.0, 0.0, 0.1, 0.3]),
        "vocab": rng.choice([3, 5, 50]),
    }


def build(setup: dict):
    cfg = PretrainedConfig(
        num_hidden_layers=len(setup["layer_types"]),
        num_attention_heads=NUM_KV_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        hidden_size=NUM_KV_HEADS * HEAD_DIM,
        vocab_size=setup["vocab"],
        sliding_window=setup["sliding_window"],
        layer_types=setup["layer_types"],
    )
    cfg._attn_implementation = "sdpa"
    cb = ContinuousBatchingConfig(
        page_size=setup["page_size"],
        num_blocks=setup["num_blocks"],
        max_batch_tokens=setup["max_batch_tokens"],
        max_memory_percent=0.5,
        allow_block_sharing=setup["allow_block_sharing"],
        use_async_batching=False,
        scheduler_type=setup["scheduler"],
        safety_margin=setup["safety_margin"],
        cpu_offload_space=0.0,
    )
    cb = resolve_continuous_batching_config(cfg, cb, None, False, device=torch.device("cpu"))
    dh = DistributedHelper(None, None)
    cache = PagedAttentionCache(cfg, cb, "cpu", dh, dtype=torch.float32)
    cb.cpu_offload_space = setup["cpu_offload_sectors"] * cache.bytes_per_sector / 1024**3
    scheduler = SCHEDULER_MAPPING[setup["scheduler"]](cache, cb.safety_margin, cb.max_requests_per_batch)
    om_module.torch = _NoPinTorch()
    try:
        bp = ContinuousBatchProcessor(
            cache=cache,
            config=cfg,
            generation_config=GenerationConfig(do_sample=False),
            continuous_batching_config=cb,
            logit_processor=ContinuousBatchingLogitsProcessorList(LogitsProcessorList()),
            input_queue=None,
            cancel_queue=None,
            output_router=OutputRouter(),
            background_thread_status=BackgroundThreadStatus(),
            model_device=torch.device("cpu"),
            model_dtype=torch.float32,
            scheduler=scheduler,
            distributed_helper=dh,
        )
    finally:
        om_module.torch = torch
    # The processor's __del__ runs gc.collect and a device cache flush: slow once per seed, and it fails at exit.
    bp.__class__ = type("CPUBatchProcessor", (ContinuousBatchProcessor,), {"__del__": lambda self: None})
    return cfg, cache, scheduler, bp


class Run:
    def __init__(self, seed: int, setup: dict | None = None) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.setup = setup or random_setup(self.rng)
        self.cfg, self.cache, self.scheduler, self.bp = build(self.setup)
        self.io = self.bp.inputs_and_outputs
        self.window = self.setup["sliding_window"]
        self.allocs = list(self.cache.cache_allocators.items())
        self.tokens: dict[str, list[int]] = {}  # rid -> the request's true token sequence
        self.idents: dict[str, list[int]] = {}  # rid -> identity of each prefix
        self.counters: Counter = Counter()
        self.slot_writer: dict[tuple[int, int], str] = {}  # (allocator, slot) -> last writer, for the reuse counter
        self.next_rid = 0
        self._instrument()

    # Counters only: these wrappers call the real methods and record what they did.
    def _instrument(self) -> None:
        cache, om, c = self.cache, self.bp.offloading_manager, self.counters
        orig_search = cache.search_prefix_match

        def search(request_id, prompt_ids):
            n = orig_search(request_id, prompt_ids)
            c["prefix_hit_tokens"] += n
            c["prefix_hits"] += n > 0
            return n

        cache.search_prefix_match = search
        orig_evict = cache.evict_cached_blocks

        def evict():
            done = orig_evict()
            c["cached_block_evictions"] += done
            return done

        cache.evict_cached_blocks = evict
        for _, alloc in self.allocs:
            orig_mark = alloc.mark_complete_blocks

            def mark(request_id, token_ids, n, _orig=orig_mark, _alloc=alloc):
                before = list(_alloc.block_table[request_id])
                _orig(request_id, token_ids, n)
                c["dedup_swaps"] += sum(a != b for a, b in zip(before, _alloc.block_table[request_id], strict=True))

            alloc.mark_complete_blocks = mark
        orig_offload = om._offload_to_cpu

        def offload(victims, tables):
            done = orig_offload(victims, tables)
            c["cpu_offloads"] += len(done)
            c["soft_resets"] += len(victims) - len(done)
            return done

        om._offload_to_cpu = offload
        orig_restore = om.restore_scheduled_requests

        def restore(requests_in_batch):
            c["cpu_restores"] += sum(f.state.is_cpu_offloaded for f in requests_in_batch)
            return orig_restore(requests_in_batch)

        om.restore_scheduled_requests = restore

    # ------------------------------------------------------------------------------------------------------------ #

    def new_prompt(self) -> list[int]:
        rng, vocab = self.rng, self.setup["vocab"]
        families = getattr(self, "_families", None)
        if families is None:
            families = self._families = [[rng.randint(1, vocab - 1) for _ in range(40)] for _ in range(3)]
        cap = self.setup["page_size"] * max(1, self.setup["num_blocks"] - 2)
        length = rng.randint(1, max(1, min(cap - 1, 30)))
        if rng.random() < 0.6:
            fam = rng.choice(families)
            keep = rng.randint(0, length)
            return fam[:keep] + [rng.randint(1, vocab - 1) for _ in range(length - keep)]
        return [rng.randint(1, vocab - 1) for _ in range(length)]

    def register(self, rid: str, tokens: list[int]) -> None:
        self.tokens[rid] = list(tokens)
        ids, h = [], 0
        for t in tokens:
            h = next_identity(h, t)
            ids.append(h)
        self.idents[rid] = ids

    def append_token(self, rid: str, token: int) -> None:
        self.tokens[rid].append(token)
        self.idents[rid].append(next_identity(self.idents[rid][-1], token))

    def add_request(self) -> None:
        rid = f"r{self.next_rid}"
        self.next_rid += 1
        prompt = self.new_prompt()
        cap = self.setup["page_size"] * max(1, self.setup["num_blocks"] - 2)
        max_new = self.rng.randint(1, max(1, min(20, cap - len(prompt))))
        children = self.rng.choice([0, 0, 0, 0, 1, 2])
        state = RequestState(rid, prompt, max_new_tokens=max_new, eos_token_id=EOS, num_children=children)
        self.register(rid, prompt)
        self.scheduler.add_waiting_request(state)
        self.counters["requests"] += 1
        self.counters["fork_requests"] += children > 0

    def live_ids(self) -> set[str]:
        return set(self.scheduler.active_requests) | set(self.scheduler.waiting_requests)

    def adopt_new_children(self) -> None:
        for rid in self.live_ids():
            if rid not in self.tokens:
                parent = rid.split("__child#")[0]
                if parent == rid or parent not in self.tokens:
                    raise Mismatch("harness", f"unknown request {rid}")
                state = self.scheduler.active_requests.get(rid) or self.scheduler.waiting_requests[rid]
                n = len(state.initial_tokens) + len(state.generated_tokens)
                self.tokens[rid] = self.tokens[parent][:n]
                self.idents[rid] = self.idents[parent][:n]
                self.counters["forks"] += 1

    # ------------------------------------------------------------------------------------------------------------ #

    def expected_positions(self, layer_type: str, past: int, q: int) -> list[int]:
        if layer_type == FULL:
            return list(range(past + q))
        return list(range(past - min(past, self.window - 1), past + q))

    def check_batch(self) -> list[tuple[str, int, int]]:
        """Checks inputs, writes and the mask of the prepared batch; returns (rid, past, q) per request."""
        io = self.io
        n = io.num_request_in_batch
        cu_q = io.cumulative_seqlens_q[: n + 1].tolist()
        input_ids = io.input_ids[: cu_q[-1]].tolist()
        positions = io.position_ids[: cu_q[-1]].tolist()
        batch = []
        for i, fs in enumerate(io.requests_in_batch):
            rid = fs.state.request_id
            pos = positions[cu_q[i] : cu_q[i + 1]]
            q = len(pos)
            past = fs.state.position_offset - q
            if pos != list(range(past, past + q)):
                raise Mismatch("input", f"{rid}: positions {pos} not contiguous from {past}")
            want = self.tokens[rid][past : past + q]
            if input_ids[cu_q[i] : cu_q[i + 1]] != want:
                raise Mismatch("input", f"{rid}: tokens {input_ids[cu_q[i]:cu_q[i + 1]]} != {want} at {past}")
            batch.append((rid, past, q))
        self.check_writes(batch, cu_q)
        if io.attention_mask is not None:
            self.check_masks(batch, cu_q)
        return batch

    def check_writes(self, batch, cu_q) -> None:
        io = self.io
        for g, (name, alloc) in enumerate(self.allocs):
            if io.true_write_sizes[g] != cu_q[-1]:
                raise Mismatch("write", f"{name}: {io.true_write_sizes[g]} write slots for {cu_q[-1]} tokens")
            slots = io.write_index_storage[g, : cu_q[-1]].tolist()
            owners: dict[int, list[str]] = {}
            for rid, table in alloc.block_table.items():
                for b in table:
                    owners.setdefault(b, []).append(rid)
            seen: dict[int, str] = {}
            for i, (rid, past, q) in enumerate(batch):
                mine = slots[cu_q[i] : cu_q[i + 1]]
                pad = max(0, q - self.window) if name == SLIDING else 0
                if mine[:pad] != [alloc.write_trash_index] * pad:
                    raise Mismatch("write", f"{name} {rid}: first {pad} of {q} writes must go to the trash")
                for k, slot in enumerate(mine[pad:], start=past + pad):
                    block, off = divmod(slot, alloc.block_physical_stride)
                    if off >= alloc.tokens_per_page:
                        raise Mismatch("write", f"{name} {rid} pos {k}: slot {slot} outside a layer-0 page")
                    holders = owners.get(block, [])
                    if rid not in holders:
                        raise Mismatch("write", f"{name} {rid} pos {k}: block {block} not in its table")
                    others = [o for o in holders if o != rid]
                    if others:
                        raise Mismatch("write", f"{name} {rid} pos {k}: block {block} also held by {others}")
                    if block in alloc.ledger.block_to_hash:
                        raise Mismatch("write", f"{name} {rid} pos {k}: block {block} is hashed (shared content)")
                    if slot in seen:
                        raise Mismatch("write", f"{name} {rid} pos {k}: slot {slot} also written by {seen[slot]}")
                    seen[slot] = rid
                    prev = self.slot_writer.get((g, slot))
                    if prev is not None and prev != rid:
                        self.counters["slot_reuse_by_other_request"] += 1
                    self.slot_writer[(g, slot)] = rid
                    if name == SLIDING and k >= self.window:
                        self.counters["sliding_wrap_writes"] += 1

    def check_masks(self, batch, cu_q) -> None:
        io = self.io
        for name, _ in self.allocs:
            cu_k = io.cumulative_seqlens_k[name][: len(batch) + 1].tolist()
            mask = io.attention_mask[name][0, 0, : cu_q[-1], : cu_k[-1]] == 0
            want = torch.zeros_like(mask)
            for i, (_, past, q) in enumerate(batch):
                kpos = torch.tensor(self.expected_positions(name, past, q))
                if len(kpos) != cu_k[i + 1] - cu_k[i]:
                    raise Mismatch("mask", f"{name}: seqlen_k {cu_k[i + 1] - cu_k[i]} != {len(kpos)}")
                qpos = torch.arange(past, past + q).unsqueeze(1)
                allowed = kpos.unsqueeze(0) <= qpos
                if name == SLIDING:
                    allowed &= kpos.unsqueeze(0) > qpos - self.window
                want[cu_q[i] : cu_q[i + 1], cu_k[i] : cu_k[i + 1]] = allowed
            if not torch.equal(mask, want):
                bad = (mask != want).nonzero()[0].tolist()
                raise Mismatch("mask", f"{name}: query row {bad[0]} key row {bad[1]} is {bool(mask[*bad])}")

    def forward(self, batch) -> None:
        """Runs the real cache update for every layer and checks every KV row the attention would read."""
        kw = self.io.get_model_kwargs()
        q_ids = [ident for rid, past, q in batch for ident in self.idents[rid][past : past + q]]
        for layer, layer_type in enumerate(self.setup["layer_types"]):
            kwargs = {
                "cu_seq_lens_k": dict(kw["cu_seq_lens_k"]),
                "max_length_k": dict(kw["max_length_k"]),
                "read_index": kw["read_index"],
                "write_index": kw["write_index"],
                "block_table": None,
            }
            k, v = encode(q_ids, layer, False), encode(q_ids, layer, True)
            k_out, v_out = self.cache.update(k, v, layer, kwargs)
            cu_k = kwargs["cu_seq_lens_k"].tolist()
            got_k, got_v = decode(k_out), decode(v_out)
            for i, (rid, past, q) in enumerate(batch):
                pos = self.expected_positions(layer_type, past, q)
                for j, p in enumerate(pos):
                    want = self.idents[rid][p]
                    for got, is_v in ((got_k, 0), (got_v, 1)):
                        ident, tag = got[cu_k[i] + j]
                        if ident != want or tag != (layer + 1) * 8 + is_v:
                            raise Mismatch(
                                "read",
                                f"layer {layer} ({layer_type}) {rid} pos {p} {'V' if is_v else 'K'}: "
                                f"got id {ident} tag {tag}, want id {want} tag {(layer + 1) * 8 + is_v}"
                                f"{self.who_wrote(ident)}",
                            )
                self.counters["kv_rows_checked"] += len(pos)
                if layer_type == SLIDING and past >= self.window:
                    self.counters["sliding_wrap_reads"] += 1

    def who_wrote(self, ident: int) -> str:
        owners = [(rid, p) for rid, ids in self.idents.items() for p, x in enumerate(ids) if x == ident]
        return f" (that id is {owners[:3]})" if owners else " (id of no known prefix)"

    def sample(self, rid: str) -> int:
        h = self.idents[rid][-1]
        r = (h * 0x9E3779B97F4A7C15 + self.seed) >> 20
        return EOS if r % 23 == 0 else 1 + r % (self.setup["vocab"] - 1)

    def step(self) -> bool:
        io = self.io
        if not self.bp.prepare_next_batch():
            return False
        self.adopt_new_children()
        batch = self.check_batch()
        self.forward(batch)
        self.counters["forwards"] += 1
        self.counters["chunked_prefill_steps"] += sum(not fs.has_new_token for fs in io.requests_in_batch)
        j = 0
        for fs, (rid, past, q) in zip(io.requests_in_batch, batch, strict=True):
            if fs.has_new_token:
                if len(self.tokens[rid]) != past + q:
                    raise Mismatch("harness", f"{rid}: new token at {past + q} but {len(self.tokens[rid])} known")
                token = self.sample(rid)
                self.append_token(rid, token)
                io.output_ids[0, j] = token
                j += 1
        self.bp.update_batch()
        self.adopt_new_children()
        for rid in self.live_ids():
            state = self.scheduler.active_requests.get(rid) or self.scheduler.waiting_requests[rid]
            seq = state.initial_tokens + state.generated_tokens
            if seq != self.tokens[rid][: len(seq)] or len(seq) < len(self.tokens[rid]) - 1:
                raise Mismatch("harness", f"{rid}: state tokens diverged from the harness record")
        return True

    def run(self, max_steps: int = 400) -> None:
        rng = self.rng
        target = rng.randint(4, 30)
        for _ in range(rng.randint(1, 6)):
            self.add_request()
        steps = 0
        while steps < max_steps:
            if self.counters["requests"] < target and rng.random() < 0.4:
                for _ in range(rng.randint(1, 3)):
                    self.add_request()
            live = sorted(self.live_ids())
            if live and rng.random() < 0.04:
                self.scheduler.set_request_cancellation(rng.choice(live))
                self.counters["cancels"] += 1
            try:
                progressed = self.step()
            except RuntimeError as e:
                if "no requests can be offloaded" in str(e):
                    self.counters["stuck"] += 1
                    return
                raise
            steps += 1
            if not progressed and self.counters["requests"] >= target and not self.scheduler.has_pending_requests():
                break
        if self.scheduler.has_pending_requests():
            self.counters["unfinished_at_cap"] += 1
            return
        self.check_drained()

    def check_drained(self) -> None:
        cache = self.cache
        for name, alloc in self.allocs:
            if alloc.block_table:
                raise Mismatch("leak", f"{name}: block tables left {sorted(alloc.block_table)}")
        cache.evict_cached_blocks()
        cache.pool.try_to_free_sectors()
        if cache.pool.num_free_sectors != cache.num_sectors:
            raise Mismatch("leak", f"{cache.pool.num_free_sectors} of {cache.num_sectors} sectors free after drain")
        if self.bp.offloading_manager._request_id_to_cpu_blocks:
            raise Mismatch("leak", "CPU swap pool still holds blocks after drain")
        self.counters["drained"] += 1


def run_seed(seed: int, inject: str | None = None, cpu_offload: bool = True) -> dict:
    with patched(inject):
        try:
            setup = random_setup(random.Random(seed))
            if not cpu_offload:
                setup["cpu_offload_sectors"] = 0
            r = Run(seed, setup)
        except Exception as e:  # a setup the real config rejects is skipped and counted
            return {"seed": seed, "status": "setup_rejected", "error": f"{type(e).__name__}: {e}"}
        try:
            r.run()
        except Mismatch as e:
            return {"seed": seed, "status": "fail", "kind": e.kind, "error": str(e), "setup": r.setup,
                    "counters": dict(r.counters)}
        except Exception as e:
            frames = [f for f in traceback.extract_tb(e.__traceback__) if "transformers" in f.filename]
            where = f"{frames[-1].filename.split('transformers/')[-1]}:{frames[-1].lineno}" if frames else "harness"
            where += " via " + " > ".join(f.name for f in frames[-3:])
            return {"seed": seed, "status": "fail", "kind": f"crash at {where}", "error": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc()[-1500:], "setup": r.setup, "counters": dict(r.counters)}
    return {"seed": seed, "status": "pass", "setup": r.setup, "counters": dict(r.counters)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:100", help="start:stop")
    ap.add_argument("--inject", choices=sorted(INJECTIONS))
    ap.add_argument("--no-cpu-offload", action="store_true", help="never give the CPU swap pool any sector")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    start, stop = map(int, args.seeds.split(":"))
    totals: Counter = Counter()
    status: Counter = Counter()
    kinds: Counter = Counter()
    layouts: Counter = Counter()
    failures = []
    for seed in range(start, stop):
        res = run_seed(seed, args.inject, cpu_offload=not args.no_cpu_offload)
        status[res["status"]] += 1
        if "setup" in res:
            types = set(res["setup"]["layer_types"])
            layouts["hybrid" if len(types) == 2 else types.pop()] += 1
        totals.update(res.get("counters", {}))
        if res["status"] == "fail":
            kinds[res["kind"]] += 1
            failures.append({k: res[k] for k in ("seed", "kind", "error")})
            if args.verbose:
                print(json.dumps(res), file=sys.stderr)
    summary = {
        "inject": args.inject,
        "cpu_offload": not args.no_cpu_offload,
        "seeds": stop - start,
        "status": dict(status),
        "fail_kinds": dict(kinds),
        "layouts": dict(layouts),
        "counters": dict(sorted(totals.items())),
        "first_failures": failures[:5],
    }
    print(json.dumps(summary))
    return 1 if status["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
