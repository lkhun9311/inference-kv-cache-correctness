"""Shadow-memory fuzzer for vLLM's full-attention + sliding-window KV manager.

The oracle does not reuse vLLM's allocation logic.
It records, for every physical slot, which token's KV was last written there.
Every simulated forward step then checks that each slot the step reads holds
this request's KV for that position.
A freed block still read, two requests writing one block, or a prefix-cache hit
on wrong content all show up as a read mismatch.

Run from the vLLM worktree with PYTHONPATH pointing at it.
"""

import argparse
import json
import random
import sys
from dataclasses import dataclass, field

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash


@dataclass
class Sim:
    block_size: int
    window: int
    num_blocks: int
    seed: int
    max_len: int
    retention: int | None = None
    full_block_size: int = 0
    preempt_p: float = 0.02
    spec_k: int = 0
    use_eagle: bool = False
    extra: int = 0  # extra_retained_tokens; multi-module MTP re-prefills up to this many tokens
    ext_p: float = 0.0  # chance that admission consults the external KV store
    async_p: float = 0.5  # chance that an external load is asynchronous
    load_fail_p: float = 0.1
    hash_lookahead: int = 0  # num_hash_lookahead_tokens: MTP without the trailing-block drop
    full_load: bool = False  # let an async load cover the whole prompt (vLLM #65550)
    shadow: dict = field(default_factory=dict)  # (block_id, slot) -> token identity
    log: list = field(default_factory=list)


class Mismatch(Exception):
    pass


def token_identity(tokens: list[int], pos: int) -> int:
    # KV at a position depends on the whole prefix up to and including it.
    return hash(tuple(tokens[: pos + 1]))


def read_range(group_is_swa: bool, window: int, pos: int) -> range:
    start = max(0, pos - window + 1) if group_is_swa else 0
    return range(start, pos + 1)


def apply_mutation(name: str | None) -> None:
    """Inject a known defect so the oracle can be shown to fail."""
    if not name:
        return
    from vllm.v1.core import single_type_kv_cache_manager as m

    if name == "early_free":
        # Free sliding-window blocks one block too early.
        orig = m.SlidingWindowManager.get_num_skipped_tokens

        def early(self, n):
            return orig(self, n) + self.block_size if orig(self, n) > 0 else 0

        m.SlidingWindowManager.get_num_skipped_tokens = early
    elif name == "group_alias":
        # Give the second SWA group the first SWA group's blocks.
        from vllm.v1.core import kv_cache_manager as km

        orig_get = km.KVCacheManager.get_blocks

        def aliased(self, request_id):
            blocks = orig_get(self, request_id)
            groups = list(blocks.blocks)
            groups[2] = groups[1]
            return self.create_kv_cache_blocks(tuple(groups))

        km.KVCacheManager.get_blocks = aliased
    elif name == "no_retain":
        # The manager ignores extra_retained_tokens while the drafter still re-prefills.
        def reach(cls, config):
            return config.params.sliding_window - 1

        m.SlidingWindowManager.sliding_window_reach = classmethod(reach)
        # Newer vLLM reads the instance attribute when it frees blocks, so zero that too.
        orig_init = m.SlidingWindowManager.__init__

        def init(self, *args, **kw):
            orig_init(self, *args, **kw)
            self.extra_retained_tokens = 0

        m.SlidingWindowManager.__init__ = init
    elif name == "ext_early_cache":
        # Cache blocks of an async external load before the load lands.
        from vllm.v1.core import kv_cache_manager as km

        orig_alloc = km.KVCacheManager.allocate_slots

        def eager(self, *args, **kw):
            kw["delay_cache_blocks"] = False
            return orig_alloc(self, *args, **kw)

        km.KVCacheManager.allocate_slots = eager
    elif name == "short_hit":
        # Ask for one fewer contiguous block than the window needs on a cache hit.
        orig = m.SlidingWindowManager._contiguous_blocks_for_hit.__func__

        def short(cls, window_size, block_size, use_eagle):
            return max(1, orig(cls, window_size, block_size, use_eagle) - 1)

        m.SlidingWindowManager._contiguous_blocks_for_hit = classmethod(short)
    else:
        raise ValueError(name)


def build_manager(sim: Sim):
    """Full-attention group plus two SWA groups, block sizes may differ (Gemma-like)."""
    from dataclasses import replace
    from math import gcd

    import torch
    from tests.v1.core.test_prefix_caching import _swa_layer
    from tests.v1.core.utils import new_kv_cache_group
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

    fb, sb = sim.full_block_size, sim.block_size
    spec = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)

    def swa():
        layer = _swa_layer(sliding_window=sim.window, block_size=sb, **spec)
        if not sim.extra:
            return layer
        # Mirrors kv_cache_planning: tag every sliding window with the extra retained tokens.
        return replace(layer, manager_config=layer.manager_config.replace_params(
            extra_retained_tokens=sim.extra))

    config = KVCacheConfig(
        num_blocks=sim.num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full"], AttentionSpec(block_size=fb, **spec)),
            new_kv_cache_group(["swa1"], swa()),
            new_kv_cache_group(["swa2"], swa()),
        ],
    )
    hash_bs = gcd(fb, sb)
    manager = make_kv_cache_manager(
        config,
        max_model_len=sim.max_len,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=sim.retention,
        use_eagle=sim.use_eagle,
        num_prefill_lookahead=sim.extra + 1 if sim.extra else 0,
        num_hash_lookahead_tokens=sim.hash_lookahead,
    )
    return manager, hash_bs, [fb, sb, sb], [False, True, True]


def run(sim: Sim, steps: int) -> dict:
    rng = random.Random(sim.seed)
    init_none_hash(sha256)
    w = sim.window
    manager, hash_bs, group_bs, swa_groups = build_manager(sim)
    unit = max(group_bs)
    sched_bs = unit  # lcm of the group block sizes, which here is the largest one
    lookahead_p = sim.extra + 1 if sim.extra else 0

    prefixes = [
        [rng.randrange(50) for _ in range(rng.randrange(unit, 6 * unit))]
        for _ in range(3)
    ]
    running: dict[str, dict] = {}
    waiting: list[dict] = []
    loading: dict[str, dict] = {}
    store: list[tuple] = []  # token sequences whose KV the external connector holds
    next_id = 0
    stats = {"steps": 0, "admitted": 0, "hits": 0, "hit_tokens": 0,
             "alloc_fail": 0, "finished": 0, "reads": 0, "preempted": 0,
             "accepted": 0, "rejected": 0, "ext_sync": 0, "ext_async": 0,
             "ext_tokens": 0, "ext_failed": 0, "ext_partial_tail": 0,
             "reprefills": 0}

    def write(g, table, toks, pos, req, what):
        blk = table[pos // group_bs[g]]
        if blk.is_null:
            raise Mismatch(f"{what} to null block g={g} req={req.request_id} pos={pos}")
        sim.shadow[(blk.block_id, pos % group_bs[g])] = (g, token_identity(toks, pos))

    def check(g, table, toks, pos, req, ctx):
        for rpos in read_range(swa_groups[g], w, pos):
            blk = table[rpos // group_bs[g]]
            if blk.is_null:
                raise Mismatch(f"read of null block g={g} req={req.request_id} "
                               f"pos={pos} reads={rpos} {ctx}")
            if sim.shadow.get((blk.block_id, rpos % group_bs[g])) != (g, token_identity(toks, rpos)):
                raise Mismatch(f"stale KV g={g} req={req.request_id} pos={pos} "
                               f"reads={rpos} block={blk.block_id} {ctx}")
            stats["reads"] += 1

    def compute(req, n: int, drafts: list[int] = ()) -> None:
        """Write then read the KV for positions [c, c + n) in every group.

        Draft tokens extend the sequence for this step only.
        Their KV is written like any other and later overwritten if rejected.
        """
        c = req.num_computed_tokens
        toks = list(req.all_token_ids) + list(drafts)
        tables = manager.get_blocks(req.request_id).blocks
        for g, table in enumerate(tables):
            for pos in range(c, c + n):
                write(g, table, toks, pos, req, "write")
        for g, table in enumerate(tables):
            for pos in range(c, c + n):
                check(g, table, toks, pos, req, f"computed={c} n={n}")
        req.num_computed_tokens += n

    def reprefill(req, start: int, m: int) -> None:
        """Multi-module MTP rewrites the m tokens before the step it just verified.

        Each of them attends to its own window, so blocks down to start - m - window + 1 must still be live.
        """
        toks = list(req.all_token_ids)
        tables = manager.get_blocks(req.request_id).blocks
        lo = max(0, start - m)
        for g, table in enumerate(tables):
            for pos in range(lo, start):
                write(g, table, toks, pos, req, "re-prefill write")
                check(g, table, toks, pos, req, f"re-prefill start={start} m={m}")
        stats["reprefills"] += 1

    def load_external(req, lo: int, hi: int) -> None:
        """The connector writes KV for [lo, hi) into every backed block; it skips null blocks."""
        toks = list(req.all_token_ids)
        for g, table in enumerate(manager.get_blocks(req.request_id).blocks):
            for pos in range(lo, hi):
                blk = table[pos // group_bs[g]]
                if not blk.is_null:
                    sim.shadow[(blk.block_id, pos % group_bs[g])] = (g, token_identity(toks, pos))

    def external_match(req, local: int) -> int:
        toks = tuple(req.all_token_ids)
        best = 0
        for seq in store:
            k = 0
            for a, b in zip(seq, toks, strict=False):
                if a != b:
                    break
                k += 1
            best = max(best, k)
        ext = max(0, best - local)
        if ext and rng.random() < 0.5:
            # Connectors often hold whole blocks only.
            ext = max(0, (local + ext) // sched_bs * sched_bs - local)
        return ext

    def save_external(req) -> None:
        if sim.ext_p and req.num_computed_tokens:
            store.append(tuple(req.all_token_ids[: req.num_computed_tokens]))
            del store[:-12]

    def reserve_lookahead(req, c: int, n: int) -> int:
        # Scheduler._reserve_prefill_lookahead.
        if lookahead_p:
            remaining = req.num_tokens - c - n
            if 0 < remaining < lookahead_p:
                n -= lookahead_p - remaining
        return max(n, 0)

    def admit(st) -> bool:
        req = st["req"]
        if req.num_computed_tokens:
            # Back from an external load: blocks already held, no new lookup.
            left = req.num_tokens - req.num_computed_tokens
            n = reserve_lookahead(req, req.num_computed_tokens, max(1, min(left, rng.choice([unit, 2 * unit, left]))))
            if n == 0:
                n = left
            if manager.allocate_slots(req, n) is None:
                stats["alloc_fail"] += 1
                return False
            sim.log.append(("resume", req.request_id, req.num_computed_tokens, n))
            compute(req, n)
            running[req.request_id] = st
            return True
        computed, num_hit, _ = manager.get_computed_blocks(req)
        ext, is_async = 0, False
        if sim.ext_p and rng.random() < sim.ext_p:
            tail = num_hit % sched_bs
            aligned = num_hit - tail
            ext_tokens = external_match(req, aligned)
            is_async = rng.random() < sim.async_p
            if not is_async or not sim.full_load:
                # A sync load leaves at least one token to compute.
                # Async loads do too unless full_load reproduces #65550 (NIXL/Mooncake load the whole prompt).
                ext_tokens = max(0, min(ext_tokens, req.num_tokens - 1 - aligned))
            if tail and ext_tokens > tail:
                computed = manager.truncate_computed_blocks(computed, aligned)
                num_hit = aligned
                ext = ext_tokens
                stats["ext_partial_tail"] += 1
            elif tail:
                ext = 0
            else:
                ext = ext_tokens
            is_async = is_async and ext > 0
        num_computed = num_hit + ext
        left = req.num_tokens - num_computed
        if is_async:
            n = 0
        else:
            n = max(1, min(left, rng.choice([unit, 2 * unit, 3 * unit, left])))
            n = reserve_lookahead(req, num_computed, n) or left
        res = manager.allocate_slots(req, n, num_hit, computed,
                                     num_external_computed_tokens=ext,
                                     delay_cache_blocks=is_async)
        if res is None:
            stats["alloc_fail"] += 1
            return False
        stats["admitted"] += 1
        if num_hit:
            stats["hits"] += 1
            stats["hit_tokens"] += num_hit
        if ext:
            stats["ext_async" if is_async else "ext_sync"] += 1
            stats["ext_tokens"] += ext
        req.num_computed_tokens = num_computed
        sim.log.append(("admit", req.request_id, req.num_tokens, num_hit, ext, is_async, n))
        if is_async:
            st["load"] = (num_hit, num_computed, rng.randrange(1, 4))
            loading[req.request_id] = st
            return True
        if ext:
            load_external(req, num_hit, num_computed)
        compute(req, n)
        running[req.request_id] = st
        return True

    def finish_load(st) -> None:
        # Scheduler._update_waiting_for_remote_kv after the transfer ends.
        req = st["req"]
        lo, hi, _ = st.pop("load")
        if rng.random() < sim.load_fail_p:
            # Several KV cache groups fail closed: recompute everything.
            stats["ext_failed"] += 1
            req.num_computed_tokens = 0
            manager.free(req)
            sim.log.append(("load_failed", req.request_id))
        else:
            load_external(req, lo, hi)
            manager.cache_blocks(req, req.num_computed_tokens)
            if req.num_computed_tokens == req.num_tokens:
                req.num_computed_tokens = req.num_tokens - 1
            sim.log.append(("loaded", req.request_id, req.num_computed_tokens))
        waiting.insert(0, st)

    for _step in range(steps):
        stats["steps"] += 1
        for rid in list(loading):
            st = loading[rid]
            lo, hi, left = st["load"]
            if left <= 1:
                del loading[rid]
                finish_load(st)
            else:
                st["load"] = (lo, hi, left - 1)
        busy = len(running) + len(loading)
        if waiting and busy < 4:
            st = waiting[0]
            if admit(st):
                waiting.pop(0)
        elif busy < 4 and rng.random() < 0.5:
            rid = str(next_id)
            next_id += 1
            prompt = list(rng.choice(prefixes)) if rng.random() < 0.7 else []
            prompt += [rng.randrange(50) for _ in range(rng.randrange(1, 4 * unit))]
            req = make_request(rid, prompt, hash_bs, sha256,
                               num_hash_lookahead_tokens=sim.hash_lookahead)
            admit({"req": req, "out_left": rng.randrange(1, 3 * unit)})
        for rid in list(running):
            st = running[rid]
            req = st["req"]
            if rng.random() < sim.preempt_p:
                # Preemption as the scheduler does it: free, reset, requeue.
                save_external(req)
                manager.free(req)
                req.num_computed_tokens = 0
                del running[rid]
                waiting.append(st)
                stats["preempted"] += 1
                sim.log.append(("preempt", rid))
                continue
            left = req.num_tokens - req.num_computed_tokens
            if left > 0:
                n = min(left, rng.choice([1, unit - 1 or 1, unit, 2 * unit + 1]))
                n = reserve_lookahead(req, req.num_computed_tokens, n) or left
            else:
                if st["out_left"] == 0 or rng.random() < 0.03 or req.num_tokens >= sim.max_len - 2:
                    save_external(req)
                    manager.free(req)
                    del running[rid]
                    stats["finished"] += 1
                    sim.log.append(("free", rid))
                    continue
                req.append_output_token_ids(rng.randrange(50))
                st["out_left"] -= 1
                n = 1
            drafts = []
            decoding = (req.num_computed_tokens >= req.num_prompt_tokens
                        and req.num_tokens - req.num_computed_tokens == 1 and n == 1)
            if decoding and sim.spec_k:
                drafts = [rng.randrange(50) for _ in range(sim.spec_k)]
                if req.num_tokens + len(drafts) >= sim.max_len - 2:
                    drafts = []
            req.spec_token_ids = list(drafts)
            lookahead = sim.spec_k if (sim.use_eagle and drafts) else 0
            if manager.allocate_slots(req, n + len(drafts), num_lookahead_tokens=lookahead) is None:
                stats["alloc_fail"] += 1
                req.spec_token_ids = []
                continue
            start = req.num_computed_tokens
            sim.log.append(("step", rid, start, n, len(drafts)))
            compute(req, n + len(drafts), drafts)
            if drafts:
                # Verification: accept a prefix of the drafts, then a bonus token.
                accepted = rng.randrange(len(drafts) + 1)
                rejected = len(drafts) - accepted
                req.num_computed_tokens -= rejected
                for t in drafts[:accepted]:
                    req.append_output_token_ids(t)
                stats["accepted"] += accepted
                stats["rejected"] += rejected
                req.spec_token_ids = []
                req.append_output_token_ids(rng.randrange(50))
                if sim.extra and rejected > 1:
                    reprefill(req, start, min(rejected - 1, sim.extra))
    return stats


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--out", default=None)
    p.add_argument("--spec", action="store_true", help="add speculative decoding")
    p.add_argument("--ext", action="store_true", help="add external connector loads, sync and async")
    p.add_argument("--full-load", action="store_true",
                   help="async loads may cover the whole prompt, which reproduces vLLM #65550")
    p.add_argument("--no-lookahead-hash", action="store_true",
                   help="MTP with neither block drop nor lookahead hashes (vLLM marks this experimental)")
    p.add_argument("--mtp", action="store_true", help="multi-module MTP: extra_retained_tokens and re-prefill")
    p.add_argument("--mutate", choices=["early_free", "short_hit", "group_alias", "no_retain",
                                        "ext_early_cache"], default=None)
    a = p.parse_args()
    # Without the base feature these flags change nothing, and a clean run would look like a pass.
    if a.full_load and not a.ext:
        p.error("--full-load needs --ext")
    if a.no_lookahead_hash and not a.mtp:
        p.error("--no-lookahead-hash needs --mtp")
    apply_mutation(a.mutate)
    results = []
    failures = 0
    for seed in range(a.seeds):
        rng = random.Random(seed)
        bs = rng.choice([2, 4, 16])
        full_bs = bs * rng.choice([1, 1, 2, 4])
        window = bs * rng.choice([1, 2, 3, 4]) + rng.choice([0, 0, 1])
        num_blocks = rng.choice([24, 40, 80, 200])
        retention = rng.choice([None, 0, 0, bs, 2 * bs, 4 * bs])
        spec_k = rng.choice([0, 1, 3]) if a.spec else 0
        if a.mtp:
            # Multi-module MTP: num_prefill_lookahead = k, extra_retained_tokens = k - 1.
            # vLLM requires scheduler_block_size >= num_speculative_tokens here.
            spec_k = rng.choice([k for k in (2, 3, 4, 6, 8) if k <= max(bs, full_bs)])
        extra = spec_k - 1 if a.mtp else 0
        use_eagle = bool(spec_k) and rng.random() < 0.5
        ext_p = rng.choice([0.3, 0.6, 1.0]) if a.ext else 0.0
        sim = Sim(block_size=bs, window=window, num_blocks=num_blocks, seed=seed,
                  max_len=1024, retention=retention, full_block_size=full_bs,
                  spec_k=spec_k, use_eagle=use_eagle, extra=extra, ext_p=ext_p,
                  full_load=a.full_load)
        if a.mtp and not use_eagle and not a.no_lookahead_hash:
            # vLLM's default: lookahead hashes prove the boundary, so there is no block drop.
            sim.hash_lookahead = spec_k
        scheduler_bs = max(bs, full_bs)
        if retention:
            retention = retention * scheduler_bs // bs
            sim.retention = retention
        try:
            stats = run(sim, a.steps)
            results.append({"seed": seed, "bs": bs, "full_bs": full_bs, "window": window,
                            "spec_k": spec_k, "eagle": use_eagle, "extra": extra, "ext_p": ext_p, "hash_la": sim.hash_lookahead,
                            "num_blocks": num_blocks, "retention": retention,
                            "ok": True, **stats})
        except Mismatch as e:
            failures += 1
            results.append({"seed": seed, "bs": bs, "full_bs": full_bs, "window": window,
                            "spec_k": spec_k, "eagle": use_eagle, "extra": extra, "ext_p": ext_p, "hash_la": sim.hash_lookahead,
                            "num_blocks": num_blocks, "retention": retention,
                            "ok": False, "error": str(e),
                            "tail": sim.log[-8:]})
            print(f"seed {seed} k={spec_k} E={extra} ext={ext_p} eagle={use_eagle} bs={bs} fbs={full_bs} "
                  f"w={window} nb={num_blocks} ret={retention}: {e}", file=sys.stderr)
    total = {k: sum(r.get(k, 0) for r in results)
             for k in ("admitted", "hits", "hit_tokens", "alloc_fail", "finished", "reads", "preempted",
                       "accepted", "rejected", "ext_sync", "ext_async", "ext_tokens", "ext_failed",
                       "ext_partial_tail", "reprefills")}
    print(json.dumps({"seeds": a.seeds, "failures": failures, **total}))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1, default=str)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
