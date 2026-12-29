"""Shadow-KV fuzzer for vLLM's async scheduler with speculative decoding.

The real AsyncScheduler runs on CPU with a full-attention group and, optionally, a sliding-window group.
It schedules step k+1 before it has seen step k's sampled tokens, so it counts every draft as computed.
The rejections reach it one step late.
A fake worker applies each SchedulerOutput the way the V2 GPU model runner does.
It keeps its own computed count, corrected by the rejected drafts as soon as it samples (`post_update`).
It feeds each row its own last sampled token and its own drafts, not the scheduler's placeholders.

A shadow records, for every physical slot, which group wrote which token's KV there.
Before every forward, each slot a row reads must hold this request's KV for that position.
Every block a row reads or writes must be held, and no row may write the null block.

Run from a vLLM checkout with PYTHONPATH pointing at it.
"""

import argparse
import json
import random
import sys
from dataclasses import dataclass, field

import torch
from tests.v1.core.utils import EOS_TOKEN_ID, new_kv_cache_group, sliding_window_layer
from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheStage
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

NULL_BLOCK_ID = 0
ZERO = ("zero",)
MUTATIONS = [
    "no_rollback", "swa_ignore_in_flight", "worker_no_rollback", "ignore_flush", "hide_failed_loads",
    "ack_early", "preempt_store_unfenced", "drop_rejected_load", "release_fatal_store",
]


class Mismatch(Exception):
    pass


class Unsupported(Exception):
    """The scheduler sent something the worker model does not cover."""


class Crash(Exception):
    """vLLM's worker raises here by design; the engine would stop, so the seed ends."""

    def __init__(self, stat: str, message: str):
        super().__init__(message)
        self.stat = stat


@dataclass
class Config:
    block_size: int = 4
    num_blocks: int = 40
    max_num_seqs: int = 4
    max_batched_tokens: int = 16
    window: int = 0  # sliding window of the second group; 0 leaves it out
    spec_k: int = 2  # num_speculative_tokens
    async_sched: bool = True
    depth: int = 2  # async_scheduling_depth: steps in flight, the running one included
    vocab: int = 3
    max_prompt: int = 40
    max_tokens: int = 12
    accept_p: float = 0.5  # chance that each draft is accepted, given the previous one was
    abort_p: float = 0.02
    multi_turn_p: float = 0.4
    reset_p: float = 0.01  # chance per step of reset_prefix_cache(reset_running_requests=True)
    offload: bool = False  # OffloadingConnector with a CPU tier
    cpu_bytes: int = 64 * 4096
    lag: int = 0  # a transfer finishes up to this many steps after it starts
    sync_load_bytes: int = 0  # sync_load_budget_bytes: loads up to this size finish before the forward
    fail: float = 0.0  # probability that an async offload transfer fails
    blocks_per_chunk: int = 1  # GPU blocks per CPU chunk
    store_trigger: str = "on_compute"  # the offload extra config `store_trigger`
    reject: float = 0.0  # probability that the worker refuses to submit a load
    fatal: float = 0.0  # probability that a finishing transfer fails fatally


@dataclass
class Worker:
    """What the V2 GPU model runner keeps per request, plus the shadow."""

    block_size: int
    windows: list  # per group: None for full attention, else the window
    tables: dict = field(default_factory=dict)  # req_id -> [list[int] per group]
    computed: dict = field(default_factory=dict)  # req_id -> GPU num_computed_tokens
    cpu_computed: dict = field(default_factory=dict)  # req_id -> num_computed_tokens_np
    prefill_len: dict = field(default_factory=dict)  # req_id -> prefill_len
    tokens: dict = field(default_factory=dict)  # req_id -> all_token_ids the worker has
    drafts: dict = field(default_factory=dict)  # req_id -> the drafter's last proposal
    shadow: dict = field(default_factory=dict)  # (block_id, slot) -> (group, identity)
    stats: dict = field(default_factory=dict)

    def bump(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


def identity(seq: list[int], pos: int) -> int:
    # KV at a position depends on the whole prefix up to and including it.
    return hash(tuple(seq[: pos + 1]))


def make_scheduler(cfg: Config) -> Scheduler:
    # The scheduler never touches a device.
    # Skip the platform's config checks, which require a GPU or triton-cpu.
    from vllm.platforms import current_platform

    current_platform.check_and_update_config = lambda _config: None
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=cfg.max_num_seqs,
            max_num_batched_tokens=cfg.max_batched_tokens,
            max_model_len=1024,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", dtype="float16", seed=42, skip_tokenizer_init=True
        ),
        cache_config=CacheConfig(block_size=cfg.block_size, enable_prefix_caching=True),
        kv_transfer_config=(
            KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": cfg.cpu_bytes,
                    "sync_load_budget_bytes": cfg.sync_load_bytes,
                    "blocks_per_chunk": cfg.blocks_per_chunk,
                    # vLLM refuses offload_prompt_only together with on_preemption.
                    **(
                        {"store_trigger": cfg.store_trigger}
                        if cfg.store_trigger != "on_compute"
                        else {"offload_prompt_only": False}
                    ),
                },
                kv_load_failure_policy="recompute",
            )
            if cfg.offload
            else None
        ),
        speculative_config=(
            SpeculativeConfig(
                model="ngram",
                method="ngram_gpu",
                num_speculative_tokens=cfg.spec_k,
                prompt_lookup_max=cfg.spec_k,
                prompt_lookup_min=1,
            )
            if cfg.spec_k
            else None
        ),
    )
    vllm_config.cache_config.num_gpu_blocks = cfg.num_blocks
    spec = dict(block_size=cfg.block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [new_kv_cache_group(["full"], AttentionSpec(**spec))]
    if cfg.window:
        groups.append(
            new_kv_cache_group(["swa"], sliding_window_layer(AttentionSpec(**spec), cfg.window))
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=cfg.num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )
    if hasattr(kv_cache_config, "global_kv_cache_groups"):
        # Since vllm#71176 planning sets these; the offload config reads them.
        kv_cache_config.global_kv_cache_groups = tuple(groups)
        kv_cache_config.pipeline_stages = (
            KVCacheStage(
                bytes_per_block=sum(g.page_size_bytes for g in groups),
                layers=frozenset(name for g in groups for name in g.layer_names),
            ),
        )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    assert (sched_bs, hash_bs) == (cfg.block_size, cfg.block_size), (sched_bs, hash_bs)
    kv_cache_config.hash_block_size = hash_bs
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, sched_bs, hash_bs
    )
    if cfg.async_sched:
        vllm_config.scheduler_config.async_scheduling = True
        vllm_config.scheduler_config.async_scheduling_depth = cfg.depth
    cls = AsyncScheduler if cfg.async_sched else Scheduler
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=sched_bs,
        hash_block_size=hash_bs,
        collect_stats=True,
    )


def supports_on_preemption() -> bool:
    """Whether this vLLM's offload worker handles store_trigger="on_preemption"."""
    import inspect

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    return "ON_PREEMPTION" in inspect.getsource(OffloadingConnectorWorker.handle_preemptions)


class Offload:
    """The worker side of vLLM's OffloadingConnector, applied to the shadow.

    The scheduler side is the real connector with the real CPU manager.
    A store is submitted at the start of the step after the one that queued it.
    A transfer may finish up to `lag` steps after it starts, and it moves its data when it finishes.
    Stores, loads and sync loads each run on one handler that chains its transfers, so each finishes in order.
    A store therefore reads its source blocks as late as the worker allows.
    A job in `jobs_to_flush`, and a sync load, finish before the step's forward.
    An async load leaves its destination blocks undefined until it finishes, so a read, write or
    zeroing of one in between shows up.
    With `fail` > 0, an async transfer fails with that probability: a failed store leaves its CPU
    chunk undefined and a failed load its destination, and both are reported as `get_finished` does.
    This is all the scheduler may rely on, so a block it hands out while a transfer still uses it shows up.
    With store_trigger="on_preemption", a store is submitted in the step that queued it, before the
    forward and after the flushed jobs, as `handle_preemptions` queues it.
    Its source blocks are already free, so only `jobs_to_flush` keeps them from being overwritten first.
    With `reject` > 0, the worker refuses to submit a load with that probability, as
    `submit_load` returning False makes vLLM's worker do: nothing is copied, and the load is
    reported failed and finished in the same step.
    With `fatal` > 0, a finishing transfer fails fatally with that probability, as the CPU handler does
    once its copy mechanism gives up.
    A fatal store kills the store direction: it and every store still queued are reported fatal, their
    chunks must never be handed out again, and every later store is refused.
    A fatal load makes vLLM's worker raise, so the seed ends as an expected crash.
    """

    def __init__(
        self,
        sched: Scheduler,
        lag: int,
        rng: random.Random,
        mutate: str | None = None,
        fail: float = 0.0,
        reject: float = 0.0,
        fatal: float = 0.0,
    ):
        self.ignore_flush = mutate == "ignore_flush"
        self.hide_failed_loads = mutate == "hide_failed_loads"
        self.ack_early = mutate == "ack_early"  # report an async transfer done when it starts
        self.drop_rejected_load = mutate == "drop_rejected_load"
        self.acked: set[int] = set()
        self.fail = fail
        self.reject = reject
        self.fatal = fatal
        self.store_dead = False
        self.fatal_jobs: set[int] = set()
        self.quarantined: dict[int, int] = {}  # CPU chunk -> fatal store job that may still write it
        self.cs = sched.connector.connector_scheduler
        import inspect

        from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
            OffloadingConnectorWorker,
        )

        # vLLM main submits flushed stores ahead of the other deferred ones.
        self.flush_first = "unflushed_deferred" in inspect.getsource(
            OffloadingConnectorWorker.handle_preemptions
        )
        # Where a failed load is reported: its blocks, or (older vLLM, or more than one group)
        # its request.
        recover = getattr(worker, "_supports_block_error_recovery", None)
        self.block_errors = bool(recover and recover(sched.kv_cache_config))
        self.loading: dict[int, int] = {}  # destination block -> async load job writing it
        self.failed_jobs: set[int] = set()
        self.failed_recving: set[str] = set()
        self.invalid_block_ids: set[int] = set()
        cs = sched.connector.connector_scheduler
        self.on_preemption = "on_preemption" in {
            t.value for t in getattr(cs.config, "store_triggers", ())
        }
        self.blocks_per_chunk = cs.config.blocks_per_chunk
        self.group_ids = [gc.group_idx for gc in cs.config.kv_group_configs]
        self.lag = lag
        self.rng = rng
        self.cpu: dict[int, tuple] = {}
        self.deferred: list = []  # store jobs queued in the last step, submitted in this one
        self.running: dict[int, tuple] = {}  # job_id -> (kind, job, steps left, snapshot)
        self.queues: dict[str, list[int]] = {"store": [], "load": [], "sync": []}
        self.completed: dict[int, int] = {}
        self.finished_recving: set[str] = set()

    def pairs(self, gpu_spec, cpu_spec) -> list[tuple[int, int, tuple[int, int]]]:
        """(group, gpu_block_id, (cpu_chunk_id, slot)), as `iter_pointer_groups` lays them out.

        A chunk holds `blocks_per_chunk` GPU blocks, and a group's first block sits at slot
        `block_index % blocks_per_chunk` of its first chunk.
        """
        gpu = gpu_spec.block_ids.tolist()
        chunks = cpu_spec.block_ids.tolist()
        k = self.blocks_per_chunk
        out, off, coff = [], 0, 0
        for pos, (size, first) in enumerate(zip(gpu_spec.group_sizes, gpu_spec.block_indices, strict=True)):
            if size == 0:
                continue
            g, skip = self.group_ids[pos], first % k
            for j, b in enumerate(gpu[off : off + size]):
                out.append((g, b, (chunks[coff + (skip + j) // k], (skip + j) % k)))
            off += size
            coff += -(-(size + skip) // k)
        assert off == len(gpu) and coff == len(chunks), (off, len(gpu), coff, len(chunks))
        return out

    def read_block(self, w: Worker, bid: int) -> tuple:
        if bid == NULL_BLOCK_ID:
            return ("null",) * w.block_size
        return tuple(w.shadow.get((bid, s)) for s in range(w.block_size))

    def report_failed_load(self, job) -> None:
        """Report a failed load as `_finish_failed_load` does: by block or by request."""
        if self.block_errors:
            self.invalid_block_ids.update(
                b for _, b, _ in self.pairs(job.dst_spec, job.src_spec) if b != NULL_BLOCK_ID
            )
        else:
            self.failed_recving.add(job.req_id)

    def check_new_stores(self, meta, w: Worker) -> None:
        """Check the CPU chunks the scheduler hands to this step's new stores, and its free pool."""
        for c in set(self.quarantined).intersection(self.cs.manager._free_list if self.quarantined else ()):
            raise Mismatch(f"CPU chunk {c}, which fatal store job {self.quarantined[c]} may still write, is free")
        flushed = meta.jobs_to_flush or set()
        # The worker finishes a flushed load before it submits any store of this step.
        reading = {
            c
            for job_id, (kind, job, _, _) in self.running.items()
            if kind == "load" and job_id not in flushed
            for c in job.src_spec.block_ids.tolist()
        }
        for job_id, job in meta.store_jobs.items():
            for c in job.dst_spec.block_ids.tolist():
                if c in self.quarantined:
                    raise Mismatch(
                        f"{job.req_id}: store job {job_id} reuses CPU chunk {c}, which fatal"
                        f" store job {self.quarantined[c]} may still write"
                    )
                if c in reading:
                    w.bump("evicted_under_load")

    def kill_store_direction(self, job_id: int, job, w: Worker) -> None:
        """A fatal store: report it and every queued store fatal, and refuse later stores."""
        self.store_dead = True
        victims = [(job_id, job)] + [(j, self.running.pop(j)[1]) for j in self.queues["store"]]
        self.queues["store"].clear()
        stale = self.cs._stale_job_threshold
        for jid, jb in victims:
            self.completed[jid] = 1
            self.failed_jobs.add(jid)
            self.fatal_jobs.add(jid)
            w.bump("fatal_stores")
            for _, _, chunk in self.pairs(jb.src_spec, jb.dst_spec):
                self.cpu.pop(chunk, None)
            if jid < stale:
                # A store a reset already flushed: vLLM frees its chunks and warns to restart.
                w.bump("fatal_stores_after_reset")
                continue
            for c in jb.dst_spec.block_ids.tolist():
                self.quarantined[c] = jid

    def on_connector_reset(self, unprocessed: set[int], w: Worker) -> None:
        """A reset drops the fatal reports the scheduler had not processed yet, as stale."""
        stale = {jid for jid in self.quarantined.values() if jid in unprocessed}
        self.quarantined = {c: jid for c, jid in self.quarantined.items() if jid not in stale}
        if stale:
            w.bump("fatal_stores_after_reset", len(stale))

    def start(self, kind: str, job_id: int, job, w: Worker, now: bool) -> None:
        if kind == "store" and self.store_dead:
            # `submit_store` returns False once the direction is fatal.
            self.completed[job_id] = 1
            self.failed_jobs.add(job_id)
            w.bump("rejected_stores")
            return
        if kind == "load" and self.reject and self.rng.random() < self.reject:
            if job.sync:
                raise Crash("rejected_sync_load_crashes", f"sync load job {job_id} was refused")
            self.completed[job_id] = 1
            self.failed_jobs.add(job_id)
            w.bump("rejected_loads")
            if not self.drop_rejected_load:
                self.finished_recving.add(job.req_id)
            self.report_failed_load(job)
            return
        snap = None
        if kind == "store":
            snap = [self.read_block(w, b) for _, b, _ in self.pairs(job.src_spec, job.dst_spec)]
        elif not job.sync:
            for _, bid, _ in self.pairs(job.dst_spec, job.src_spec):
                if bid == NULL_BLOCK_ID:
                    continue
                if bid in self.loading:
                    raise Mismatch(f"{job.req_id}: load jobs {self.loading[bid]} and {job_id} both write block {bid}")
                self.loading[bid] = job_id
                for s in range(w.block_size):
                    w.shadow[(bid, s)] = ("loading", job_id)
        self.running[job_id] = (kind, job, 0 if now else self.rng.randint(0, self.lag), snap)
        self.queues["sync" if kind == "load" and job.sync else kind].append(job_id)
        if self.ack_early and not now:
            self.acked.add(job_id)
            self.completed[job_id] = 1
            if kind == "load":
                self.finished_recving.add(job.req_id)

    def finish_through(self, sched: Scheduler, w: Worker, job_id: int) -> None:
        """Finish `job_id` and every job its handler started before it."""
        kind, job = self.running[job_id][:2]
        queue = self.queues["sync" if kind == "load" and job.sync else kind]
        while queue:
            head = queue.pop(0)
            self.finish(sched, w, head)
            if head == job_id:
                return

    def finish(self, sched: Scheduler, w: Worker, job_id: int) -> None:
        kind, job, _, snap = self.running.pop(job_id)
        async_load = kind == "load" and not job.sync
        acked = job_id in self.acked
        self.acked.discard(job_id)
        if self.fatal and self.rng.random() < self.fatal:
            if kind == "load":
                # The copy may still write the destination, so vLLM's worker raises.
                raise Crash("fatal_load_crashes", f"{job.req_id}: load job {job_id} failed fatally")
            self.kill_store_direction(job_id, job, w)
            return
        if async_load:
            for _, bid, _ in self.pairs(job.dst_spec, job.src_spec):
                self.loading.pop(bid, None)
        if (kind == "store" or async_load) and self.fail and self.rng.random() < self.fail:
            self.completed[job_id] = 1
            self.failed_jobs.add(job_id)
            if kind == "store":
                for _, _, chunk in self.pairs(job.src_spec, job.dst_spec):
                    self.cpu.pop(chunk, None)
                w.bump("failed_stores")
                return
            w.bump("failed_loads")
            self.finished_recving.add(job.req_id)
            if not self.hide_failed_loads:
                self.report_failed_load(job)
            return
        if kind == "store":
            for (_, bid, chunk), before in zip(self.pairs(job.src_spec, job.dst_spec), snap, strict=True):
                got = self.read_block(w, bid)
                if got != before:
                    raise Mismatch(f"{job.req_id}: store job {job_id} read block {bid} after it was overwritten")
                self.cpu[chunk] = got
            w.bump("store_jobs")
        else:
            held_ids = set()
            for ids in sched.kv_cache_manager.get_block_ids(job.req_id) if job.req_id in sched.requests else ():
                held_ids.update(ids)
            for _, bid, chunk in self.pairs(job.dst_spec, job.src_spec):
                if bid == NULL_BLOCK_ID:
                    continue
                if bid not in held_ids:
                    raise Mismatch(f"{job.req_id}: load job {job_id} wrote block {bid}, which the request no longer holds")
                data = self.cpu.get(chunk)
                for s in range(w.block_size):
                    w.shadow[(bid, s)] = data[s] if data is not None else ("garbage",)
            w.bump("load_jobs")
            if not job.sync and not acked:
                self.finished_recving.add(job.req_id)
        if not acked:
            self.completed[job_id] = 1

    def before_forward(self, sched: Scheduler, out, w: Worker) -> None:
        meta = out.kv_connector_metadata
        if meta is None:
            return
        self.check_new_stores(meta, w)
        flush = set() if self.ignore_flush else set(meta.jobs_to_flush or ())
        flushed = []
        for job_id in flush:
            job = meta.store_jobs.pop(job_id, None)
            if job is not None:
                flushed.append((job_id, job))
        if self.on_preemption:
            # Every store is a preemption store; the unflushed ones join the deferred ones,
            # which go after the waits.
            w.bump("preemption_stores", len(flushed) + len(meta.store_jobs))
            self.deferred.extend(meta.store_jobs.items())
            meta.store_jobs.clear()
        if self.flush_first:
            # vLLM main: deferred stores being flushed, then flushed loads, then this
            # step's flushed stores; other deferred stores go after the wait.
            deferred = [d for d in self.deferred if d[0] in flush]
            later = [d for d in self.deferred if d[0] not in flush]
        else:
            # Older revisions submit every deferred store, then wait on the flushed jobs.
            deferred, later = self.deferred + flushed, []
            flushed = []
        self.deferred = []
        for job_id, job in deferred:
            self.start("store", job_id, job, w, now=False)
        for job_id in flush:
            if job_id in self.running and self.running[job_id][0] == "load":
                w.bump("flushed_jobs")
                self.finish_through(sched, w, job_id)
        for job_id, job in flushed:
            self.start("store", job_id, job, w, now=False)
        for job_id in flush:
            if job_id in self.running:
                w.bump("flushed_jobs")
                self.finish_through(sched, w, job_id)
        for job_id, job in later:
            self.start("store", job_id, job, w, now=False)
        for job_id, job in meta.load_jobs.items():
            self.start("load", job_id, job, w, now=job.sync)
            if job.sync:
                w.bump("sync_loads")
                self.finish_through(sched, w, job_id)

    def after_forward(self, sched: Scheduler, out, w: Worker) -> None:
        meta = out.kv_connector_metadata
        if meta is not None:
            self.deferred.extend(meta.store_jobs.items())
        for queue in self.queues.values():
            while queue and self.running[queue[0]][2] == 0:
                self.finish(sched, w, queue.pop(0))
        for job_id, (kind, job, left, snap) in list(self.running.items()):
            if left:
                self.running[job_id] = (kind, job, left - 1, snap)

    def take_output(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingWorkerMetadata,
        )
        from vllm.v1.outputs import KVConnectorOutput

        meta = OffloadingWorkerMetadata()
        for job_id in self.completed:
            if job_id in self.fatal_jobs:
                meta.mark_completed(job_id, success=False, fatal=True)
            else:
                meta.mark_completed(job_id, success=job_id not in self.failed_jobs)
        self.completed, self.failed_jobs, self.fatal_jobs = {}, set(), set()
        recv, self.finished_recving = self.finished_recving, set()
        out = KVConnectorOutput(finished_recving=recv or None, kv_connector_worker_meta=meta)
        if self.failed_recving:
            out.failed_recving, self.failed_recving = self.failed_recving, set()
        if self.invalid_block_ids:
            out.invalid_block_ids, self.invalid_block_ids = self.invalid_block_ids, set()
        return out


def held(sched: Scheduler, block_id: int) -> bool:
    return sched.kv_cache_manager.block_pool.blocks[block_id].ref_cnt > 0


def apply_mutation(sched: Scheduler, name: str) -> None:
    """Inject a known defect so the oracle can be shown to fail."""
    from vllm.v1.core import kv_cache_manager as km

    if name == "no_rollback":
        # The scheduler keeps counting rejected drafts as computed.
        orig = type(sched).update_from_output

        def keep(self, scheduler_output, model_runner_output, *a, **k):
            for req_id, toks in zip(
                model_runner_output.req_ids, model_runner_output.sampled_token_ids, strict=True
            ):
                spec = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
                req = self.requests.get(req_id)
                if spec and toks and req is not None:
                    # Pre-pay the rollback the real code is about to apply.
                    rejected = len(spec) - (len(toks) - 1)
                    req.num_computed_tokens += rejected
                    req.num_output_placeholders += rejected
            return orig(self, scheduler_output, model_runner_output, *a, **k)

        sched.update_from_output = keep.__get__(sched)
    elif name == "swa_ignore_in_flight":
        # Free sliding-window blocks as if no in-flight draft could be rejected.
        orig_alloc = km.KVCacheManager.allocate_slots

        def eager(self, request, *a, **k):
            saved = request.num_in_flight_tokens
            request.num_in_flight_tokens = 0
            try:
                return orig_alloc(self, request, *a, **k)
            finally:
                request.num_in_flight_tokens = saved

        km.KVCacheManager.allocate_slots = eager
    elif name == "worker_no_rollback":
        pass  # A worker-side defect; apply_output models it.
    elif name == "preempt_store_unfenced":
        # The scheduler forgets to flush a new preemption store whose freed source
        # blocks this step already reuses.
        cs = sched.connector.connector_scheduler
        orig_track = cs._track_store_job

        def unfenced(*a, trigger, **k):
            job_id = orig_track(*a, trigger=trigger, **k)
            if trigger.value == "on_preemption":
                cs._current_batch_jobs_to_flush.discard(job_id)
            return job_id

        cs._track_store_job = unfenced
    elif name in ("ignore_flush", "hide_failed_loads", "ack_early", "drop_rejected_load"):
        pass  # A worker-side defect; Offload models it.
    elif name == "release_fatal_store":
        # The CPU manager frees a fatal store's chunks as if the store had merely failed.
        from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

        def release(self, keys):
            self._complete_store(keys, None, None, success=False)

        CPUOffloadingManager.quarantine_store = release
    else:
        raise ValueError(name)


def check_waiting(sched: Scheduler, offload: Offload, waited: dict, limit: int) -> None:
    """A request waiting for KV must have a load in flight, or be marked received within `limit` steps.

    The scheduler may leave a received request waiting while the batch is full, so only the mark counts.
    """
    loading = {job.req_id for kind, job, _, _ in offload.running.values() if kind == "load"}
    received = sched.finished_recving_kv_req_ids
    for rid, req in sched.requests.items():
        if req.status != RequestStatus.WAITING_FOR_REMOTE_KVS or rid in loading or rid in received:
            waited.pop(rid, None)
            continue
        waited[rid] = waited.get(rid, 0) + 1
        if waited[rid] > limit:
            raise Mismatch(f"{rid}: not marked received {waited[rid]} steps after its load left the worker")


def ngram_propose(seq: list[int], k: int, max_n: int) -> list[int]:
    """What ngram_gpu proposes after a sampling row (ngram/speculator.py).

    It takes the longest suffix of 1..max_n tokens that also occurs earlier, at its rightmost
    earlier position, and proposes the k tokens that followed it.
    Slots past the end of the sequence, or every slot when nothing matches, repeat the last token.
    """
    L = len(seq)
    for n in range(min(max_n, L - 1), 0, -1):
        suffix = seq[L - n :]
        for pos in range(L - n - 1, -1, -1):
            if seq[pos : pos + n] == suffix:
                start = pos + n
                return [seq[start + i] if start + i < L else seq[-1] for i in range(k)]
    return [seq[-1]] * k


def apply_output(
    sched: Scheduler,
    w: Worker,
    out,
    rng: random.Random,
    cfg: Config,
    mutate: str | None = None,
    offload: "Offload | None" = None,
) -> dict:
    """Run one SchedulerOutput on the fake worker; return the sampled tokens per row.

    Like the GPU, it writes every row's KV first, then runs attention for every row, then samples.
    """
    if out.preempted_req_ids:
        w.bump("preemptions", len(out.preempted_req_ids))
    for rid in set(out.finished_req_ids) | set(out.preempted_req_ids or ()):
        for d in (w.tables, w.computed, w.cpu_computed, w.prefill_len, w.tokens, w.drafts):
            d.pop(rid, None)
    for nr in out.scheduled_new_reqs:
        w.tables[nr.req_id] = [list(b) for b in nr.block_ids]
        w.computed[nr.req_id] = nr.num_computed_tokens
        w.cpu_computed[nr.req_id] = nr.num_computed_tokens
        w.tokens[nr.req_id] = list(nr.prefill_token_ids)
        w.prefill_len[nr.req_id] = len(nr.prefill_token_ids)
        # The draft buffer of a new request starts zeroed (states.py add_request).
        w.drafts[nr.req_id] = [0] * cfg.spec_k
        if nr.num_computed_tokens:
            w.bump("resumed_or_hit")
    cached = out.scheduled_cached_reqs
    for rid, new_ids, cpu in zip(
        cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True
    ):
        # The optimistic CPU mirror (update_requests); the GPU count stays as it is.
        w.cpu_computed[rid] = cpu
        if new_ids is not None:
            for g, ids in enumerate(new_ids):
                w.tables[rid][g].extend(ids)
    if offload is not None:
        offload.before_forward(sched, out, w)
    for bid in out.new_block_ids_to_zero or ():
        if offload is not None and bid in offload.loading:
            raise Mismatch(f"zeroes block {bid} while load job {offload.loading[bid]} writes it")
        for s in range(w.block_size):
            w.shadow[(bid, s)] = ZERO
    if out.kv_cache_block_copies:
        raise Unsupported("copy-on-write copies (sub-block hits) are not modeled")

    spec = out.scheduled_spec_decode_tokens or {}
    bs = w.block_size
    rows = {}
    for rid, n in out.num_scheduled_tokens.items():
        c, cpu, plen = w.computed[rid], w.cpu_computed[rid], w.prefill_len[rid]
        toks = w.tokens[rid]
        m = len(spec.get(rid, ()))
        if cpu < c:
            raise Mismatch(f"{rid}: the CPU mirror {cpu} is below the GPU count {c}")
        if (min(cpu, plen) < plen) != (min(c, plen) < plen):
            raise Mismatch(
                f"{rid}: the CPU mirror {cpu} and the GPU count {c} classify the row differently"
                f" (prefill_len {plen})"
            )
        # Where the scheduler starts the row, drafts of unseen steps included.
        if cpu != c:
            if not cfg.async_sched:
                raise Mismatch(f"{rid}: the scheduler starts the row at {cpu}, the worker at {c}")
            w.bump("rows_behind_optimistic_start")
        if c + n - m > len(toks):
            raise Mismatch(
                f"{rid}: row starts at {c} with {n - m} real tokens, the worker has {len(toks)}"
            )
        if m and c + n - m < len(toks):
            raise Mismatch(f"{rid}: drafts scheduled behind {len(toks) - c - n + m} unread tokens")
        # Draft slots of a row that starts inside the prefill are placeholders the sampler
        # rejects (rejection_sampler.py gather_draft_sampled); a padded first decode row reads
        # the zeroed draft buffer there.
        forced = bool(m) and c < plen
        drafts = w.drafts[rid][:m]
        if m and not cfg.async_sched and not forced and list(spec[rid]) != drafts:
            raise Mismatch(f"{rid}: scheduled drafts {spec[rid]} differ from {drafts}")
        if forced:
            w.bump("forced_rejects", m)
        rows[rid] = (c, n, m, toks[: c + n - m] + drafts, forced)

    # Every row writes its KV before any row reads (one batched forward).
    for rid, (c, n, m, seq, _) in rows.items():
        for p in range(c, c + n):
            for g in range(len(w.windows)):
                table = w.tables[rid][g]
                if p // bs >= len(table):
                    raise Mismatch(f"{rid}: group {g} writes position {p} past its {len(table)} blocks")
                bid = table[p // bs]
                if bid == NULL_BLOCK_ID:
                    raise Mismatch(f"{rid}: group {g} writes position {p} into the null block")
                if not held(sched, bid):
                    raise Mismatch(f"{rid}: group {g} writes position {p} into free block {bid}")
                if offload is not None and bid in offload.loading:
                    raise Mismatch(f"{rid}: group {g} writes position {p} into block {bid}, which a load writes")
                w.shadow[(bid, p % bs)] = (g, identity(seq, p))
        w.bump("written_slots", n)
        if m:
            w.bump("draft_rows", m)

    # Attention: the union of every query position's read range.
    for rid, (c, n, _m, seq, _) in rows.items():
        last = c + n - 1
        for g, win in enumerate(w.windows):
            first = 0 if win is None else max(0, c - win + 1)
            table = w.tables[rid][g]
            for q in range(first, last + 1):
                bid = table[q // bs]
                where = f"{rid}: group {g} reads position {q} (block {bid}, row {c}..{last})"
                if bid == NULL_BLOCK_ID:
                    raise Mismatch(f"{where} from the null block")
                if not held(sched, bid):
                    raise Mismatch(f"{where} from a free block")
                got = w.shadow.get((bid, q % bs))
                if got != (g, identity(seq, q)):
                    who = (
                        "zeroed" if got == ZERO else "unwritten" if got is None
                        else "a load in flight" if got[0] == "loading" else "other KV"
                    )
                    raise Mismatch(f"{where} holding {who}")
            w.bump("checked_reads", last - first + 1)

    if offload is not None:
        offload.after_forward(sched, out, w)

    # Sampling, then the GPU-side update of the computed count (post_update).
    sampled = {}
    for rid, (c, n, m, seq, forced) in rows.items():
        toks = w.tokens[rid]
        if c + n - m < len(toks):
            sampled[rid] = []  # A partial prefill chunk samples nothing.
            w.computed[rid] = c + n
            continue
        drafts = seq[c + n - m :]
        accepted = 0
        while not forced and accepted < m and rng.random() < cfg.accept_p:
            accepted += 1
        bonus = rng.randint(1, cfg.vocab)
        if accepted < m and not forced and cfg.vocab > 1:
            # The recovered token is never the rejected draft (rejection_sampler_utils.py).
            while bonus == drafts[accepted]:
                bonus = rng.randint(1, cfg.vocab)
        sampled[rid] = drafts[:accepted] + [bonus]
        rejected = 0 if mutate == "worker_no_rollback" else m - accepted
        w.computed[rid] = c + n - rejected
        w.tokens[rid] = toks[: c + n - m] + sampled[rid]
        if m - accepted:
            w.bump("rejected_drafts", m - accepted)
        w.drafts[rid] = ngram_propose(w.tokens[rid], cfg.spec_k, cfg.spec_k) if cfg.spec_k else []
    return sampled


def run(seed: int, steps: int, cfg: Config, mutate: str | None = None) -> dict:
    rng = random.Random(seed)
    init_none_hash(sha256)
    sched = make_scheduler(cfg)
    if mutate is not None:
        apply_mutation(sched, mutate)
    hasher = get_request_block_hasher(cfg.block_size, sha256)
    w = Worker(block_size=cfg.block_size, windows=[None] + ([cfg.window] if cfg.window else []))
    offload = (
        Offload(
            sched, cfg.lag, random.Random(seed + 1), mutate=mutate, fail=cfg.fail,
            reject=cfg.reject, fatal=cfg.fatal,
        )
        if cfg.offload
        else None
    )
    if offload is not None:
        w.stats["evicted_under_load"] = 0
    finished_prompts: list[list[int]] = []
    bases = [[rng.randint(1, cfg.vocab) for _ in range(cfg.max_prompt)] for _ in range(3)]
    next_id = 0
    made: dict[str, Request] = {}
    log: list = []

    def new_request() -> Request:
        nonlocal next_id
        if finished_prompts and rng.random() < cfg.multi_turn_p:
            prev = rng.choice(finished_prompts)
            prompt = prev + [rng.randint(1, cfg.vocab) for _ in range(rng.randint(1, 6))]
        else:
            prompt = rng.choice(bases)[: rng.randint(1, cfg.max_prompt)]
            prompt += [rng.randint(1, cfg.vocab) for _ in range(rng.randint(0, 3))]
        prompt = prompt[: 3 * cfg.max_prompt]
        sp = SamplingParams(ignore_eos=True, max_tokens=rng.randint(1, cfg.max_tokens))
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        rid = f"r{next_id}"
        next_id += 1
        made[rid] = Request(
            request_id=rid,
            prompt_token_ids=prompt,
            sampling_params=sp,
            pooling_params=None,
            block_hasher=hasher,
        )
        return made[rid]

    pending: list = []
    waited: dict[str, int] = {}

    def maybe_abort() -> None:
        if rng.random() < cfg.abort_p and sched.running:
            victim = rng.choice(sched.running)
            sched.finish_requests(victim.request_id, RequestStatus.FINISHED_ABORTED)
            made.pop(victim.request_id, None)
            w.bump("aborts")
    for step in range(steps):
        while len(sched.waiting) + len(sched.running) < cfg.max_num_seqs + 2:
            sched.add_request(new_request())
        out = sched.schedule()
        log.append(
            {
                "step": step,
                "scheduled": dict(out.num_scheduled_tokens),
                "spec": {r: len(v) for r, v in (out.scheduled_spec_decode_tokens or {}).items()},
                "new": [(r.req_id, r.num_computed_tokens) for r in out.scheduled_new_reqs],
                "worker_computed": dict(w.computed),
            }
        )
        try:
            sampled = apply_output(sched, w, out, rng, cfg, mutate, offload)
        except Mismatch as e:
            return {"seed": seed, "step": step, "error": str(e), "stats": w.stats, "log": log[-6:]}
        except Unsupported as e:
            w.bump("stopped_unsupported")
            return {"seed": seed, "step": step, "error": None, "unsupported": str(e), "stats": w.stats}
        except Crash as e:
            w.bump(e.stat)
            return {"seed": seed, "step": step, "error": None, "crash": str(e), "stats": w.stats}
        req_ids = list(out.num_scheduled_tokens)
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[sampled[r] for r in req_ids],
            kv_connector_output=offload.take_output() if offload is not None else None,
        )
        if cfg.async_sched:
            # The engine keeps `depth` steps in its batch queue (step_with_batch_queue).
            # It processes the oldest output only once the queue is full.
            # The GPU still runs the steps in order, as this loop does.
            pending.append((out, mro))
            engine_out = {}
            if len(pending) >= cfg.depth:
                # Aborts that arrived during the step are handled first.
                maybe_abort()
                engine_out = sched.update_from_output(*pending.pop(0))
        else:
            engine_out = sched.update_from_output(out, mro)
            if cfg.spec_k:
                # The drafter's proposals go to the scheduler, which schedules them next step.
                ids = [r.request_id for r in sched.running if w.drafts.get(r.request_id)]
                if ids:
                    sched.update_draft_token_ids(DraftTokenIds(ids, [w.drafts[r] for r in ids]))
        for eco in engine_out.values():
            for o in eco.outputs:
                if o.finished and o.request_id in made:
                    w.bump("finished")
                    finished_prompts.append(list(made.pop(o.request_id).all_token_ids))
        if not cfg.async_sched:
            maybe_abort()
        if offload is not None:
            try:
                check_waiting(sched, offload, waited, cfg.depth + 3)
            except Mismatch as e:
                return {"seed": seed, "step": step, "error": str(e), "stats": w.stats, "log": log[-6:]}
        if rng.random() < cfg.reset_p:
            # Fatal runs read these private fields directly, so a vLLM rename fails loudly.
            fatal = offload is not None and offload.fatal
            unprocessed = set(offload.cs._job_statuses) if fatal else set()
            threshold = offload.cs._stale_job_threshold if fatal else None
            try:
                # The engine's clearing pause also resets the connector (_reset_caches).
                if sched.reset_prefix_cache(
                    reset_running_requests=True, reset_connector=offload is not None
                ):
                    w.bump("cache_resets")
            except RuntimeError as e:
                # A block still held for the connector makes the reset raise
                # after it preempted the running requests (vllm#60552).
                if offload is None or "Failed to reset KV cache" not in str(e):
                    raise
                w.bump("reset_refused")
            if fatal and offload.cs._stale_job_threshold != threshold:
                offload.on_connector_reset(unprocessed, w)
        if len(finished_prompts) > 30:
            del finished_prompts[:-30]
    return {"seed": seed, "error": None, "stats": w.stats}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--block-size", type=int, default=4)
    ap.add_argument("--num-blocks", type=int, default=40)
    ap.add_argument("--window", type=int, default=0, help="add a sliding-window group")
    ap.add_argument("--spec-k", type=int, default=2)
    ap.add_argument("--accept-p", type=float, default=0.5)
    ap.add_argument("--sync", action="store_true", help="use the synchronous Scheduler")
    ap.add_argument("--depth", type=int, default=2, help="async_scheduling_depth")
    ap.add_argument("--max-seqs", type=int, default=4)
    ap.add_argument("--max-batched", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--max-prompt", type=int, default=40)
    ap.add_argument("--offload", action="store_true", help="add an OffloadingConnector")
    ap.add_argument("--cpu-bytes", type=int, default=64 * 4096)
    ap.add_argument("--lag", type=int, default=0, help="steps a transfer may take")
    ap.add_argument("--sync-load-bytes", type=int, default=0, help="sync_load_budget_bytes")
    ap.add_argument("--fail-rate", type=float, default=0.0, help="chance an async transfer fails")
    ap.add_argument("--blocks-per-chunk", type=int, default=1, help="GPU blocks per CPU chunk")
    ap.add_argument(
        "--store-trigger", choices=["on_compute", "on_preemption"], default="on_compute",
        help="the offload extra config store_trigger",
    )
    ap.add_argument("--reject-rate", type=float, default=0.0, help="chance the worker refuses a load")
    ap.add_argument("--fatal-rate", type=float, default=0.0, help="chance a transfer fails fatally")
    ap.add_argument("--mutate", choices=MUTATIONS, default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.seeds < 1 or args.steps < 1:
        ap.error("--seeds and --steps must be at least 1")
    if args.lag < 0 or args.sync_load_bytes < 0:
        ap.error("--lag and --sync-load-bytes must not be negative")
    if args.mutate == "ignore_flush" and not args.offload:
        ap.error("--mutate ignore_flush needs --offload")
    if not 0 <= args.fail_rate < 1 or (args.fail_rate and not args.offload):
        ap.error("--fail-rate must be in [0, 1) and needs --offload")
    if args.blocks_per_chunk < 1:
        ap.error("--blocks-per-chunk must be at least 1")
    for flag, rate in (("--reject-rate", args.reject_rate), ("--fatal-rate", args.fatal_rate)):
        if not 0 <= rate < 1 or (rate and not args.offload):
            ap.error(f"{flag} must be in [0, 1) and needs --offload")
    if args.mutate == "ack_early" and (
        not args.offload or args.fail_rate or args.reject_rate or args.fatal_rate or not args.lag
    ):
        ap.error("--mutate ack_early needs --offload and --lag, and no --fail-rate, --reject-rate or --fatal-rate")
    if args.mutate == "hide_failed_loads" and not args.fail_rate:
        ap.error("--mutate hide_failed_loads needs --fail-rate")
    if args.store_trigger == "on_preemption":
        if not args.offload:
            ap.error("--store-trigger on_preemption needs --offload")
        if not supports_on_preemption():
            ap.error("this vLLM's offload worker has no on_preemption store trigger")
    if args.mutate == "preempt_store_unfenced" and args.store_trigger != "on_preemption":
        ap.error("--mutate preempt_store_unfenced needs --store-trigger on_preemption")
    if args.mutate == "drop_rejected_load" and not args.reject_rate:
        ap.error("--mutate drop_rejected_load needs --reject-rate")
    if args.mutate == "release_fatal_store" and not args.fatal_rate:
        ap.error("--mutate release_fatal_store needs --fatal-rate")
    if args.reject_rate or args.fatal_rate:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading import common, worker

        # Rejected loads and fatal transfers reach the scheduler only since vLLM handles them.
        if args.reject_rate and "_rejected_loads" not in open(worker.__file__).read():
            ap.error("--reject-rate needs a vLLM whose offload worker reports rejected loads")
        if args.fatal_rate and "fatal_jobs" not in common.OffloadingWorkerMetadata.__dataclass_fields__:
            ap.error("--fatal-rate needs a vLLM whose offload worker reports fatal jobs")
    cfg = Config(
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        window=args.window,
        spec_k=args.spec_k,
        accept_p=args.accept_p,
        async_sched=not args.sync,
        depth=args.depth,
        max_num_seqs=args.max_seqs,
        max_batched_tokens=args.max_batched,
        max_tokens=args.max_tokens,
        max_prompt=args.max_prompt,
        offload=args.offload,
        cpu_bytes=args.cpu_bytes,
        lag=args.lag,
        sync_load_bytes=args.sync_load_bytes,
        fail=args.fail_rate,
        blocks_per_chunk=args.blocks_per_chunk,
        store_trigger=args.store_trigger,
        reject=args.reject_rate,
        fatal=args.fatal_rate,
    )
    results = [run(s, args.steps, cfg, args.mutate) for s in range(args.seeds)]
    bad = [r for r in results if r["error"]]
    totals: dict = {}
    for r in results:
        for k, v in r["stats"].items():
            totals[k] = totals.get(k, 0) + v
    print(f"{len(results)} seeds, {len(bad)} mismatches, totals {totals}")
    for r in bad[:5]:
        print(f"seed {r['seed']} step {r['step']}: {r['error']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"config": vars(args), "results": results}, f, indent=1, default=str)
    errors = [f"seed {r['seed']} step {r['step']}: {r['error']}" for r in bad]
    summary = {
        "seeds": len(results), "mismatches": len(bad), "crashes": sum("crash" in r for r in results),
        "evicted_under_load": totals.get("evicted_under_load"), "totals": totals,
    }
    print(json.dumps({**summary, "errors": errors}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
