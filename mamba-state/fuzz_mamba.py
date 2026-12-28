"""Shadow-state fuzzer for vLLM's Mamba prefix cache in a hybrid model.

The real Scheduler runs on CPU with one full-attention group and one Mamba group.
A fake worker applies each SchedulerOutput the way the V2 GPU model runner does.
It updates the block tables, applies copy-on-write copies, runs the align
pre-copy, and exports prefill checkpoints.
Then it writes the forward's final state into the running block.
A shadow records, for every physical Mamba block, which token prefix its state
summarizes.
Before every simulated forward, the state the kernel reads must summarize
exactly the tokens this request has computed.
A forward must also never write a block the scheduler does not hold.

Run from a vLLM checkout with PYTHONPATH pointing at it.
"""

import argparse
import json
import random
import sys
from dataclasses import dataclass, field

import torch
from tests.v1.core.utils import EOS_TOKEN_ID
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
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheStage,
    MambaSpec,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

GARBAGE = ("garbage",)
NULL_BLOCK_ID = 0


class Mismatch(Exception):
    pass


@dataclass
class Config:
    block_size: int = 4  # Mamba block size, also the attention block size.
    hash_block_size: int = 4  # Smaller than block_size enables sub-block hits.
    num_blocks: int = 48
    max_num_seqs: int = 4
    max_batched_tokens: int = 16
    retention: int | None = 0  # prefix_cache_retention_interval
    checkpoint_align: int | None = None  # prefill_checkpoint_alignment; None disables
    vocab: int = 3
    max_prompt: int = 40
    max_tokens: int = 12
    abort_p: float = 0.02
    multi_turn_p: float = 0.4
    spec_k: int = 0  # num_speculative_tokens
    offload: bool = False  # OffloadingConnector with a CPU tier
    drain_first: bool = False  # submit stores before zeroing, as vllm#59410 proposes
    cpu_bytes: int = 64 * 4096
    async_sched: bool = False  # AsyncScheduler: output k is processed after scheduling k+1
    depth: int = 2  # async_scheduling_depth: steps in flight, the running one included
    reset_p: float = 0.01  # chance per step of reset_prefix_cache(reset_running_requests=True)


@dataclass
class Worker:
    """What the GPU model runner keeps per request, plus the shadow."""

    mamba_group: int
    block_size: int
    async_sched: bool = False
    tables: dict = field(default_factory=dict)  # req_id -> list[int] (Mamba group)
    state_idx: dict = field(default_factory=dict)  # req_id -> running column
    acc: dict = field(default_factory=dict)  # req_id -> num_accepted_tokens
    seq: dict = field(default_factory=dict)  # req_id -> tokens the worker has, inputs included
    gpu_comp: dict = field(default_factory=dict)  # req_id -> GPU num_computed_tokens
    drafts: dict = field(default_factory=dict)  # req_id -> the drafter's draft buffer
    prefill_len: dict = field(default_factory=dict)  # req_id -> prefill_len
    ssm: dict = field(default_factory=dict)  # block_id -> token prefix
    conv: dict = field(default_factory=dict)  # block_id -> (tokens, base)
    stats: dict = field(default_factory=dict)

    def bump(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


def make_scheduler(cfg: Config) -> Scheduler:
    # The scheduler never touches a device.
    # Skip the platform's config checks, which require a GPU or triton-cpu.
    from vllm.platforms import current_platform

    current_platform.check_and_update_config = lambda _config: None
    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float16", seed=42, skip_tokenizer_init=True
    )
    cache_config = CacheConfig(
        block_size=cfg.block_size,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=cfg.retention,
        # The engine hashes every prefix_match_unit tokens when it is below the block size.
        prefix_match_unit=(
            cfg.hash_block_size if cfg.hash_block_size != cfg.block_size else None
        ),
    )
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=cfg.max_num_seqs,
            max_num_batched_tokens=cfg.max_batched_tokens,
            max_model_len=1024,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
        ),
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=(
            KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "cpu_bytes_to_use": cfg.cpu_bytes,
                    "offload_prompt_only": False,
                },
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
    from tests.v1.core.utils import new_kv_cache_group

    kv_cache_config = KVCacheConfig(
        num_blocks=cfg.num_blocks,
        kv_cache_tensors=[],
        # The engine copies this from CacheConfig; tests must set it here.
        prefix_cache_retention_interval=cfg.retention,
        kv_cache_groups=[
            new_kv_cache_group(
                ["fa"],
                AttentionSpec(
                    block_size=cfg.block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=cfg.block_size,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(
                    enable_prefix_caching=True,
                    num_speculative_blocks=cfg.spec_k,
                    # Real layers pass both values from one alignment.
                    num_prefill_checkpoint_blocks=int(cfg.checkpoint_align is not None),
                    prefill_checkpoint_alignment=cfg.checkpoint_align,
                ),
            ),
        ],
    )
    if hasattr(kv_cache_config, "global_kv_cache_groups"):
        # Since vllm#71176 planning sets these; on older commits the config derives them.
        groups = kv_cache_config.kv_cache_groups
        kv_cache_config.global_kv_cache_groups = tuple(groups)
        kv_cache_config.pipeline_stages = (
            KVCacheStage(
                bytes_per_block=sum(g.page_size_bytes for g in groups),
                layers=frozenset(name for g in groups for name in g.layer_names),
            ),
        )
        kv_cache_config.needs_kv_cache_zeroing = True
    # Resolve the block sizes and hit alignment the way EngineCore does,
    # so the scheduler, the request hasher and the connector agree.
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    assert (sched_bs, hash_bs) == (cfg.block_size, cfg.hash_block_size), (
        sched_bs,
        hash_bs,
    )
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


def held(sched: Scheduler, block_id: int) -> bool:
    return sched.kv_cache_manager.block_pool.blocks[block_id].ref_cnt > 0


def conv_at(entry, bias: int):
    """The conv state a kernel reads at `bias` positions past the entry's base."""
    seq, base = entry
    if seq == GARBAGE or base + bias > len(seq):
        return GARBAGE
    return seq[: base + bias]


def check_write(
    sched: Scheduler, rid: str, what: str, bid: int, step_retained: frozenset = frozenset()
) -> None:
    if bid == NULL_BLOCK_ID:
        raise Mismatch(f"{rid}: {what} writes the null block")
    # Without deferred frees, the scheduler returns this step's checkpoint and
    # copy-on-write blocks to the pool at the end of schedule().
    # Nothing can allocate them before this step runs, so writing them is safe.
    if bid not in step_retained and not held(sched, bid):
        raise Mismatch(f"{rid}: {what} writes block {bid}, which is free")


def worker_drafts(w: Worker, rid: str, m: int) -> list[int]:
    """The draft tokens a verify row feeds: the worker's own buffer, zeros where it is empty."""
    return (w.drafts.get(rid, []) + [0] * m)[:m]


def apply_output(
    sched: Scheduler,
    w: Worker,
    out,
    mutate: str | None = None,
    conn: "OffloadSim | None" = None,
) -> dict:
    """Mirror the V2 model runner's pre-forward work and forward for one step.

    Temporal (SSM) state and conv state follow different column rules under
    speculative decoding, so the shadow tracks both.
    `w.ssm[block]` is the token prefix the temporal state summarizes.
    `w.conv[block]` is `(tokens, base)`: a kernel reading with accepted-token
    bias `b` gets the conv window of the first `base + b` tokens.
    Returns each scheduled request's computed tokens before the step.
    """
    g = w.mamba_group
    B = w.block_size
    for rid in set(out.finished_req_ids) | set(out.preempted_req_ids or ()):
        w.tables.pop(rid, None)
        w.state_idx.pop(rid, None)
        w.acc.pop(rid, None)
        w.seq.pop(rid, None)
        w.gpu_comp.pop(rid, None)
        w.drafts.pop(rid, None)
        w.prefill_len.pop(rid, None)
    if out.preempted_req_ids:
        w.stats["preempted"] = w.stats.get("preempted", 0) + len(out.preempted_req_ids)

    computed: dict[str, int] = {}
    for nr in out.scheduled_new_reqs:
        w.tables[nr.req_id] = list(nr.block_ids[g])
        # A new or resumed request brings the tokens the scheduler has committed.
        w.seq[nr.req_id] = list(nr.prefill_token_ids)
        # add_request seeds the running column from the resumed position.
        w.state_idx[nr.req_id] = (nr.num_computed_tokens - 1) // B
        w.acc[nr.req_id] = 1
        w.gpu_comp[nr.req_id] = nr.num_computed_tokens
        w.prefill_len[nr.req_id] = len(nr.prefill_token_ids)
        # The draft buffer of a new request starts zeroed (states.py add_request).
        w.drafts[nr.req_id] = []
        if nr.num_computed_tokens:
            w.bump("resumed_or_hit")
            w.stats["hit_tokens"] = w.stats.get("hit_tokens", 0) + nr.num_computed_tokens
        computed[nr.req_id] = nr.num_computed_tokens
    cr = out.scheduled_cached_reqs
    for rid, n_comp, new_ids in zip(
        cr.req_ids, cr.num_computed_tokens, cr.new_block_ids, strict=True
    ):
        if new_ids is not None:
            w.tables[rid].extend(new_ids[g])
        # Kernels use the GPU count, corrected by rejected drafts as soon as the
        # worker samples; n_comp is the scheduler's optimistic CPU mirror.
        c_gpu = w.gpu_comp[rid]
        if n_comp < c_gpu or (n_comp != c_gpu and not w.async_sched):
            raise Mismatch(f"{rid}: the scheduler starts the row at {n_comp}, the worker at {c_gpu}")
        plen = w.prefill_len[rid]
        if (min(n_comp, plen) < plen) != (c_gpu < plen):
            raise Mismatch(
                f"{rid}: the CPU mirror {n_comp} and the GPU count {c_gpu} classify the row differently"
            )
        if n_comp != c_gpu:
            w.bump("rows_behind_optimistic_start")
        computed[rid] = c_gpu

    if conn is not None and conn.drain_first:
        # The order proposed in vllm#59410: deferred and flushed stores read
        # their pages before this step zeroes or copies any block.
        conn.submit_stores(out, w)
    for bid in out.new_block_ids_to_zero or ():
        w.ssm[bid] = ()
        w.conv[bid] = ((), 0)
    copies = out.kv_cache_block_copies or []
    snap = {
        c.src_block_id: (
            w.ssm.get(c.src_block_id, GARBAGE),
            w.conv.get(c.src_block_id, (GARBAGE, 0)),
        )
        for c in copies
    }
    for c in copies:
        w.ssm[c.dst_block_id], w.conv[c.dst_block_id] = snap[c.src_block_id]
        w.bump("cow_copies")

    def col(rid: str, i: int) -> int:
        table = w.tables[rid]
        if i >= len(table):
            raise Mismatch(f"{rid}: column {i} is past the table length {len(table)}")
        return table[i]

    # Align pre-copy: every request's source is read before any write.
    moves = []
    for rid, n in out.num_scheduled_tokens.items():
        src = w.state_idx[rid]
        dst = (computed[rid] + n - 1) // B
        bias = w.acc[rid] - 1
        if src >= 0 and src != dst:
            moves.append(
                (
                    col(rid, dst),
                    w.ssm.get(col(rid, src + bias), GARBAGE),
                    shift(w.conv.get(col(rid, src), (GARBAGE, 0)), bias),
                )
            )
            w.acc[rid] = 1
        w.state_idx[rid] = dst
    for dst_bid, ssm, conv in moves:
        if mutate == "skip_precopy":
            continue
        w.ssm[dst_bid] = ssm
        w.conv[dst_bid] = conv
        w.bump("precopies")
    if conn is not None and not conn.drain_first:
        # On main, the connector's pre_forward runs after block zeroing,
        # copy-on-write and the Mamba pre-copy (vllm#59409).
        conn.submit_stores(out, w)

    ckpts = (out.mamba_prefill_checkpoints or {}).get(g, {})
    retained = frozenset(
        [b for _, b in ckpts.values()] + [c.dst_block_id for c in copies]
    )
    spec = out.scheduled_spec_decode_tokens or {}
    writes = []
    for rid, n in out.num_scheduled_tokens.items():
        c = computed[rid]
        d = w.state_idx[rid]
        bias = w.acc[rid] - 1
        drafts = worker_drafts(w, rid, len(spec.get(rid, ())))
        if drafts and not w.async_sched and any(
            t != -1 and t != d for t, d in zip(spec[rid], drafts, strict=True)
        ):
            raise Mismatch(f"{rid}: scheduled drafts {spec[rid]} differ from the drafter's {drafts}")
        if c + n - len(drafts) > len(w.seq[rid]) or (drafts and c + n - len(drafts) != len(w.seq[rid])):
            raise Mismatch(
                f"{rid}: row {c}+{n} with {len(drafts)} drafts, the worker has {len(w.seq[rid])} tokens"
            )
        seq = tuple(w.seq[rid]) + tuple(drafts)
        if c > 0:
            want = seq[:c]
            got = w.ssm.get(col(rid, d + bias), GARBAGE)
            if got != want:
                raise Mismatch(
                    f"{rid}: forward at {c}+{n} reads temporal state from block "
                    f"{col(rid, d + bias)} holding {describe(got, seq)}, "
                    f"expected the state after {c} tokens"
                )
            got = conv_at(w.conv.get(col(rid, d), (GARBAGE, 0)), bias)
            if got != want:
                raise Mismatch(
                    f"{rid}: forward at {c}+{n} reads conv state from block "
                    f"{col(rid, d)} holding {describe(got, seq)}, "
                    f"expected the state after {c} tokens"
                )
            w.bump("checked_reads")
        # A row still inside the prefill runs the prefill kernels unless it has prior
        # state and only one real token (mamba_attn.py: prefill_to_decode and
        # padded_prompt_tail_rows).
        # The prefill kernels write only the final state, drafts included.
        prefill_path = c < w.prefill_len[rid] and not (c > 0 and n - len(drafts) == 1)
        if drafts and prefill_path:
            w.bump("padded_prefill_rows")
        if drafts and not prefill_path:
            # A verify row writes the state after each of its tokens to
            # consecutive columns, and one conv window that covers them all.
            for j in range(n):
                check_write(sched, rid, f"verify slot {j}", col(rid, d + j))
                writes.append(("ssm", col(rid, d + j), seq[: c + 1 + j]))
            writes.append(("conv", col(rid, d), (seq[: c + n], c + 1)))
            w.bump("verify_rows")
        else:
            check_write(sched, rid, f"forward at {c}+{n}", col(rid, d))
            writes.append(("ssm", col(rid, d), seq[: c + n]))
            writes.append(("conv", col(rid, d), (seq[: c + n], c + n)))
        if rid in ckpts:
            off, ckpt_bid = ckpts[rid]
            check_write(sched, rid, "prefill checkpoint", ckpt_bid, retained)
            writes.append(("ssm", ckpt_bid, seq[: c + off]))
            writes.append(("conv", ckpt_bid, (seq[: c + off], c + off)))
            w.bump("checkpoints")
    for kind, bid, content in writes:
        getattr(w, kind)[bid] = content
    return computed


def postprocess(
    sched: Scheduler,
    w: Worker,
    out,
    computed: dict,
    num_sampled: dict,
    mutate: str | None = None,
) -> None:
    """Mirror the align postprocess that saves a crossed block-end state."""
    B = w.block_size
    spec = out.scheduled_spec_decode_tokens or {}
    moves = []
    for rid, n in out.num_scheduled_tokens.items():
        c = computed[rid]
        drafts = spec.get(rid, ())
        sampled = num_sampled[rid]
        new_comp = c + n - (len(drafts) - max(sampled - 1, 0)) if drafts else c + n
        acc = max(sampled, 1)
        w.acc[rid] = acc
        running = new_comp - acc + 1
        aligned = new_comp // B * B
        if aligned < running:
            continue
        bias = aligned - running
        d = w.state_idx[rid]
        dst = aligned // B - 1
        if d == dst:
            w.acc[rid] = 1
            if bias == 0:
                continue
        table = w.tables[rid]
        check_write(sched, rid, "postprocess", table[dst])
        moves.append(
            (
                table[dst],
                w.ssm.get(table[d + bias], GARBAGE),
                shift(w.conv.get(table[d], (GARBAGE, 0)), bias),
            )
        )
    for bid, ssm, conv in moves:
        if mutate == "skip_postprocess":
            continue
        w.ssm[bid] = ssm
        w.conv[bid] = conv
        w.bump("postprocess_copies")


def shift(entry, bias: int):
    seq, base = entry
    return (seq, base + bias)


class OffloadSim:
    """The worker side of vLLM's OffloadingConnector, applied to the shadow.

    The scheduler side is the real connector with the real CPU manager.
    A store copies the shadow of its source blocks into CPU chunks when it is
    submitted, at the start of the step after the one that queued it.
    An async load copies CPU chunks into its destination blocks after the
    forward.
    Both complete in the step they are submitted, which hides races between a
    transfer and later writes but keeps what each transfer carries.
    """

    def __init__(self, sched: Scheduler, mamba_group: int, drain_first: bool = False):
        self.drain_first = drain_first
        cs = sched.connector.connector_scheduler
        self.group_ids = [gc.group_idx for gc in cs.config.kv_group_configs]
        self.mamba_group = mamba_group
        self.cpu: dict[int, tuple] = {}
        self.queued: list = []  # (job_id, src_spec, dst_spec) for the next step
        self.completed: dict[int, int] = {}
        self.finished_recving: set[str] = set()

    def pairs(self, gpu_spec, cpu_spec):
        """(gpu_block_id, cpu_chunk_id) pairs of the Mamba group.

        This follows `iter_pointer_groups` with one GPU block per chunk.
        """
        gpu = gpu_spec.block_ids.tolist()
        chunks = cpu_spec.block_ids.tolist()
        g_off = c_off = 0
        out = []
        for pos, size in enumerate(gpu_spec.group_sizes):
            if size == 0:
                continue
            if self.group_ids[pos] == self.mamba_group:
                out.extend(
                    zip(
                        gpu[g_off : g_off + size],
                        chunks[c_off : c_off + size],
                        strict=True,
                    )
                )
            g_off += size
            c_off += size
        assert c_off == len(chunks), (c_off, len(chunks))
        return out

    def submit_stores(self, out, w: Worker) -> None:
        meta = out.kv_connector_metadata
        flush = list(meta.jobs_to_flush or ()) if meta is not None else []
        for job_id in flush:
            entry = meta.store_jobs.pop(job_id, None)
            if entry is not None:
                self.queued.append((job_id, entry.src_spec, entry.dst_spec))
        for job_id, src, dst in self.queued:
            for bid, chunk in self.pairs(src, dst):
                self.cpu[chunk] = (
                    w.ssm.get(bid, GARBAGE) if bid != NULL_BLOCK_ID else GARBAGE,
                    w.conv.get(bid, (GARBAGE, 0)) if bid != NULL_BLOCK_ID else (GARBAGE, 0),
                )
                w.bump("offload_stored_states")
            self.completed[job_id] = 1
            w.bump("store_jobs")
        self.queued = []

    def after_forward(self, sched: Scheduler, out, w: Worker) -> None:
        meta = out.kv_connector_metadata
        if meta is None:
            return
        for job_id, job in meta.load_jobs.items():
            assert not job.sync, "sync loads are vllm#70632; leave them off"
            for bid, chunk in self.pairs(job.dst_spec, job.src_spec):
                if bid == NULL_BLOCK_ID:
                    continue
                check_write(sched, job.req_id, "offload load", bid)
                w.ssm[bid], w.conv[bid] = self.cpu.get(chunk, (GARBAGE, (GARBAGE, 0)))
                w.bump("offload_loaded_states")
            self.completed[job_id] = 1
            self.finished_recving.add(job.req_id)
            w.bump("load_jobs")
        self.queued.extend(
            (job_id, job.src_spec, job.dst_spec) for job_id, job in meta.store_jobs.items()
        )

    def take_output(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingWorkerMetadata,
        )
        from vllm.v1.outputs import KVConnectorOutput

        done, self.completed = self.completed, {}
        recv, self.finished_recving = self.finished_recving, set()
        return KVConnectorOutput(
            finished_recving=recv or None,
            kv_connector_worker_meta=OffloadingWorkerMetadata(completed_jobs=done),
        )


MUTATIONS = (
    "skip_precopy",
    "skip_postprocess",
    "revert_67717",
    "revert_70068",
    "ignore_in_flight",
)


def apply_mutation(sched: Scheduler, name: str) -> None:
    """Inject a known defect, to show the oracle catches it."""
    if name in ("skip_precopy", "skip_postprocess"):
        return  # Applied in the fake worker.
    if name == "ignore_in_flight":
        # Allocation frees skipped blocks on the processed-token basis.
        # Pretend no step is in flight, so it frees what a queued step still reads.
        mgr = sched.kv_cache_manager
        orig = mgr.allocate_slots

        def patched(request, *a, _orig=orig, **k):
            saved = request.num_in_flight_tokens
            request.num_in_flight_tokens = 0
            try:
                return _orig(request, *a, **k)
            finally:
                request.num_in_flight_tokens = saved

        mgr.allocate_slots = patched
        return
    if name == "revert_70068":
        # vLLM #70068 stopped holding a decode-resume block that a mid-block
        # prefill resume left with a state other than its block end.
        # Hide the mid-block record from that one check.
        for mgr in sched.kv_cache_manager.coordinator.single_type_managers:
            if not isinstance(mgr, MambaManager):
                continue
            orig = mgr._decode_resume_block_idx

            def patched(request_id, *a, _orig=orig, _mgr=mgr, **k):
                mids = _mgr._mid_block_states.pop(request_id, None)
                try:
                    return _orig(request_id, *a, **k)
                finally:
                    if mids is not None:
                        _mgr._mid_block_states[request_id] = mids

            mgr._decode_resume_block_idx = patched
        return
    if name == "revert_67717":
        # vLLM #67717 stopped caching the block a mid-block prefill resume ran past.
        # Undo its bookkeeping so that block is cached again.
        for mgr in sched.kv_cache_manager.coordinator.single_type_managers:
            if not isinstance(mgr, MambaManager):
                continue
            orig = mgr.prepare_prefill_checkpoint

            def patched(request, *a, _orig=orig, _mgr=mgr, **k):
                rid = request.request_id if request is not None else None
                before = _mgr.num_cached_block.get(rid)
                mids = set(_mgr._mid_block_states.get(rid, set()))
                res = _orig(request, *a, **k)
                if rid is not None:
                    if before is None:
                        _mgr.num_cached_block.pop(rid, None)
                    else:
                        _mgr.num_cached_block[rid] = before
                    if mids:
                        _mgr._mid_block_states[rid] = mids
                    else:
                        _mgr._mid_block_states.pop(rid, None)
                return res

            mgr.prepare_prefill_checkpoint = patched
        return
    raise ValueError(name)


def describe(got: tuple, toks: list[int]) -> str:
    if got == GARBAGE:
        return "never-written state"
    if got == ():
        return "a zeroed state"
    n = len(got)
    same = tuple(toks[:n]) == got
    return f"the state after {n} tokens of {'this' if same else 'another'} prefix"


def run(seed: int, steps: int, cfg: Config, mutate: str | None = None) -> dict:
    rng = random.Random(seed)
    init_none_hash(sha256)
    sched = make_scheduler(cfg)
    if mutate is not None:
        apply_mutation(sched, mutate)
    hasher = get_request_block_hasher(cfg.hash_block_size, sha256)
    w = Worker(mamba_group=1, block_size=cfg.block_size, async_sched=cfg.async_sched)
    conn = OffloadSim(sched, w.mamba_group, cfg.drain_first) if cfg.offload else None
    finished_prompts: list[list[int]] = []
    bases = [[rng.randint(1, cfg.vocab) for _ in range(cfg.max_prompt)] for _ in range(3)]
    next_id = 0
    log: list = []
    made: dict[str, Request] = {}

    def new_request() -> Request:
        nonlocal next_id
        if finished_prompts and rng.random() < cfg.multi_turn_p:
            prev = rng.choice(finished_prompts)
            prompt = prev + [rng.randint(1, cfg.vocab) for _ in range(rng.randint(1, 6))]
        else:
            base = rng.choice(bases)
            prompt = base[: rng.randint(1, cfg.max_prompt)]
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
    for step in range(steps):
        while len(sched.waiting) + len(sched.running) < cfg.max_num_seqs + 2:
            sched.add_request(new_request())
        out = sched.schedule()
        log.append(
            {
                "step": step,
                "spec": {r: list(v) for r, v in (out.scheduled_spec_decode_tokens or {}).items()},
                "scheduled": dict(out.num_scheduled_tokens),
                "new": [(r.req_id, r.num_computed_tokens) for r in out.scheduled_new_reqs],
                "copies": [tuple(c) for c in out.kv_cache_block_copies or []],
                "ckpts": {k: {r: (o, b) for r, (o, b) in v.items()} for k, v in (out.mamba_prefill_checkpoints or {}).items()},
            }
        )
        spec = out.scheduled_spec_decode_tokens or {}
        try:
            computed = apply_output(sched, w, out, mutate, conn)
            # The worker samples once a row reaches the end of the tokens it has.
            req_ids, sampled = [], []
            for rid, n in out.num_scheduled_tokens.items():
                req_ids.append(rid)
                c = computed[rid]
                drafts = worker_drafts(w, rid, len(spec.get(rid, ())))
                if c + n - len(drafts) < len(w.seq[rid]):
                    sampled.append([])  # A partial prefill chunk samples nothing.
                    w.gpu_comp[rid] = c + n
                    continue
                accepted = 0
                # Draft slots of a row that starts inside the prefill are placeholders
                # the sampler rejects (rejection_sampler.py gather_draft_sampled).
                if drafts and c >= w.prefill_len[rid]:
                    accepted = rng.randint(0, len(drafts))
                bonus = rng.randint(1, cfg.vocab)
                if accepted < len(drafts) and cfg.vocab > 1:
                    # The recovered token is never the rejected draft.
                    while bonus == drafts[accepted]:
                        bonus = rng.randint(1, cfg.vocab)
                sampled.append(drafts[:accepted] + [bonus])
                # post_update: the GPU count drops the rejected drafts at once.
                w.gpu_comp[rid] = c + n - (len(drafts) - accepted)
                if len(drafts) - accepted:
                    w.bump("rejected_drafts", len(drafts) - accepted)
            postprocess(
                sched,
                w,
                out,
                computed,
                {r: len(x) for r, x in zip(req_ids, sampled, strict=True)},
                mutate,
            )
            if conn is not None:
                conn.after_forward(sched, out, w)
        except Mismatch as e:
            return {"seed": seed, "step": step, "error": str(e), "stats": w.stats, "log": log[-8:]}
        for rid, toks in zip(req_ids, sampled, strict=True):
            w.seq[rid].extend(toks)
            if toks and cfg.spec_k:
                # The drafter proposes after every sampling row.
                w.drafts[rid] = [rng.randint(1, cfg.vocab) for _ in range(cfg.spec_k)]
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            kv_connector_output=conn.take_output() if conn is not None else None,
        )
        if cfg.async_sched:
            # Rows whose input token the scheduler has not seen yet.
            for rid in req_ids:
                req = sched.requests.get(rid)
                if req is not None and len(req.all_token_ids) + 1 < len(w.seq[rid]):
                    w.bump("rows_ahead_of_scheduler")
            # The engine schedules step k+1 before it processes step k's output.
            # The GPU still runs the steps in order, as this loop does.
            # With depth d, the oldest output is processed once d steps are queued.
            pending.append((out, mro))
            engine_out = sched.update_from_output(*pending.pop(0)) if len(pending) >= cfg.depth else {}
        else:
            engine_out = sched.update_from_output(out, mro)
        if cfg.spec_k and not cfg.async_sched:
            # The drafter's proposals reach the scheduler, which schedules them next step.
            # Under async scheduling they stay on the GPU and the scheduler sends placeholders.
            ids = [r.request_id for r in sched.running if w.drafts.get(r.request_id)]
            if ids:
                sched.update_draft_token_ids(DraftTokenIds(ids, [w.drafts[r] for r in ids]))
        for eco in engine_out.values():
            for o in eco.outputs:
                if o.finished and o.request_id in made:
                    w.bump("finished")
                    finished_prompts.append(list(made.pop(o.request_id).all_token_ids))
        if rng.random() < cfg.abort_p and sched.running:
            victim = rng.choice(sched.running)
            sched.finish_requests(victim.request_id, RequestStatus.FINISHED_ABORTED)
            made.pop(victim.request_id, None)
            w.bump("aborts")
        if rng.random() < cfg.reset_p:
            # RL weight updates drop every cached state and preempt all requests.
            try:
                if not sched.reset_prefix_cache(reset_running_requests=True):
                    raise AssertionError("reset failed")
                w.bump("cache_resets")
            except RuntimeError:
                # A block still held for the connector makes the reset raise
                # after it preempted the running requests (vllm#60552, #70210).
                # vllm#60573 proposes returning False; continue from that state.
                w.bump("reset_refused")
        if len(finished_prompts) > 30:
            del finished_prompts[:-30]
    return {"seed": seed, "error": None, "stats": w.stats}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--block-size", type=int, default=4)
    ap.add_argument("--hash-block-size", type=int, default=None)
    ap.add_argument("--num-blocks", type=int, default=48)
    ap.add_argument("--retention", type=int, default=0, help="-1 for dense")
    ap.add_argument(
        "--checkpoint-align", type=int, default=0, help="0 disables prefill checkpoints"
    )
    ap.add_argument("--max-seqs", type=int, default=4)
    ap.add_argument("--max-batched", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--max-prompt", type=int, default=40)
    ap.add_argument("--offload", action="store_true", help="add an OffloadingConnector")
    ap.add_argument(
        "--drain-first",
        action="store_true",
        help="model the worker order proposed in vllm#59410 to look past that defect",
    )
    ap.add_argument("--cpu-bytes", type=int, default=64 * 4096)
    ap.add_argument("--async", dest="async_sched", action="store_true")
    ap.add_argument("--depth", type=int, default=2, help="async_scheduling_depth")
    ap.add_argument("--spec-k", type=int, default=0, help="num_speculative_tokens")
    ap.add_argument("--mutate", choices=MUTATIONS, default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.seeds < 1 or args.steps < 1:
        ap.error("--seeds and --steps must be at least 1")
    cfg = Config(
        block_size=args.block_size,
        hash_block_size=args.hash_block_size or args.block_size,
        num_blocks=args.num_blocks,
        retention=None if args.retention < 0 else args.retention,
        checkpoint_align=args.checkpoint_align or None,
        spec_k=args.spec_k,
        async_sched=args.async_sched,
        depth=args.depth,
        offload=args.offload,
        cpu_bytes=args.cpu_bytes,
        drain_first=args.drain_first,
        max_num_seqs=args.max_seqs,
        max_batched_tokens=args.max_batched,
        max_tokens=args.max_tokens,
        max_prompt=args.max_prompt,
    )
    if cfg.block_size % cfg.hash_block_size:
        ap.error("--hash-block-size must divide --block-size")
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
    # The last line is machine-readable for the tests.
    errors = [f"seed {r['seed']} step {r['step']}: {r['error']}" for r in bad]
    summary = {"seeds": len(results), "mismatches": len(bad), "totals": totals}
    print(json.dumps({**summary, "errors": errors}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
