"""A one-token prompt next to a running request, on a hybrid model with speculative decoding.

While another request decodes, the scheduler pads a new one-token prompt to 1 + K with placeholder drafts.
A Mamba or GDN layer runs that row as a first prefill chunk and keeps the state after the placeholders.
The sampler rejects the placeholders, so the next step starts from a state that also saw K placeholder tokens.

For each one-token prompt B this script compares B's greedy output in two runs on the same engine:
alone, where nothing is padded, and joining a running request A, where B is padded.
It prints one JSON line per prompt and a SUMMARY line.
"""

import argparse
import json
import sys

import torch
import vllm
from vllm import EngineArgs, LLMEngine, SamplingParams

LONG = "Write a long story about a lighthouse keeper who finds a message in a bottle. " * 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--no-mm", action="store_true", help="disable image and video inputs (Qwen3.5)")
    args = ap.parse_args()

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=args.model,
            revision=args.revision,
            seed=0,
            max_model_len=2048,
            gpu_memory_utilization=0.6,
            max_num_seqs=8,
            **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if args.no_mm else {}),
            speculative_config={
                "method": "ngram_gpu",
                "num_speculative_tokens": args.k,
                "prompt_lookup_max": args.k,
                "prompt_lookup_min": 1,
            },
        )
    )
    core = engine.engine_core.engine_core
    sched = core.scheduler
    padded: list = []
    orig_schedule = sched.schedule

    def schedule(*a, **kw):
        out = orig_schedule(*a, **kw)
        spec = out.scheduled_spec_decode_tokens or {}
        for nr in out.scheduled_new_reqs:
            if nr.num_computed_tokens == 0 and spec.get(nr.req_id):
                padded.append((nr.req_id, out.num_scheduled_tokens[nr.req_id], list(spec[nr.req_id])))
        return out

    sched.schedule = schedule

    tok = engine.get_tokenizer()
    a_ids = tok(LONG)["input_ids"]
    words = ["Hello", "The", "Once", "In", "A", "def", "1", "Why"]
    singles = [tok(w, add_special_tokens=False)["input_ids"][0] for w in words]
    if tok.bos_token_id is not None:
        singles.insert(0, tok.bos_token_id)
    greedy = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    run_id = 0

    def run(with_a: bool, b_tok: int) -> tuple[list[int], int]:
        nonlocal run_id
        run_id += 1
        b_id = f"b{run_id}"
        before = len(padded)
        if with_a:
            a_params = SamplingParams(temperature=0.0, max_tokens=96, ignore_eos=True)
            engine.add_request(f"a{run_id}", {"prompt_token_ids": a_ids}, a_params)
            # Let A finish its prefill and start decoding before B arrives.
            for _ in range(4):
                engine.step()
        engine.add_request(b_id, {"prompt_token_ids": [b_tok]}, greedy)
        b_out = None
        while engine.has_unfinished_requests():
            for o in engine.step():
                if o.request_id == b_id and o.finished:
                    b_out = list(o.outputs[0].token_ids)
        return b_out, len(padded) - before

    rows = []
    for b_tok in singles:
        alone, pad_alone = run(False, b_tok)
        joined, pad_joined = run(True, b_tok)
        first_diff = next((i for i, (x, y) in enumerate(zip(alone or [], joined or [], strict=False)) if x != y), None)
        row = {
            "b_token": b_tok,
            "padded_when_alone": pad_alone,
            "padded_when_joining": pad_joined,
            "identical": alone == joined,
            "first_diff": first_diff,
            "alone": tok.decode(alone),
            "joined": tok.decode(joined),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {
        "model": args.model,
        "revision": args.revision,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "prompts": len(rows),
        "padded_joins": sum(r["padded_when_joining"] > 0 for r in rows),
        "identical": sum(r["identical"] for r in rows),
        "padded_and_different": sum(r["padded_when_joining"] > 0 and not r["identical"] for r in rows),
        "padded_sample": padded[:2],
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
