"""Record greedy top-5 logprobs of one-token prompts, run alone and joining a running decode.

Same engine setup as test_ngram_one_token_prompt_joining_a_running_decode.
Writes one JSON line per prompt so a logprob tolerance can be chosen offline.
"""

import json
import sys

from vllm import LLM, SamplingParams

PROMPTS = [9419, 785, 12522, 641, 32, 750, 16, 10234, 151643, 3838, 14374, 40]


def main(out_path: str) -> None:
    llm = LLM(
        "Qwen/Qwen3.5-0.8B",
        speculative_config={
            "method": "ngram_gpu",
            "num_speculative_tokens": 3,
            "prompt_lookup_max": 3,
            "prompt_lookup_min": 1,
        },
        max_num_seqs=4,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    engine = llm.llm_engine
    params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)
    n = 0

    def generate(tok: int, join_running: bool):
        nonlocal n
        n += 1
        one = f"one-{n}"
        if join_running:
            engine.add_request(f"long-{n}", {"prompt_token_ids": list(range(1000, 1200))}, params)
            for _ in range(4):
                engine.step()
        engine.add_request(one, {"prompt_token_ids": [tok]}, params)
        while engine.has_unfinished_requests():
            for out in engine.step():
                if out.request_id == one and out.finished:
                    done = out.outputs[0]
        lps = [{str(k): [v.logprob, v.rank, v.decoded_token] for k, v in d.items()} for d in done.logprobs]
        return {"token_ids": list(done.token_ids), "text": done.text, "logprobs": lps}

    with open(out_path, "w") as f:
        for tok in PROMPTS:
            row = {"prompt": tok, "alone": generate(tok, False), "joined": generate(tok, True)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(tok, row["alone"]["token_ids"] == row["joined"]["token_ids"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
