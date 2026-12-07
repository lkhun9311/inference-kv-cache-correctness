"""Continuous batching with a tiny CPU swap pool, on a GPU, through the public `generate_batch` API.

64 prompts and a 24-block GPU cache force offloads and restores.
A CPU swap pool of a few sectors makes the reservation reach its full-pool path.
On transformers main this fails with `ValueError: Cannot pop ...`; with fix.patch every request finishes.
"""

import json
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.configuration_utils import ContinuousBatchingConfig, GenerationConfig

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.bfloat16).cuda().eval()
    prompts = [f"Write a long story number {i} about a lighthouse keeper." for i in range(64)]
    inputs = [tok(p)["input_ids"] for p in prompts]
    gen = GenerationConfig(max_new_tokens=256, do_sample=False, eos_token_id=-1)
    rows = []
    for cpu_gib in (0.002, 0.004, 0.008):
        cb = ContinuousBatchingConfig(num_blocks=24, page_size=32, cpu_offload_space=cpu_gib)
        try:
            out = model.generate_batch(inputs=inputs, generation_config=gen, continuous_batching_config=cb)
            done = sum(1 for r in out.values() if r.error is None)
            rows.append({"cpu_offload_space": cpu_gib, "finished": done, "total": len(inputs)})
        except Exception as e:  # noqa: BLE001
            rows.append({"cpu_offload_space": cpu_gib, "exception": f"{type(e).__name__}: {e}"})
        print(json.dumps(rows[-1]), flush=True)
    summary = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "rows": rows,
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    return 0 if all(r.get("finished") == r.get("total") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
