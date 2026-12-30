"""Run one of the configuration grids the README reports, against a vLLM checkout.

Each configuration's last stdout line, the fuzzer's JSON summary, goes to one line of the output file.
The totals the README quotes are then printed from that file.

    python sweep.py offload-324 --vllm-src ../vllm --out results/offload-324-1a7544eed7.jsonl -j 4
    python sweep.py --totals results/offload-324-1a7544eed7.jsonl
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FUZZER = Path(__file__).resolve().parent / "fuzz_async_spec.py"


def offload_324() -> list[str]:
    out = []
    for bs, win, k, mode, lag, nb in itertools.product(
        (2, 4, 8), (0, 5, 16), (0, 2), ("--depth 2", "--depth 3", "--sync"), (0, 2, 5), (24, 64)
    ):
        out.append(f"--offload --block-size {bs} --window {win} --spec-k {k} {mode} --lag {lag} "
                   f"--num-blocks {nb} --seeds 6 --steps 300")
    return out


VLLM_77321_BASE = "--offload --lag 3 --spec-k 2 --sync --block-size 2 --steps 300 --seeds 60"


def vllm_77321() -> list[str]:
    return [f"{VLLM_77321_BASE} {c}" for c in (
        "--window 5 --blocks-per-chunk 4 --num-blocks 64",
        "--window 3 --blocks-per-chunk 4 --num-blocks 64",
        "--window 3 --blocks-per-chunk 4",
        "--window 3 --blocks-per-chunk 3",
        "--window 5 --blocks-per-chunk 3",
        "--window 7 --blocks-per-chunk 4",
        "--window 3 --blocks-per-chunk 4 --num-blocks 48",
        "--window 5 --blocks-per-chunk 4 --num-blocks 48",
    )]


def vllm_77321_main() -> list[str]:
    return [f"{VLLM_77321_BASE} --window {w} --blocks-per-chunk {k} --num-blocks 64"
            for w, k in itertools.product((5, 3, 7), (4, 3))]


def on_preemption_32() -> list[str]:
    out = []
    for win, mode, lag, bpc, fail in itertools.product((0, 8), ("", "--sync "), (0, 3), (1, 2), (0, 0.2)):
        out.append(f"--window {win} {mode}--lag {lag} --blocks-per-chunk {bpc} --fail-rate {fail} "
                   "--spec-k 2 --depth 3 --seeds 6 --steps 300 --offload --max-seqs 8 --max-tokens 32 "
                   "--max-prompt 20 --store-trigger on_preemption")
    return out


GRIDS = {
    "offload-324": offload_324,
    "vllm-77321": vllm_77321,
    "vllm-77321-main": vllm_77321_main,
    "on-preemption-32": on_preemption_32,
}


def run_one(src: Path, python: str, args: str) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1", "VLLM_TARGET_DEVICE": "cpu"}
    proc = subprocess.run([python, str(FUZZER), *args.split()], cwd=src, env=env,
                          capture_output=True, text=True)
    lines = proc.stdout.strip().splitlines()
    summary = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else None
    return {"args": args, "exit": proc.returncode, "summary": summary,
            **({} if summary else {"stderr_tail": proc.stderr[-2000:]})}


def totals(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sums: dict[str, int] = {}
    for r in rows:
        for key, value in (r["summary"] or {}).get("totals", {}).items():
            sums[key] = sums.get(key, 0) + value
    return {
        "configurations": len(rows),
        "vllm": sorted({r.get("vllm") for r in rows}),
        "seeds": sum((r["summary"] or {}).get("seeds", 0) for r in rows),
        "mismatching_seeds": sum((r["summary"] or {}).get("mismatches", 0) for r in rows),
        "configurations_without_summary": sum(r["summary"] is None for r in rows),
        "configurations_with_mismatches": [r["args"] for r in rows if (r["summary"] or {}).get("mismatches")],
        "totals": dict(sorted(sums.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="?", choices=sorted(GRIDS))
    ap.add_argument("--vllm-src", type=Path)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out", type=Path)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    ap.add_argument("--totals", type=Path, help="print the totals of an existing output file")
    args = ap.parse_args()
    if args.totals:
        print(json.dumps(totals(args.totals), indent=1))
        return 0
    if not (args.grid and args.vllm_src and args.out):
        ap.error("a grid, --vllm-src and --out are needed")
    src = args.vllm_src.resolve()
    head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    configs = GRIDS[args.grid]()
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda c: run_one(src, args.python, c), configs))
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps({"vllm": head, **r}) + "\n")
    t = totals(args.out)
    print(json.dumps(t, indent=1))
    return 1 if t["configurations_without_summary"] else 0


if __name__ == "__main__":
    sys.exit(main())
