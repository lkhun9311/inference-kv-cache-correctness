"""Check the fuzzer against a vLLM checkout named by VLLM_SRC.

The clean runs must pass and reach the feature they turn on, every injected defect must fail,
and the known defect must still reproduce.
A missing VLLM_SRC is an error, not a skip, so a run without vLLM cannot look like a pass.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent / "swa-block-lifetime"


def vllm_src() -> Path:
    src = os.environ.get("VLLM_SRC")
    if not src:
        pytest.fail("set VLLM_SRC to a vLLM checkout")
    return Path(src).resolve()


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    src = vllm_src()
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, str(HERE / script), *args],
                          cwd=src, env=env, capture_output=True, text=True, timeout=900)


def summary(proc: subprocess.CompletedProcess) -> dict:
    lines = proc.stdout.strip().splitlines()
    assert lines, f"no summary line (exit {proc.returncode}):\n{proc.stderr[-3000:]}"
    return json.loads(lines[-1])


# Each mode must reach what it adds, or a clean result says nothing about it.
CLEAN = {
    "baseline": ([], ["admitted", "hits", "preempted"]),
    "spec": (["--spec"], ["accepted", "rejected"]),
    "ext": (["--ext"], ["ext_sync", "ext_async"]),
    "mtp": (["--mtp"], ["accepted", "reprefills"]),
    "spec-ext": (["--spec", "--ext"], ["accepted", "ext_async"]),
    "mtp-ext": (["--mtp", "--ext"], ["reprefills", "ext_async"]),
}


@pytest.mark.parametrize("mode", CLEAN)
def test_clean_runs_have_no_mismatch(mode):
    flags, reached = CLEAN[mode]
    proc = run("fuzz.py", "--seeds", "20", *flags)
    s = summary(proc)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert s["failures"] == 0
    assert s["reads"] > 0
    for counter in reached:
        assert s[counter] > 0, counter


MUTATIONS = {
    "early_free": [],
    "dangling_free": [],
    "short_hit": [],
    "group_alias": [],
    "no_retain": ["--mtp"],
    "ext_early_cache": ["--ext"],
}


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_injected_defect_is_caught(mutation):
    proc = run("fuzz.py", "--seeds", "20", "--mutate", mutation, *MUTATIONS[mutation])
    s = summary(proc)
    assert proc.returncode == 1, proc.stderr[-3000:]
    assert s["failures"] > 0


def test_dangling_free_is_caught_by_the_held_block_check():
    # The freed blocks keep their old KV, so the content check alone would pass most of these reads.
    proc = run("fuzz.py", "--seeds", "20", "--mutate", "dangling_free")
    assert proc.returncode == 1
    assert "free block" in proc.stderr


def test_remote_prefill_reads_null_block(tmp_path):
    out = tmp_path / "full-load.json"
    proc = run("fuzz.py", "--seeds", "40", "--ext", "--full-load", "--out", str(out))
    assert proc.returncode == 1, proc.stderr[-3000:]
    rows = json.loads(out.read_text())
    matched = 0
    for row in rows:
        if row["ok"]:
            continue
        m = re.search(r"read of reads=(\d+) .*null block g=(\d) req=(\S+) pos=(\d+)", row["error"])
        if not m:
            continue
        reads, group, rid, pos = int(m[1]), int(m[2]), m[3], int(m[4])
        # The same request finished a full-prompt load and was rewound, and its last prompt token
        # read the first position of its window in a sliding-window group.
        loaded = [e for e in row["tail"] if e[0] == "loaded" and e[1] == rid]
        if group in (1, 2) and loaded and loaded[-1][2] == pos and reads == pos - row["window"] + 1:
            matched += 1
    assert matched > 0


def test_minimal_repro_reports_defect():
    proc = run("repro_pd_full_prompt_load.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr[-3000:]
    assert "local prefill: unbacked reads []" in proc.stdout


@pytest.mark.parametrize("args", [
    ["--seeds", "1", "--full-load"],
    ["--seeds", "5", "--mutate", "no_retain"],
    ["--seeds", "5", "--mutate", "ext_early_cache"],
    ["--seeds", "1", "--steps", "1", "--mutate", "short_hit"],
    ["--seeds", "0"],
    ["--seeds", "1", "--steps", "0"],
])
def test_empty_or_unreachable_runs_are_rejected(args):
    proc = run("fuzz.py", *args)
    assert proc.returncode == 2, proc.stderr[-3000:]
    assert "error:" in proc.stderr


def test_broken_control_is_invalid_not_a_pass():
    # If the local-prefill control itself reads the null block, the result says nothing about the load path.
    src = vllm_src()
    code = ("import sys, repro_pd_full_prompt_load as r\n"
            "r.local_prefill = lambda: [1]\n"
            "sys.exit(r.main())\n")
    env = {**os.environ, "PYTHONPATH": f"{src}:{HERE}", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", code], cwd=src, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 2, proc.stdout + proc.stderr[-3000:]
    assert "result is invalid" in proc.stdout
