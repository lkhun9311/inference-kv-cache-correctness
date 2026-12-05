"""Check the fuzzer against a vLLM checkout named by VLLM_SRC.

The clean runs must pass, every injected defect must fail, and the known defect must still reproduce.
A missing VLLM_SRC is an error, not a skip, so a run without vLLM cannot look like a pass.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent / "swa-block-lifetime"
VLLM_SRC = os.environ.get("VLLM_SRC")
MUTATIONS = ["early_free", "short_hit", "group_alias", "no_retain", "ext_early_cache"]


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    if not VLLM_SRC:
        pytest.fail("set VLLM_SRC to a vLLM checkout")
    env = {**os.environ, "PYTHONPATH": VLLM_SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, str(HERE / script), *args],
                          cwd=VLLM_SRC, env=env, capture_output=True, text=True, timeout=900)


def summary(proc: subprocess.CompletedProcess) -> dict:
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("flags", [[], ["--spec"], ["--ext"], ["--mtp"], ["--spec", "--ext", "--mtp"]])
def test_clean_runs_have_no_mismatch(flags):
    proc = run("fuzz.py", "--seeds", "20", *flags)
    assert proc.returncode == 0, proc.stderr[-2000:]
    s = summary(proc)
    assert s["failures"] == 0
    # A run that reads nothing proves nothing.
    assert s["reads"] > 0 and s["admitted"] > 0


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_injected_defect_is_caught(mutation):
    # These two only trigger on external loads and on MTP re-prefill.
    flags = {"ext_early_cache": ["--ext"], "no_retain": ["--mtp"]}.get(mutation, [])
    proc = run("fuzz.py", "--seeds", "20", "--mutate", mutation, *flags)
    assert proc.returncode == 1, proc.stderr[-2000:]
    assert summary(proc)["failures"] > 0


def test_full_load_finds_known_defect():
    proc = run("fuzz.py", "--seeds", "40", "--ext", "--full-load")
    assert proc.returncode == 1
    assert summary(proc)["failures"] > 0


def test_minimal_repro_reports_defect():
    proc = run("repro_pd_full_prompt_load.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr[-2000:]
    assert "local prefill: unbacked reads []" in proc.stdout


def test_flag_without_base_feature_is_rejected():
    proc = run("fuzz.py", "--seeds", "1", "--full-load")
    assert proc.returncode == 2
    assert "--full-load needs --ext" in proc.stderr
