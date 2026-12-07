#!/bin/bash
# The regression tests for the padded one-token prompt fix, on base and with the fix.
# Base gets only the new tests (tests.patch) and must fail them; the fix (fix.patch) must pass, three times for the e2e test.
# Every step's exit code goes to $OUT/status.txt; a zero exit of this script alone proves nothing.
set -uo pipefail
BASE=04493a58325153c58b373ef0546ddc87a6ef036a
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/results}
mkdir -p "$OUT"
: > "$OUT/status.txt"
step() {
  local name=$1; shift
  "$@"; local rc=$?
  echo "$name exit=$rc" | tee -a "$OUT/status.txt"
  return $rc
}
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1; echo "nvidia_smi exit=$?" >> "$OUT/status.txt"
(cd "$HERE" && sha256sum -c patches.sha256) || exit 1
git clone -q https://github.com/vllm-project/vllm.git vllm-ab && cd vllm-ab || exit 1
git checkout -q $BASE || exit 1
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python 3.12 .venv && . .venv/bin/activate || exit 1
step install-vllm env VLLM_USE_PRECOMPILED=1 uv pip install -q -e . || exit 1
step install-test uv pip install -q "pytest>=9.2.0" pytest-asyncio tblib httpx || exit 1
uv pip freeze > "$OUT/pip-freeze.txt"
E2E=tests/v1/e2e/test_hybrid_chunked_prefill.py::test_ngram_one_token_prompt_joining_a_running_decode
SCHED=tests/v1/core/test_scheduler.py
for side in base fix; do
  git checkout -q $BASE -- vllm/ tests/
  if [ $side = base ]; then step apply-$side git apply "$HERE/tests.patch" || exit 1
  else step apply-$side git apply "$HERE/fix.patch" || exit 1; fi
  step e2e-$side bash -c "python -m pytest -v -s -p no:cacheprovider $E2E > '$OUT/e2e-$side.log' 2>&1"
  step sched-$side bash -c "python -m pytest -q -p no:cacheprovider $SCHED -rfE > '$OUT/sched-$side.log' 2>&1"
done
# The fix stays applied; repeat the exact comparison to show it is stable.
for i in 2 3; do
  step e2e-fix-$i bash -c "python -m pytest -v -s -p no:cacheprovider $E2E > '$OUT/e2e-fix-$i.log' 2>&1"
done
git checkout -q $BASE -- vllm/ tests/
echo "--- e2e"; grep -hE "PASSED|FAILED|passed|failed" "$OUT"/e2e-*.log | tail -6
echo "--- scheduler"; tail -n 3 "$OUT"/sched-*.log
echo "--- status"; cat "$OUT/status.txt"
