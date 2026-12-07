#!/bin/bash
# Top-5 logprobs of one-token prompts, alone vs joining a running decode, on base and with the fix (twice).
# Every step's exit code goes to $OUT/status.txt.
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
uv pip freeze > "$OUT/pip-freeze.txt"
step collect-base bash -c "python '$HERE/collect.py' '$OUT/base.jsonl' > '$OUT/collect-base.log' 2>&1"
step apply-fix git apply "$HERE/fix.patch" || exit 1
for i in 1 2; do
  step collect-fix-$i bash -c "python '$HERE/collect.py' '$OUT/fix-$i.jsonl' > '$OUT/collect-fix-$i.log' 2>&1"
done
echo "--- status"; cat "$OUT/status.txt"
