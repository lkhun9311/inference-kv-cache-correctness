#!/bin/bash
# A one-token prompt that joins a running request, on hybrid models with ngram speculative decoding.
# vLLM main is installed once with precompiled kernels; fix.patch changes Python only.
# Every step's exit code goes to $OUT/status.txt; a zero exit of this script alone proves nothing.
set -uo pipefail
BASE=04493a58325153c58b373ef0546ddc87a6ef036a
PATCH_SHA=9bd864ad3b8aff2be0d32970cad9d4c8cc5d01c51db3f50aaeaa1f327ef60244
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
echo "$PATCH_SHA  $HERE/fix.patch" | sha256sum -c - || exit 1
git clone -q https://github.com/vllm-project/vllm.git vllm-ab && cd vllm-ab || exit 1
git checkout -q $BASE || exit 1
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python 3.12 .venv && . .venv/bin/activate || exit 1
step install-vllm env VLLM_USE_PRECOMPILED=1 uv pip install -q -e . || exit 1
uv pip freeze > "$OUT/pip-freeze.txt"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
MODELS=(
  "tiiuae/Falcon-H1-0.5B-Instruct 8f2587ca06bff78d8fa1adfccbe8c24d5f86b368"
  "ibm-granite/granite-4.0-h-350m 3b17b717b8f2f5d305b0a92c1491e239aeda19c8"
  "Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17 --no-mm"
)
for side in main fix; do
  git checkout -q $BASE -- vllm/
  if [ $side = fix ]; then step apply git apply "$HERE/fix.patch" || exit 1; fi
  for m in "${MODELS[@]}"; do
    set -- $m
    name=$(basename "$1")
    step "$side-$name" bash -c "python '$HERE/e2e.py' --model $1 --revision $2 ${3:-} > '$OUT/$side-$name.log' 2>&1"
  done
done
git checkout -q $BASE -- vllm/
python - "$OUT" <<'PY'
import glob, json, sys
out = sys.argv[1]
res = {}
for p in sorted(glob.glob(out + "/*.log")):
    s = [l for l in open(p) if l.startswith("SUMMARY ")]
    res[p.rsplit("/", 1)[1][:-4]] = json.loads(s[-1][8:]) if s else None
json.dump(res, open(out + "/verdict.json", "w"), indent=1)
for k, v in res.items():
    print(k, None if v is None else {x: v[x] for x in ("prompts", "padded_joins", "identical", "padded_and_different")})
PY
echo "--- status"; cat "$OUT/status.txt"
