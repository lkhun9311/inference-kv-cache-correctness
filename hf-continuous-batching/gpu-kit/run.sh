#!/bin/bash
# One-GPU check of the transformers continuous batching CPU swap reservation crash.
# gpuaas hack/gpu-kit-session.sh runs this unmodified on one A10G with OUT set; it also runs by hand on any CUDA GPU with uv on PATH.
#   1. transformers main at TRANSFORMERS_SHA, editable, runs e2e.py (64 prompts, 24 GPU blocks, cpu_offload_space 0.002, 0.004, 0.008 GiB);
#   2. fix.patch (checked by its sha256) is applied to the same checkout, and e2e.py runs again.
# Every step's exit code goes to $OUT/status.txt and the verdict to $OUT/verdict.json; this script's own exit status proves nothing about the result.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/results}
TRANSFORMERS_SHA=fbdb715c41eba47b8e507e3688f55a375be27b0e
PATCH_SHA256=bd9dee7f6d660657ced5a780cc0d27c2c7cff13b7fcd83892035f461b713fee4
TORCH_VERSION=2.14.0
WORK=${WORK:-/opt/kit/work}
mkdir -p "$OUT" "$WORK" || exit 1
if [ -n "$(ls -A "$OUT")" ]; then echo "OUT=$OUT is not empty; each run writes a new directory" >&2; exit 1; fi
: > "$OUT/status.txt"

step() { # name, then the command; records the exit code and returns it
  local name=$1; shift
  "$@"; local rc=$?
  echo "$name $rc" >> "$OUT/status.txt"
  return $rc
}

step nvidia_smi bash -c "nvidia-smi > '$OUT/nvidia-smi.txt' 2>&1" || exit 1
step patch_sha bash -c "echo '$PATCH_SHA256  $HERE/fix.patch' | sha256sum -c -" || exit 1
step venv uv venv --python 3.12 "$WORK/venv" > "$OUT/setup.log" 2>&1 || exit 1
PY="$WORK/venv/bin/python"
step torch uv pip install --python "$PY" "torch==$TORCH_VERSION" >> "$OUT/setup.log" 2>&1 || exit 1
step cuda "$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" >> "$OUT/setup.log" 2>&1 || exit 1
step clone git clone --quiet --filter=blob:none https://github.com/huggingface/transformers "$WORK/transformers" >> "$OUT/setup.log" 2>&1 || exit 1
step checkout git -C "$WORK/transformers" checkout --quiet "$TRANSFORMERS_SHA" >> "$OUT/setup.log" 2>&1 || exit 1
step install uv pip install --python "$PY" -e "$WORK/transformers" >> "$OUT/setup.log" 2>&1 || exit 1
uv pip freeze --python "$PY" > "$OUT/freeze.txt" 2>&1

step run_main "$PY" "$HERE/e2e.py" > "$OUT/main.log" 2>&1
step apply git -C "$WORK/transformers" apply "$HERE/fix.patch" >> "$OUT/setup.log" 2>&1 || exit 1
git -C "$WORK/transformers" diff --stat > "$OUT/applied.txt" 2>&1
step run_fix "$PY" "$HERE/e2e.py" > "$OUT/fix.log" 2>&1

# REPRODUCED needs the crash on main and none with the fix, where every request in every row finishes.
"$PY" - "$OUT" <<'EOF'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
main, fix = (out / "main.log").read_text(), (out / "fix.log").read_text()
status = dict(line.split() for line in (out / "status.txt").read_text().splitlines())
main_crash = "Cannot pop" in main
fix_clean = "Cannot pop" not in fix and status.get("run_fix") == "0"
summary = lambda s: next((json.loads(l[8:]) for l in s.splitlines() if l.startswith("SUMMARY ")), None)
verdict = {
    "verdict": "REPRODUCED" if main_crash and fix_clean else "NOT_REPRODUCED",
    "main_crash": main_crash,
    "fix_clean": fix_clean,
    "main": summary(main),
    "fix": summary(fix),
    "status": status,
}
(out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
print(json.dumps(verdict))
EOF
echo "verdict $?" >> "$OUT/status.txt"
