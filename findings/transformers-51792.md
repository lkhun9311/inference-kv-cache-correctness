+++
upstream = "https://github.com/huggingface/transformers/issues/51792"
role = "found"
engine = "transformers"
# transformers v5.23.0
failing_commit = "52b080b6416a7897e2af90febeb4dfad22b84d19"
fix_commit = "e1fed11e0e4b8dbfc49ed2fea5c479773c22eef6"
fix_pr = "https://github.com/huggingface/transformers/pull/52068"
fix_merged = "2026-12-14"
evidence = "the real OffloadingManager and CachePool on CPU"
this_repo_commit = "4393fb9e12458d2ac8ca787ff3e8a59b686df049"
this_repo_first_pushed = "2026-12-06T07:42:10Z"
upstream_report = "https://github.com/huggingface/transformers/issues/51792"
upstream_report_at = "2026-12-06T12:53:40Z"
order = "this repo first"
command = "python hf-continuous-batching/repro_cpu_swap_reserve_crash.py"

[[runs]]
commit = "5.23.0"
ci = true
exit = 1
contains = ["DEFECT: _reserve_cpu_blocks raised ValueError: Cannot pop 2 leaves from a tree with 1 leaves"]
output = "transformers-51792/5.23.0.txt"

[[runs]]
commit = "5.25.1"
ci = false
exit = 1
contains = ["DEFECT: _reserve_cpu_blocks raised ValueError: Cannot pop 2 leaves from a tree with 1 leaves"]
output = "transformers-51792/5.25.1.txt"
+++

# transformers#51792: the CPU swap pool reservation raises instead of declining

With `cpu_offload_space > 0`, `OffloadingManager._reserve_cpu_blocks` counts free blocks, then frees full trees into sectors without counting again, so `get_free_blocks` raises `ValueError` where the caller expects `None`.
The fuzzer reached it in 44 of 600 seeds at transformers 5.23.0 ([`../hf-continuous-batching/results/`](../hf-continuous-batching/results/)), and the script in the command reduces it to one reservation.

Found by this repository.
The reduced script is commit `4393fb9`, first pushed to this repository's `dev` at 2026-12-06T07:42:10Z (GitHub's activity log for the repository); the upstream issue was opened at 2026-12-06T12:53:40Z.
It was closed as completed on 2026-12-14 by transformers#52068 (`e1fed11e0e`, merged 2026-12-14), which frees the free sectors before counting.

The command runs with the installed transformers, from this repository's root.
It still fails at 5.25.1: no release up to 5.27.1 contains the fix (GitHub's compare API reports every tag from v5.23.0 to v5.27.1 as diverged from `e1fed11e0e`, and the installed 5.25.1 and 5.27.1 have the old `_reserve_cpu_blocks`).
The fix commit is not run here: from 5.27.1 on, `resolve_continuous_batching_config` and `PagedAttentionCache` take different arguments, so the script stops with a `TypeError` before it reaches the reservation, at 5.27.1, at `e1fed11e0e` and at its parent `fe6b8483e5`.
The fix carries its own unit test, `test_reserve_cpu_blocks_with_fully_free_sector`.

GPU evidence, on one A10G through `generate_batch`: [`../hf-continuous-batching/results/gpu-a10g-2026-12-06/`](../hf-continuous-batching/results/gpu-a10g-2026-12-06/).
