# findings

One file per bug this repository found, found again, reproduces, or lists as found by reading.
Each file starts with a TOML header between `+++` lines, then says in prose what the header cannot.

## Limits first

- A recorded run shows what this repository's checker reports at that commit, on the paths it models.
  `evidence` says which parts are vLLM's or transformers' real code and which are this repository's model of them.
- `failing_commit` is a commit where the bug is present.
  For a fixed bug it is often the parent of the fix, taken from the fix's history; it was run only if `runs` lists it.
- Only stdout is recorded, and the exit code is in the header.
- The CI job reruns only the runs marked `ci = true`.
  The others were run by hand against the checkouts named by their commit, and `check.py` reruns them when given such a checkout.

## Fields

| Field | Meaning |
|---|---|
| `upstream` | the upstream issue or PR |
| `role` | `found`, `found again` (known upstream first, found independently), `reproduces` (reported by someone else, shown by a command here), or `found by reading` (not found by the checks here) |
| `failing_commit` | a commit where the bug is present |
| `fix_commit`, `fix_pr`, `fix_merged` | the merged fix, or `open_as_of` when there is none |
| `this_repo_commit`, `this_repo_first_pushed`, `upstream_report`, `upstream_report_at`, `order` | for `found` and `found again`: this repository's commit next to the upstream report, and whether the order can be shown |
| `command` | one command, or `none` with the reason in `no_command` |
| `runs` | each run's commit (a vLLM commit or a transformers version), exit code, the lines its stdout must contain, the summary values its last line must hold, and the committed stdout |

The first push time comes from GitHub's activity log for this repository (`gh api repos/lkhun9311/inference-kv-cache-correctness/activity`); a commit's own date is set locally and is not evidence of order.

## Checking

```bash
python findings/check.py                                   # the files and their committed outputs
python findings/check.py --vllm-src ../vllm                # rerun every vLLM run at that checkout's commit
python findings/check.py --transformers                    # rerun every run at the installed transformers
```

`--ci` also fails when a run marked `ci = true` names a commit other than the one given.
`--record` rewrites the outputs of the runs it reruns.
The workflow [`findings.yml`](../.github/workflows/findings.yml) runs it at vLLM `77b6d4ea22` and transformers 5.23.0.
