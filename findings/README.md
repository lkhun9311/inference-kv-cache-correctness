# findings

One file per bug this repository found, found again, reproduces, or lists as found by reading.
Each file starts with a TOML header between `+++` lines, then says in prose what the header cannot.

## Limits first

- A recorded run shows what this repository's checker reports at that commit, on the paths it models.
  `evidence` says which parts are vLLM's or transformers' real code and which are this repository's model of them.
- `failing_commit` is a commit where the bug is present.
  For a fixed bug it is often the parent of the fix, taken from the fix's history; it was run only if `runs` lists it.
- Only stdout is recorded, and the exit code is in the header.
- The `findings` workflow reruns only the runs marked `ci = true`, at the CI pin.
  The `parent-fix` workflow reruns every other vLLM run at its own commit; transformers runs other than 5.23.0 are rerun only by hand.
- `side = "parent"` and `side = "fix"` pair a run at `failing_commit` with one at `fix_commit` in the same configuration.
  `check.py` refuses a pair unless the parent run records a nonzero exit and a mismatch line and the fix run records exit 0, no mismatch, and the same seed count.
  A pair shows only that this command tells the two commits apart; vllm#59409 has no pair because its command fails at the fix too.
- `fuzzer_outcome` for a bug found by reading records what the fuzzers here did at its parent and fix.
  `not caught` covers the configurations and seeds `fuzzer_note` names and no others.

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
| `side` | in a run, `parent` or `fix`: the run at `failing_commit` or `fix_commit` of a pair |
| `fuzzer_outcome`, `fuzzer_note` | for `found by reading`: `caught at the parent, clean at the fix` (with a pair of runs), `not caught`, or `does not run`, and what was run |

The first push time comes from GitHub's activity log for this repository (`gh api repos/lkhun9311/inference-kv-cache-correctness/activity`); a commit's own date is set locally and is not evidence of order.

## Checking

```bash
python findings/check.py                                   # the files and their committed outputs
python findings/check.py --vllm-src ../vllm                # rerun every vLLM run at that checkout's commit
python findings/check.py --transformers                    # rerun every run at the installed transformers
python findings/check.py --matrix                          # the vLLM commits of the runs not marked ci, as JSON
```

`--ci` also fails when a run marked `ci = true` names a commit other than the one given.
`--record` rewrites the outputs of the runs it reruns.
The workflow [`findings.yml`](../.github/workflows/findings.yml) runs it at vLLM `77b6d4ea22` and transformers 5.23.0.
The workflow [`parent-fix.yml`](../.github/workflows/parent-fix.yml) takes its matrix from `--matrix` and runs `check.py --vllm-src` at each of those commits, each with the torch its `requirements/cpu.txt` pins.
It runs on pushes to `dev` and `main`, on pull requests, weekly and by hand, because each commit costs one job that installs that commit's requirements.
