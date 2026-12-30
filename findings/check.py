"""Check the findings ledger, and rerun its commands against the engine given on the command line.

Every `findings/*.md` file starts with a TOML header between `+++` lines.
Without an engine, only the files are checked: the fields, the role, and that each committed output
still shows the outcome its run records.
With `--vllm-src`, every run recorded at that checkout's commit is rerun and compared.
With `--transformers`, every run recorded at the installed transformers version is rerun and compared.
`--ci` also fails when a run marked `ci = true` names a commit or version other than the given one.
`--record` rewrites the output files of the runs it reruns instead of comparing them.
`--matrix` prints, as a JSON list, the vLLM commits of the runs not marked `ci`, for the parent-fix workflow.

    python findings/check.py
    python findings/check.py --vllm-src ../vllm --ci
    python findings/check.py --transformers --ci
    python findings/check.py --matrix

Exit 0 when everything matches, 1 on a mismatch, 2 when an engine is given and nothing is recorded at it.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROLES = ("found", "found again", "reproduces", "found by reading")
ORDERS = ("this repo first", "upstream first", "reported the same day")
SIDES = ("parent", "fix")
FUZZER_OUTCOMES = ("caught at the parent, clean at the fix", "not caught", "does not run")
SHA = re.compile(r"[0-9a-f]{40}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def parse(path: Path) -> dict:
    text = path.read_text()
    if not text.startswith("+++\n"):
        raise ValueError("no +++ header")
    header, sep, _ = text[4:].partition("\n+++\n")
    if not sep:
        raise ValueError("the +++ header is not closed")
    return tomllib.loads(header)


def problems(entry: dict) -> list[str]:
    """Every field rule the entry breaks."""
    out = []
    need = ["upstream", "role", "engine", "failing_commit", "command"]
    out += [f"missing {k}" for k in need if k not in entry]
    if out:
        return out
    if entry["role"] not in ROLES:
        out.append(f"role {entry['role']!r} is not one of {ROLES}")
    if entry["engine"] not in ("vllm", "transformers"):
        out.append(f"engine {entry['engine']!r} is not vllm or transformers")
    if ("fix_commit" in entry) == ("open_as_of" in entry):
        out.append("exactly one of fix_commit and open_as_of is needed")
    if "fix_commit" in entry and not ("fix_pr" in entry and "fix_merged" in entry):
        out.append("fix_commit needs fix_pr and fix_merged")
    for key in ("failing_commit", "fix_commit"):
        if key in entry and not SHA.fullmatch(entry[key]):
            out.append(f"{key} is not a full commit hash")
    for key in ("open_as_of", "fix_merged", "issue_open_as_of"):
        if key in entry and not DATE.fullmatch(str(entry[key])):
            out.append(f"{key} is not a YYYY-MM-DD date")
    runs = entry.get("runs", [])
    if entry["command"] == "none":
        if runs:
            out.append("command is none but runs are recorded")
        if "no_command" not in entry:
            out.append("command is none without a no_command reason")
    elif not runs:
        out.append("a command without any recorded run")
    if entry["role"] == "found by reading":
        outcome = entry.get("fuzzer_outcome")
        if outcome not in FUZZER_OUTCOMES:
            out.append(f"a bug found by reading needs fuzzer_outcome, one of {FUZZER_OUTCOMES}")
        elif outcome == FUZZER_OUTCOMES[0]:
            if entry["command"] == "none":
                out.append("a bug caught by a fuzzer needs its command")
        elif entry["command"] != "none":
            out.append("a bug found by reading has a command only when a fuzzer caught it")
        if outcome in FUZZER_OUTCOMES[1:] and "fuzzer_note" not in entry:
            out.append(f"fuzzer_outcome {outcome!r} needs a fuzzer_note")
    elif "fuzzer_outcome" in entry:
        out.append("fuzzer_outcome is only for bugs found by reading")
    if entry["role"] in ("found", "found again"):
        for key in ("this_repo_commit", "upstream_report", "order"):
            if key not in entry:
                out.append(f"an independent find needs {key}")
        if entry.get("order") not in (None, *ORDERS):
            out.append(f"order {entry['order']!r} is not one of {ORDERS}")
    for r in runs:
        for key in ("commit", "ci", "exit", "output"):
            if key not in r:
                out.append(f"a run is missing {key}")
        commit = str(r.get("commit", ""))
        if entry["engine"] == "vllm" and not SHA.fullmatch(commit):
            out.append(f"run commit {commit!r} is not a full vLLM commit hash")
        if entry["engine"] == "transformers" and not re.fullmatch(r"\d+\.\d+\.\d+", commit):
            out.append(f"run commit {commit!r} is not a transformers version")
        if not r.get("contains") and not r.get("summary"):
            out.append(f"run at {commit} records neither contains nor summary")
    return out + pairing_problems(entry)


def pairing_problems(entry: dict) -> list[str]:
    """A run marked `side = "parent"` must record the bug at `failing_commit`, and `side = "fix"` none at `fix_commit`."""
    out = []
    sides: dict[str, list[dict]] = {s: [] for s in SIDES}
    for r in entry.get("runs", []):
        if "side" not in r:
            continue
        if r["side"] not in SIDES:
            out.append(f"side {r['side']!r} is not one of {SIDES}")
            continue
        sides[r["side"]].append(r)
        key = "failing_commit" if r["side"] == "parent" else "fix_commit"
        if r.get("commit") != entry.get(key):
            out.append(f"the {r['side']} run names {r.get('commit')!r}, not the entry's {key}")
        if r.get("ci"):
            out.append(f"the {r['side']} run is marked ci; the parent-fix workflow reruns it")
    out += [f"{len(rs)} runs have side {side!r}" for side, rs in sides.items() if len(rs) > 1]
    if bool(sides["parent"]) != bool(sides["fix"]):
        out.append("one side is recorded without the other")
    if entry.get("fuzzer_outcome") == FUZZER_OUTCOMES[0] and not sides["parent"]:
        out.append("a bug caught at the parent needs its parent and fix runs")
    if not (sides["parent"] and sides["fix"]):
        return out
    parent, fix = sides["parent"][0], sides["fix"][0]
    p_sum, f_sum = parent.get("summary") or {}, fix.get("summary") or {}
    # Both sides record a summary, so their seed and mismatch counts are compared, not defaulted.
    for side, summ in (("parent", p_sum), ("fix", f_sum)):
        if not all(isinstance(summ.get(k), int) for k in ("seeds", "mismatches")):
            out.append(f"the {side} run must record summary seeds and mismatches")
    if parent.get("exit") == 0 or not parent.get("contains") or not p_sum.get("mismatches"):
        out.append("the parent run must record a nonzero exit, a mismatch line, and a nonzero mismatch count")
    if fix.get("exit") != 0 or f_sum.get("mismatches") != 0:
        out.append(f"the fix run must record exit 0 and 0 mismatches, not exit {fix.get('exit')}")
    if set(fix.get("contains", [])) & set(parent.get("contains", [])):
        out.append("the fix run records the parent's mismatch line")
    if p_sum.get("seeds") != f_sum.get("seeds"):
        out.append("the parent and fix runs record different seed counts")
    return out


def absent_lines(entry: dict, run: dict) -> list[str]:
    """For a fix run, the parent's mismatch lines, which its output must not show."""
    if run.get("side") != "fix":
        return []
    return [s for r in entry.get("runs", []) if r.get("side") == "parent" for s in r.get("contains", [])]


def outcome_problems(run: dict, stdout: str, absent: list[str] = ()) -> list[str]:
    """How `stdout` differs from the outcome the run records."""
    out = [f"output lacks {s!r}" for s in run.get("contains", []) if s not in stdout]
    out += [f"output shows the parent's {s!r}" for s in absent if s in stdout]
    if run.get("summary"):
        lines = stdout.strip().splitlines()
        try:
            last = json.loads(lines[-1]) if lines else None
        except json.JSONDecodeError:
            last = None
        if not isinstance(last, dict):
            return [*out, "the last output line is not a JSON summary"]
        for key, want in run["summary"].items():
            if last.get(key) != want:
                out.append(f"summary {key} is {last.get(key)!r}, recorded {want!r}")
    return out


def execute(entry: dict, src: Path | None) -> subprocess.CompletedProcess:
    argv = shlex.split(entry["command"])
    if argv[0] != "python":
        raise ValueError("a command starts with python")
    argv = [sys.executable] + [str(REPO / a) if a.endswith(".py") and (REPO / a).exists() else a for a in argv[1:]]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if src:
        env |= {"PYTHONPATH": str(src), "VLLM_TARGET_DEVICE": "cpu"}
    return subprocess.run(argv, cwd=src or REPO, env=env, capture_output=True, text=True, timeout=3600)


def engine_at(args) -> tuple[str, str, Path | None] | None:
    if args.vllm_src:
        src = args.vllm_src.resolve()
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        return "vllm", head, src
    if args.transformers:
        version = subprocess.run([sys.executable, "-c", "import transformers; print(transformers.__version__)"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        return "transformers", version, None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--vllm-src", type=Path, help="a vLLM checkout to rerun the vLLM runs at its commit")
    group.add_argument("--transformers", action="store_true", help="rerun at the installed transformers")
    ap.add_argument("--ci", action="store_true", help="fail when a ci run names another commit")
    ap.add_argument("--record", action="store_true", help="rewrite the output files of the rerun runs")
    ap.add_argument("--matrix", action="store_true", help="print the vLLM commits of the runs not marked ci")
    ap.add_argument("files", nargs="*", type=Path, help="ledger files (default: findings/*.md)")
    args = ap.parse_args()
    files = args.files or sorted(p for p in HERE.glob("*.md") if p.name != "README.md")
    if args.matrix:
        if args.vllm_src or args.transformers or args.ci or args.record:
            ap.error("--matrix takes no engine and no --ci or --record")
        commits = sorted({r["commit"] for p in files for e in [parse(p)] if e["engine"] == "vllm"
                          for r in e.get("runs", []) if not r["ci"]})
        print(json.dumps(commits))
        return 0
    engine = engine_at(args)
    failures, reran = 0, 0

    def report(ok: bool, what: str, why: list[str] = ()) -> None:
        nonlocal failures
        failures += not ok
        print(("PASS " if ok else "FAIL ") + what + "".join(f"\n     {w}" for w in why))

    for path in files:
        name = path.stem
        try:
            entry = parse(path)
        except (ValueError, tomllib.TOMLDecodeError) as e:
            report(False, f"{name}: cannot parse", [str(e)])
            continue
        bad = problems(entry)
        report(not bad, f"{name}: fields", bad)
        if bad:
            continue
        for run in entry.get("runs", []):
            where = f"{name} at {entry['engine']} {run['commit'][:10]}"
            output = HERE / run["output"]
            recorded = output.read_text() if output.exists() else None
            if not args.record:
                why = ["output file missing"] if recorded is None else outcome_problems(
                    run, recorded, absent_lines(entry, run))
                report(not why, f"{where}: committed output", why)
            if not engine or entry["engine"] != engine[0]:
                continue
            if run["commit"] != engine[1]:
                if args.ci and run["ci"]:
                    report(False, f"{where}: marked ci, but CI gives {engine[0]} {engine[1][:10]}")
                continue
            reran += 1
            proc = execute(entry, engine[2])
            if args.record:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(proc.stdout)
            why = outcome_problems(run, proc.stdout, absent_lines(entry, run))
            if proc.returncode != run["exit"]:
                why.insert(0, f"exit {proc.returncode}, recorded {run['exit']}")
            if why and proc.stderr:
                why.append("stderr tail: " + proc.stderr.strip()[-500:])
            report(not why, f"{where}: rerun", why)
    if engine and not reran:
        print(f"nothing in the ledger is recorded at {engine[0]} {engine[1]}")
        return 2
    print(f"{len(files)} files, {reran} runs rerun, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
