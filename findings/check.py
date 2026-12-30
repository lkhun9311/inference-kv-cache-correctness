"""Check the findings ledger, and rerun its commands against the engine given on the command line.

Every `findings/*.md` file starts with a TOML header between `+++` lines.
Without an engine, only the files are checked: the fields, the role, and that each committed output
still shows the outcome its run records.
With `--vllm-src`, every run recorded at that checkout's commit is rerun and compared.
With `--transformers`, every run recorded at the installed transformers version is rerun and compared.
`--ci` also fails when a run marked `ci = true` names a commit or version other than the given one.
`--record` rewrites the output files of the runs it reruns instead of comparing them.

    python findings/check.py
    python findings/check.py --vllm-src ../vllm --ci
    python findings/check.py --transformers --ci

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
    if entry["role"] == "found by reading" and entry["command"] != "none":
        out.append("a bug found by reading has no command here")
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
    return out


def outcome_problems(run: dict, stdout: str) -> list[str]:
    """How `stdout` differs from the outcome the run records."""
    out = [f"output lacks {s!r}" for s in run.get("contains", []) if s not in stdout]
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
    ap.add_argument("files", nargs="*", type=Path, help="ledger files (default: findings/*.md)")
    args = ap.parse_args()
    files = args.files or sorted(p for p in HERE.glob("*.md") if p.name != "README.md")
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
                why = ["output file missing"] if recorded is None else outcome_problems(run, recorded)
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
            why = outcome_problems(run, proc.stdout)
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
