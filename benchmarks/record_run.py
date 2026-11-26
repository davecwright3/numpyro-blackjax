"""Run a benchmark command and record how it ran.

    pixi run python benchmarks/record_run.py <slug> [--question PATH] -- <command ...>

Creates benchmarks/results/YYYY-MM-DD_<slug>[_n]/ with output.txt (the
command's stdout and stderr) and run.json (code commit and dirty flag, library
versions, lockfile hash, hardware, command, start and end times, exit status).
Refuses to start from a dirty working tree unless --allow-dirty is given, in
which case the diff is saved as dirty.diff.
"""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("slug")
    p.add_argument("--question", default=None)
    p.add_argument("--allow-dirty", action="store_true")
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit("usage: record_run.py <slug> [options] -- <command ...>")
    split = argv.index("--")
    a = p.parse_args(argv[:split])
    command = argv[split + 1 :]
    dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    if dirty and not a.allow_dirty:
        sys.exit("Working tree is dirty: commit first, or pass --allow-dirty.")

    today = datetime.date.today().isoformat()
    base = ROOT / "benchmarks" / "results" / f"{today}_{a.slug}"
    run_dir, n = base, 1
    while run_dir.exists():
        n += 1
        run_dir = base.with_name(f"{base.name}_{n}")
    run_dir.mkdir(parents=True)
    if dirty:
        (run_dir / "dirty.diff").write_text(git("diff"))

    lock = ROOT / "pixi.lock"
    record = {
        "id": run_dir.name,
        "question": a.question,
        "code": {"commit": git("rev-parse", "HEAD").strip(), "dirty": dirty},
        "libraries": {
            name: importlib.metadata.version(name)
            for name in ("jax", "jaxlib", "numpyro", "blackjax", "optax")
        },
        "environment": {
            "lockfile": "pixi.lock",
            "sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        },
        "hardware": f"{platform.node()} {platform.machine()} {platform.processor()}",
        "command": command,
        "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }
    with open(run_dir / "output.txt", "w") as out:
        proc = subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    record["finished"] = datetime.datetime.now(datetime.UTC).isoformat(
        timespec="seconds"
    )
    record["status"] = "done" if proc.returncode == 0 else f"exit {proc.returncode}"
    record["outputs"] = ["output.txt"]
    (run_dir / "run.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(run_dir)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
