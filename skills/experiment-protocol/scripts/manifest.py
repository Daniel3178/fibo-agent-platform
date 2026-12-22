#!/usr/bin/env python
"""Write RUN_DIR/manifest.json: what produced the results in this folder.

    python manifest.py RUN_DIR --config config.json --seed 42 --period test=2018-01-01:2020-12-31 [--note TEXT]

Run it from the repository whose code made the results. Refuses to overwrite a manifest unless --force.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "lightning", "numpy", "pandas", "polars", "scipy")


def git(*args):
    out = subprocess.run(["git", *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--config", type=Path, help="JSON file with the full configuration")
    p.add_argument("--seed", type=int, action="append", default=[], help="repeat for several seeds")
    p.add_argument("--period", action="append", default=[], metavar="NAME=START:END")
    p.add_argument("--note", default="")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    target = a.run_dir / "manifest.json"
    if target.exists() and not a.force:
        sys.exit(f"{target} exists; use --force to replace it")
    commit = git("rev-parse", "HEAD")
    if commit is None:
        sys.exit("not inside a git repository")
    dirty = git("status", "--porcelain", "--untracked-files=no").splitlines()
    config = json.loads(a.config.read_text()) if a.config else None
    canonical = json.dumps(config, sort_keys=True).encode()
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "branch": git("branch", "--show-current"),
        "uncommitted_changes": dirty,
        "config": config,
        "config_sha256": hashlib.sha256(canonical).hexdigest() if config is not None else None,
        "seeds": a.seed,
        "periods": dict(x.split("=", 1) for x in a.period),
        "note": a.note,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
    }
    a.run_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    print(target)
    if dirty:
        print("warning: uncommitted changes; do not use these results in the paper", file=sys.stderr)


if __name__ == "__main__":
    main()
