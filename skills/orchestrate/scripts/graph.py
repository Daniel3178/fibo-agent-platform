#!/usr/bin/env python3
"""Check a subtask graph and print the waves to run and a Mermaid diagram.

    python3 graph.py graph.json

A wave holds subtasks whose dependencies are done, with no common files in the same repo,
at most one training job and at most MAX_PARALLEL subtasks.
"""
import json
import re
import sys
from pathlib import Path, PurePosixPath

AGENTS = {"sde-engineer", "experiment-runner", "quant-evaluator", "paper-writer", "research-reviewer"}
REQUIRED = ("id", "name", "agent", "repo", "depends_on", "files", "accept")
MAX_PARALLEL = 3


def problems(graph):
    out, tasks = [], graph.get("subtasks", [])
    if not re.fullmatch(r"[a-z]+/[a-z0-9]+(-[a-z0-9]+)*", graph.get("feature", "")):
        out.append(f"feature {graph.get('feature')!r} is not <type>/<name-with-hyphens>")
    if not tasks:
        out.append("no subtasks")
    ids = [t.get("id") for t in tasks]
    out += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1}, key=str)]
    for t in tasks:
        name = f"subtask {t.get('id')}"
        out += [f"{name}: missing {k}" for k in REQUIRED if k not in t]
        if t.get("agent", "").removeprefix("fibo:") not in AGENTS:
            out.append(f"{name}: unknown agent {t.get('agent')!r}")
        if not str(t.get("accept", "")).strip():
            out.append(f"{name}: empty acceptance check")
        if not t.get("files") and t.get("agent", "").removeprefix("fibo:") not in ("experiment-runner", "research-reviewer"):
            out.append(f"{name}: list the files it may write")
        out += [f"{name}: depends on unknown {d}" for d in t.get("depends_on", []) if d not in ids]
    return out


def overlap(a, b):
    """True if two subtasks may write the same path; a folder covers everything below it."""
    if a["repo"] != b["repo"]:
        return False
    for x in map(PurePosixPath, a["files"]):
        for y in map(PurePosixPath, b["files"]):
            if x == y or x in y.parents or y in x.parents:
                return True
    return False


def waves(tasks):
    left, done, result = list(tasks), set(), []
    while left:
        ready = [t for t in left if set(t["depends_on"]) <= done]
        if not ready:
            raise ValueError("cycle between subtasks " + ", ".join(t["id"] for t in left))
        # Start what most other work is waiting for.
        ready.sort(key=lambda t: (-sum(t["id"] in o["depends_on"] for o in left), t["id"]))
        wave = []
        for t in ready:
            if len(wave) == MAX_PARALLEL:
                break
            if t.get("training") and any(o.get("training") for o in wave):
                continue
            if any(overlap(t, o) for o in wave):
                continue
            wave.append(t)
        result.append(wave)
        done |= {t["id"] for t in wave}
        left = [t for t in left if t["id"] not in done]
    return result


def mermaid(tasks):
    lines = ["```mermaid", "flowchart LR"]
    lines += [f'    T{t["id"]}["{t["id"]} {t["name"]}<br/>{t["agent"].removeprefix("fibo:")}"]' for t in tasks]
    lines += [f'    T{d} --> T{t["id"]}' for t in tasks for d in t["depends_on"]]
    return "\n".join(lines + ["```"])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    graph = json.loads(Path(sys.argv[1]).read_text())
    found = problems(graph)
    if found:
        sys.exit("Invalid graph:\n- " + "\n- ".join(found))
    try:
        plan = waves(graph["subtasks"])
    except ValueError as error:
        sys.exit(f"Invalid graph: {error}")
    for n, wave in enumerate(plan, 1):
        print(f"Wave {n}: " + ", ".join(f'{t["id"]} {t["name"]}{" (training)" if t.get("training") else ""}' for t in wave))
    print("\nBranches:")
    for t in graph["subtasks"]:
        print(f'  {graph["feature"]}--{t["id"]}-{t["name"]}')
    print("\n" + mermaid(graph["subtasks"]))


if __name__ == "__main__":
    main()
