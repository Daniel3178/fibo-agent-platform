#!/usr/bin/env python3
"""Check components.json against the real model: code references, parameter counts, layer sizes.

    cd <fibonacci_neural_sde or a worktree> && .venv/bin/python <skill>/scripts/check_facts.py [commit]

Code references are read from the given commit (default: the one in components.json).
Sizes and counts come from the model in the current folder.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
from amgm.models.mlp import NeuralSDEMoE  # noqa: E402
from amgm.models.mlp_multi import NeuralSDEMoEMultiAsset  # noqa: E402

SKILL = Path(__file__).resolve().parent.parent
content = json.loads((SKILL / "components.json").read_text())
commit = sys.argv[1] if len(sys.argv) > 1 else content["source"]["commit"]
errors, checked = [], 0

MODELS = {
    "single_h": NeuralSDEMoE(252, hidden_sizes=(64, 32), gate_inputs="h"),
    "single_features": NeuralSDEMoE(252, hidden_sizes=(64, 32), gate_inputs="features"),
    "joint": NeuralSDEMoEMultiAsset(252, 4, hidden_sizes=(32, 16)),
}
files = {}


def source(path):
    if path not in files:
        files[path] = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True).stdout.split("\n")
    return files[path]


def layer_sizes(model, joint):
    """Input and output width of every module during one forward pass."""
    sizes = {}
    hooks = [m.register_forward_hook(lambda _, i, o, n=n: sizes.update({(n, "in"): i[0].shape[-1], (n, "out"): o.shape[-1]}))
             for n, m in model.named_modules() if n]
    model(*((torch.rand(2, 252, 4), torch.rand(2, 4, 7)) if joint else (torch.rand(2, 252), torch.rand(2, 7))))
    for h in hooks:
        h.remove()
    return sizes


def check(ok, message):
    global checked
    checked += 1
    if not ok:
        errors.append(message)


sizes = {name: layer_sizes(m, name == "joint") for name, m in MODELS.items()}
for key, c in content["components"].items():
    for ref in c["code"]:
        first, last = ref["lines"]
        text = "\n".join(source(ref["file"])[first - 1:last])
        check(ref["anchor"] in text, f'{key}: "{ref["anchor"]}" is not in {ref["file"]}:{first}-{last}')
    for name, expected in c.get("params", {}).items():
        actual = sum(p.numel() for n, p in MODELS[name].named_parameters()
                     if any(n == m or n.startswith(m + ".") for m in c["modules"]))
        check(actual == expected, f"{key}: {name} has {actual} parameters, the page says {expected}")
    for module, side, expected in c.get("probes", []):
        name = "joint" if key.startswith("j_") else "single_h"
        actual = sizes[name].get((module, side))
        check(actual == expected, f"{key}: {module} {side} is {actual}, the page says {expected}")
for tour in content["tours"].values():
    for key in tour:
        check(content["components"].get(key, {}).get("step"), f"tour step {key} has no text")

print(f"{checked} facts checked against {commit}, {len(errors)} wrong")
print("\n".join("- " + e for e in errors))
sys.exit(bool(errors))
