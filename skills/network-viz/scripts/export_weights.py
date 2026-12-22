#!/usr/bin/env python3
"""Export trained checkpoints for the network page, and reference outputs to test the browser model.

Run with the Python of fibonacci_neural_sde, from that repo or one of its worktrees:

    .venv/bin/python <skill>/scripts/export_weights.py --config <skill>/data/checkpoints.json \
        --out <skill>/data/models.json --cases <scratch>/cases.json

A checkpoint is unpickled, which runs code: only use checkpoints made by the team.
"""
import argparse
import base64
import json
import pathlib
import sys
import types
from pathlib import Path

import numpy as np
import torch

# Checkpoints pickled by Python 3.13 refer to a module that 3.12 lacks (KI-T8).
if "pathlib._local" not in sys.modules:
    shim = types.ModuleType("pathlib._local")
    for name in ("Path", "PosixPath", "WindowsPath"):
        setattr(shim, name, getattr(pathlib, name))
    sys.modules["pathlib._local"] = shim

sys.path.insert(0, str(Path.cwd()))
from amgm.models.mlp import NeuralSDEMoE  # noqa: E402
from amgm.models.mlp_multi import NeuralSDEMoEMultiAsset  # noqa: E402

RATIOS = torch.tensor([0, .236, .382, .5, .618, .786, 1])


def load(entry):
    ckpt = torch.load(entry["path"], map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    cfg = {k: v for k, v in hp["model_cfg"].items() if k != "_target_"}
    joint = "Multi" in hp["model_cfg"]["_target_"]
    model = (NeuralSDEMoEMultiAsset if joint else NeuralSDEMoE)(**cfg)
    state = {k.removeprefix("model.").removeprefix("_orig_mod."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state)
    # The temperature in use is saved by the scheduler, not in the weights (KI-G7).
    scheduler = ckpt.get("temperature_scheduler") or {}
    model.gate_temperature = float(scheduler.get("applied_temperature", hp.get("gate_temperature_max", 1.0)))
    return model.eval(), hp, joint


def encode(t):
    data = t.detach().numpy().astype("<f4").tobytes()
    return {"shape": list(t.shape), "data": base64.b64encode(data).decode()}


def windows(n, length, rng):
    """Random walks with different volatility, scaled to [0, 1] like the training data."""
    x = np.cumsum(rng.normal(size=(n, length)) * rng.uniform(.3, 2, size=(n, 1)), axis=1)
    x[: n // 4, -30:] += np.linspace(0, 12, 30)
    x = (x - x.min(1, keepdims=True)) / np.ptp(x, axis=1, keepdims=True)
    return torch.tensor(x, dtype=torch.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path, help="also write inputs and PyTorch outputs for the parity test")
    a = p.parse_args()

    models, cases, rng = [], [], np.random.default_rng(0)
    for entry in json.loads(a.config.read_text()):
        model, hp, joint = load(entry)
        models.append({
            "id": entry["id"], "label": entry["label"], "joint": joint,
            "hidden": list(hp["model_cfg"]["hidden_sizes"]), "gate_inputs": model.gate_inputs,
            "feature_set": model.gate_feature_set, "temperature": model.gate_temperature,
            "regularizer": hp.get("gate_reg_mode", "entropy"),
            "n_assets": hp["model_cfg"].get("n_assets", 1),
            "parameters": sum(t.numel() for t in model.parameters()),
            "weights": {k: encode(v) for k, v in model.state_dict().items()},
        })
        n = models[-1]["n_assets"]
        x = windows(12 * n, 252, rng)
        with torch.no_grad():
            if joint:
                xj = x.view(12, n, 252).transpose(1, 2)
                mu, chol, pi = model(xj, xj[:, -1, :, None] - RATIOS)
                out = {"mu": mu, "chol": chol, "pi": pi, "R": model.correlation_matrix()}
                x = x.view(12, n, 252)
            else:
                mu, sigma, pi = model(x, x[:, -1:] - RATIOS)
                out = {"mu": mu[:, 0], "sigma": sigma[:, 0], "pi": pi}
        cases.append({"id": entry["id"], "x": x.tolist(), **{k: v.tolist() for k, v in out.items()}})
        print(f'{entry["id"]}: {models[-1]["parameters"]} parameters, T = {model.gate_temperature}')
    a.out.write_text(json.dumps(models, separators=(",", ":")) + "\n")
    if a.cases:
        a.cases.write_text(json.dumps(cases))


if __name__ == "__main__":
    main()
