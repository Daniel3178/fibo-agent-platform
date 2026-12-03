# Config-driven PyTorch Lightning model framework: engineering guide

> **Audience:** an LLM or coding agent that has to build, extend or reconfigure deep-learning models.
>
> **What this is:** a project-agnostic framework, with conventions and copy-paste templates for **PyTorch + Lightning + torchmetrics** projects. Configuration is Python with `_target_` dependency injection, the components are pluggable, and checkpoints are self-describing.
>
> **Verified:** all code in this document comes from a reference skeleton that was run end to end. That covers training, the CLI overrides, checkpoint round-trip, `fast_dev_run` for every config, and the contract tests. Versions used: Lightning 2.6, PyTorch 2.14, torchmetrics 1.9 and Python 3.12. The APIs used are stable across Lightning 2.x and PyTorch ≥ 2.2.
>
> **Provenance:** the patterns were generalised from the `fibonacci_neural_sde` research codebase, and that codebase's weak points (§13) were fixed. Nothing here depends on it. The example domain is probabilistic forecasting over sliding windows, but every layer is generic.

---

## 0. Rules of engagement (read first)

1. **Change config before code.** Hyperparameters, depth, width, the choice of block, the optimiser, the scheduler, the callbacks and the logger are all config. Write code only when a new *kind* of thing is needed.
2. **Keep the layers separate** (§1). Models never compute losses or log. Tasks (LightningModules) never define architecture. Scripts never contain model logic.
3. **Every component is built from a `{"_target_": Class, **kwargs}` spec** with `instantiate()`. Never hard-code a class in a script.
4. **Constructors take keyword-only arguments, with no `**kwargs` catch-alls.** An unknown config key must raise `TypeError` straight away.
5. **A checkpoint must be enough to rebuild the model**, with no script edits and no external config.
6. **One source of truth** for preprocessing, defaults and metric definitions. Duplicated logic will drift.
7. **Never disable the logger.** Select and compare models on the *pure objective* (`val/loss_main`), not on a loss that includes regularisers.
8. **Every new component gets a contract test.** Every config gets a `fast_dev_run` test (§12).
9. **Make one change per experiment, run ≥ 3 seeds, and record a manifest** (config, git SHA, library versions).

---

## 1. Architecture at a glance

```text
configs/<name>.py ──get_config()──▶ dict of specs ──instantiate()──▶ objects
                                          │
     ┌────────────────────────────────────┼──────────────────────────────────────┐
     ▼                                    ▼                                      ▼
LightningDataModule                 LightningModule ("task")                 Trainer + callbacks + logger
 ├─ Dataset (typed batch)            ├─ model: nn.Module (pure, typed output)   ├─ ModelCheckpoint / EarlyStopping
 ├─ features.make_inputs()  ◀────────┼─ objective: loss + Σ wᵢ·regularizerᵢ      ├─ LearningRateMonitor
 └─ split + DataLoaders              ├─ metrics: torchmetrics (per stage)       └─ CSV / TensorBoard logger
                                     ├─ configure_optimizers (from spec)
                                     └─ save_hyperparameters(serialisable cfg) ──▶ self-describing .ckpt
                                                                                   └─ load_task(ckpt) → inference
```

| Layer | Owns | Must not |
|---|---|---|
| **Config module** | every choice, plus derived values (dims, paths) | contain logic beyond simple arithmetic and composition |
| **Data** (`Dataset`, `LightningDataModule`, `features`) | I/O, preprocessing, splits, loaders, the batch type | know about models or losses |
| **Model** (`nn.Module`) | architecture, output constraints, its own sub-modules | compute losses, log, read files, call `.cuda()` |
| **Task** (`LightningModule`) | the objective, metrics, logging, optimisation, checkpoint extras | define layers |
| **Callbacks** | cross-cutting concerns such as diagnostics, checkpointing and early stopping | change training maths (unless that is their explicit purpose) |
| **Entry script** | building from config, the manifest, fit/validate/predict | contain component logic or hard-coded classes |

---

## 2. Library roles and best-practice boundaries

| Library | Role | Use it for | Avoid |
|---|---|---|---|
| **PyTorch** (`torch.nn`) | models and building blocks | `nn.Module`, `register_buffer` for non-trainable state, `nn.ModuleList` and `nn.ModuleDict` for collections, `torch.inference_mode()` at inference | Python lists of modules (their parameters are invisible), numpy inside `forward`, device-specific calls |
| **Lightning** (`lightning`) | the training engine | `LightningModule` (task), `LightningDataModule`, `Trainer`, callbacks, loggers, `seed_everything`, `save_hyperparameters`, `load_from_checkpoint` | manual training loops, manual `.to(device)`, `logger=False`, manual `optimizer.step()` (unless you use manual optimisation) |
| **torchmetrics** | stateful, distributed-safe metrics | `MetricCollection` held as module attributes, cloned per stage with `prefix=` | computing metrics with numpy in `*_epoch_end`, or sharing one metric object across stages |
| **polars / pandas / numpy** | raw-data preparation | vectorised feature and window building in polars, done once, then converting to tensors | per-row Python loops, recomputing features inside `__getitem__` when they could be precomputed |
| **pytest, ruff, black** | quality gates | contract, smoke, round-trip and override tests; lint at line length 120 | — |

Optional alternatives to the home-made config layer are covered in §4.7.

---

## 3. Project layout

```text
<repo>/
├── pyproject.toml                  # deps; package = <pkg>; [project.optional-dependencies] dev = [pytest, ruff]
├── <pkg>/                          # importable library code ONLY (stable dotted paths → checkpoints stay loadable)
│   ├── utils/config.py             # instantiate, resolve, to_serializable, apply_overrides, parse_cli_overrides
│   ├── utils/registry.py           # Registry for string-selected strategies
│   ├── data/features.py            # make_inputs(): THE preprocessing function (train + inference + analysis)
│   ├── data/datasets.py            # Dataset classes + typed batch NamedTuple
│   ├── data/datamodule.py          # LightningDataModule (setup, split, loaders)
│   ├── data/sources.py             # (optional) source loaders registry: local files, APIs, DBs
│   ├── models/blocks.py            # MLP, ResidualBlock, build_sequential, … (reusable)
│   ├── models/<family>.py          # full models with typed outputs
│   ├── tasks/objectives.py         # losses, REGULARIZERS registry, scalar schedules
│   ├── tasks/<task>.py             # LightningModule(s)
│   └── callbacks/                  # custom Lightning callbacks (diagnostics, exports)
├── configs/                        # experiment configs: one module per experiment, get_config() -> dict
│   ├── base.py
│   └── <variant>.py                # derives from base via apply_overrides / edits
├── train.py                        # generic entry: --config <name> --set a.b=c
├── tests/                          # contract, smoke, round-trip, override tests
└── outputs/                        # logs, checkpoints, manifests (git-ignored)
```

**Rule:** anything referenced by a `_target_` must live in `<pkg>/` or another installed package, never in a notebook or in `__main__`. Checkpoints store the dotted path. If you move or rename a class, add a migration (§9.3).

---

## 4. Configuration system

### 4.1 Principles

- **Config as Python.** It is type-checked by the IDE, it can compute derived values (`in_dim=WINDOW`), and it needs no extra dependency.
- **Dependency injection with `_target_`.** A spec is a dict holding a class or function (or its dotted-path string) plus its kwargs.
- **Shallow `instantiate`, and the owner builds its children.** A component that receives a nested spec instantiates it itself. This keeps nested specs serialisable in the owner's hyperparameters, and it gives each owner control over how and when its children are built.
- **Serialise before saving.** `to_serializable()` turns classes into dotted strings and `Path`s into `str`, so `save_hyperparameters` writes plain YAML/JSON.
- **Fail fast.** Constructors are keyword-only with no `**kwargs`, and overrides refuse unknown keys.

### 4.2 Config utilities (`<pkg>/utils/config.py`)

```python
"""Config utilities: `_target_` instantiation, serialisation and dotted overrides."""
from __future__ import annotations
import ast, copy, importlib
from pathlib import Path
from typing import Any, Mapping

TARGET = "_target_"

def resolve(target: str | type | Any) -> Any:
    """Turn "pkg.module.Name" into the object; pass classes/functions through."""
    if not isinstance(target, str):
        return target
    module_name, _, attr = target.rpartition(".")
    return getattr(importlib.import_module(module_name), attr)

def is_spec(obj: Any) -> bool:
    return isinstance(obj, Mapping) and TARGET in obj

def instantiate(spec: Mapping[str, Any] | None, /, **kwargs: Any) -> Any:
    """Shallow: build spec[_target_](**rest, **kwargs). Nested specs are passed through
    unchanged so that the owning component builds its own children."""
    if spec is None:
        return None
    spec = dict(spec)
    target = resolve(spec.pop(TARGET))
    spec.update(kwargs)              # call-site kwargs win (e.g. params=..., optimizer=...)
    return target(**spec)

def to_serializable(obj: Any) -> Any:
    """Classes/functions -> dotted strings, Paths -> str, recursively. Use before save_hyperparameters."""
    if isinstance(obj, Mapping):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, type) or callable(obj):
        return f"{obj.__module__}.{obj.__qualname__}"
    return obj

def apply_overrides(cfg: dict, overrides: Mapping[str, Any]) -> dict:
    """{"task.optimizer.lr": 3e-4} -> new cfg. Unknown keys raise, so typos fail fast."""
    cfg = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = cfg
        for p in parents:
            node = node[int(p)] if isinstance(node, list) else node[p]
        if isinstance(node, list):
            node[int(leaf)] = value
        elif leaf not in node:
            raise KeyError(f"Unknown config key: {dotted}")
        else:
            node[leaf] = value
    return cfg

def parse_cli_overrides(pairs: list[str]) -> dict[str, Any]:
    """["task.optimizer.lr=3e-4", "trainer.max_epochs=5"] -> {...}; values parsed as Python literals."""
    out = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            out[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            out[key] = raw
    return out
```

### 4.3 Anatomy of a config module (`configs/base.py`)

The top-level sections map one-to-one onto what the entry script builds. Those sections are `seed`, `data`, `task`, `trainer`, `callbacks` and `logger`.

```python
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from mypkg.data.datamodule import WindowDataModule
from mypkg.data.datasets import SyntheticSeriesDataset
from mypkg.data.features import NUM_FEATURES
from mypkg.models.blocks import MLP
from mypkg.models.forecasters import GaussianForecaster
from mypkg.tasks.forecasting import ForecastTask
from mypkg.tasks.objectives import GaussianNLL

WINDOW = 32                                     # derived values live in Python, not duplicated

def get_config() -> dict:
    return dict(
        seed=1,
        name="base",
        data=dict(
            _target_=WindowDataModule,
            dataset=dict(_target_=SyntheticSeriesDataset, n_series=16, length=256, window=WINDOW, seed=1),
            batch_size=128, val_fraction=0.2, gap=WINDOW, num_workers=0,
        ),
        task=dict(
            _target_=ForecastTask,
            model=dict(
                _target_=GaussianForecaster,
                encoder=dict(_target_=MLP, in_dim=WINDOW, hidden_sizes=[64, 32], activation="relu"),
                trunk_hidden=[32], num_features=NUM_FEATURES,
            ),
            loss=dict(_target_=GaussianNLL),
            optimizer=dict(_target_=torch.optim.AdamW, lr=1e-3, weight_decay=1e-4),
            lr_scheduler=dict(_target_=torch.optim.lr_scheduler.CosineAnnealingLR, T_max=20, interval="epoch"),
            regularizers=[],                    # [dict(name="<registered>", weight=0.1), ...]
            temperature_schedule=None,          # scalar schedule spec, or None
            compile=False,
        ),
        trainer=dict(max_epochs=20, accelerator="auto", devices=1, precision="32-true",
                     gradient_clip_val=1.0, log_every_n_steps=10, deterministic=False),
        callbacks=[
            dict(_target_=ModelCheckpoint, monitor="val/loss_main", mode="min", save_top_k=1, save_last=True,
                 filename="best-{epoch:02d}-{val/loss_main:.4f}", auto_insert_metric_name=False),
            dict(_target_=EarlyStopping, monitor="val/loss_main", mode="min", patience=5),
            dict(_target_=LearningRateMonitor, logging_interval="epoch"),
        ],
        logger=dict(_target_=CSVLogger, save_dir="outputs", name="base"),
    )
```

| Section | Built by | Notes |
|---|---|---|
| `seed` | `L.seed_everything(seed, workers=True)` | seeds Python, numpy, torch and DataLoader workers |
| `data` | `instantiate(cfg["data"])` → `LightningDataModule` | holds a nested `dataset` spec, which the DataModule builds in `setup()` |
| `task` | `instantiate(cfg["task"])` → `LightningModule` | nested `model`, `loss`, `optimizer`, `lr_scheduler` and so on, built by the task |
| `trainer` | `L.Trainer(**cfg["trainer"], logger=..., callbacks=...)` | plain kwargs with no `_target_` |
| `callbacks` | `[instantiate(c) for c in cfg["callbacks"]]` | add or remove behaviour without touching code |
| `logger` | `instantiate(cfg["logger"])` | CSV, TensorBoard, W&B, MLflow: swap the `_target_` |

### 4.4 Variants: derive, don't copy

```python
# configs/mixture.py
from torch import nn
from configs.base import WINDOW, get_config as base_config
from mypkg.data.features import NUM_FEATURES
from mypkg.models.blocks import ResidualBlock, build_sequential
from mypkg.models.forecasters import MixtureForecaster
from mypkg.tasks.objectives import CosineSchedule
from mypkg.utils.config import apply_overrides

def get_config() -> dict:
    cfg = apply_overrides(base_config(), {"name": "mixture", "logger.name": "mixture"})
    encoder = dict(_target_=build_sequential, out_dim=64, layers=[
        dict(_target_=nn.Linear, in_features=WINDOW, out_features=64),
        dict(_target_=ResidualBlock, dim=64, hidden=128),
        dict(_target_=ResidualBlock, dim=64, hidden=128),      # "add a layer" = add a line
    ])
    cfg["task"]["model"] = dict(_target_=MixtureForecaster, encoder=encoder,
                                num_features=NUM_FEATURES, num_experts=4)
    cfg["task"]["regularizers"] = [dict(name="gate_load_balance", weight=0.1)]
    cfg["task"]["temperature_schedule"] = dict(_target_=CosineSchedule, start=5.0, end=1.0,
                                               warmup_steps=20, decay_steps=100)
    return cfg
```

There are three ways to vary a run, from the most permanent to the most ad hoc:

| Mechanism | Use for | Example |
|---|---|---|
| **New config module** | a named, reviewable experiment | `configs/mixture.py` |
| **`apply_overrides` in code** | sweeps, benchmarks, notebooks | `for lr in (1e-3, 3e-4): main(apply_overrides(cfg, {"task.optimizer.lr": lr}))` |
| **CLI `--set`** | quick one-off runs | `python train.py --config mixture --set trainer.max_epochs=3 task.optimizer.lr=0.003` |

`apply_overrides` only replaces **existing** keys. To make a new knob overridable, add it to the base config first, with its default. That keeps one visible default per knob.

### 4.5 Rules for configurable constructors

```python
class Good(nn.Module):
    def __init__(self, *, in_dim: int, hidden_sizes: Sequence[int], dropout: float = 0.0): ...
    #              ^ keyword-only    ^ semantically important → required (no hidden default)
class Bad(nn.Module):
    def __init__(self, in_dim, hidden=64, **kwargs): ...   # typos in config are silently swallowed
```

- Make **important knobs required**. Give defaults only to settings that are truly incidental, such as `eps`. When the code and the config have different defaults for the same knob, runs end up in configurations nobody intended.
- **Never instantiate something nobody uses.** If a task ignores `loss_cfg`, do not put `loss_cfg` in its signature.
- **Compute derived values in the config**, for example `in_dim=WINDOW`. Alternatively, let the owner compute them from its children, as in `self.encoder.out_dim + num_features` (§6.1).

### 4.6 Self-describing checkpoints

Each task and DataModule calls `self.save_hyperparameters(to_serializable({...}))` with its **own** config. Lightning stores these as `hyper_parameters` and `datamodule_hyper_parameters` in the `.ckpt`, and also writes `hparams.yaml`. The task also adds `checkpoint["task_target"]` (§7.7). Together these allow `load_task(path)` with zero external information (§9.1).

Lightning merges the DataModule and task hparams into one `hparams.yaml`. Use distinct top-level names across the two, such as `dataset` vs `model`, or the logger raises an error on conflicting keys.

### 4.7 Alternatives: when to switch

| Option | Pros | Cons | Switch when |
|---|---|---|---|
| **This pattern** (Python config + `instantiate`) | zero dependencies, full tracebacks, IDE navigation, computed values | you maintain ~80 lines of utilities | default for research code |
| **LightningCLI** (`pip install "lightning[pytorch-extra]"`, which installs jsonargparse) | YAML/CLI generated from type hints, `class_path`/`init_args` (≈ `_target_`), `fit/validate/predict` subcommands, config saved automatically | needs full type hints, less freedom for computed values | the team prefers YAML or wants auto-generated CLIs |
| **Hydra + OmegaConf** | config groups, multirun sweeps, interpolation, the `_target_` convention (same name) | heavier, and tracebacks are wrapped by Hydra | many combinatorial config groups and sweep launchers |

Migration is mechanical. `_target_` specs map directly to Hydra, and to LightningCLI's `class_path`/`init_args`. Keep keyword-only, fully type-hinted constructors and either switch stays cheap.

---

## 5. Data layer

### 5.1 Typed batches and a single preprocessing function

```python
# <pkg>/data/features.py — THE preprocessing function. Training, inference, rollouts and analysis call it.
import torch
NUM_FEATURES = 3

def make_inputs(raw_x: torch.Tensor, raw_y: torch.Tensor | None = None):
    """raw_x (B, W) -> (x_norm (B, W), feats (B, F), y_norm (B, 1) | None, scale (B, 2))."""
    lo = raw_x.amin(dim=1, keepdim=True)
    rng = (raw_x.amax(dim=1, keepdim=True) - lo).clamp_min(1e-8)
    x = (raw_x - lo) / rng
    feats = torch.cat([x[:, -1:], x.mean(1, keepdim=True), x.std(1, keepdim=True)], dim=1)
    y = None if raw_y is None else (raw_y - lo) / rng
    return x, feats, y, torch.cat([lo, rng], dim=1)
```

```python
# <pkg>/data/datasets.py
from typing import NamedTuple
import torch
from torch.utils.data import Dataset
from mypkg.data.features import make_inputs

class WindowBatch(NamedTuple):          # default collate stacks NamedTuples field by field
    x: torch.Tensor        # (B, W)  normalised history
    feats: torch.Tensor    # (B, F)  engineered features
    y: torch.Tensor        # (B, 1)  normalised target
    scale: torch.Tensor    # (B, 2)  (min, range) to undo normalisation
    t_index: torch.Tensor  # (B,)    time index of the last observation (for chronological splits)

class SyntheticSeriesDataset(Dataset):
    """AR(1) series cut into stride-1 windows. Replace the source; keep the batch type."""
    def __init__(self, *, n_series: int, length: int, window: int, phi: float = 0.9, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        series = torch.zeros(n_series, length)
        for t in range(1, length):
            series[:, t] = phi * series[:, t - 1] + 0.1 * torch.randn(n_series, generator=g)
        xs, ys, ts = [], [], []
        for start in range(length - window):
            xs.append(series[:, start:start + window])
            ys.append(series[:, start + window:start + window + 1])
            ts.append(torch.full((n_series,), start + window - 1))
        raw_x, raw_y, self.t_index = torch.cat(xs), torch.cat(ys), torch.cat(ts)
        self.x, self.feats, self.y, self.scale = make_inputs(raw_x, raw_y)   # precompute once

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> WindowBatch:
        return WindowBatch(self.x[i], self.feats[i], self.y[i], self.scale[i], self.t_index[i])
```

Best practices:

- **Use a typed batch** (`NamedTuple` or `@dataclass`). Downstream code reads `batch.y`, never `batch[2]`. Non-tensor fields such as IDs and dates collate to lists.
- **Precompute features once**, as vectorised tensor or polars ops in `__init__` or a cached build step. `__getitem__` should only index.
- **Store the normalisation parameters** (`scale`) with each sample, so outputs can be mapped back to raw units.
- **Make `make_inputs` the only feature implementation.** Rollout and inference code calls it on rolling windows. If you change features, `NUM_FEATURES` changes and every config picks it up.
- For expensive builds, **cache the result by a hash of the dataset spec**: `sha256(json.dumps(to_serializable(spec), sort_keys=True))`. Write atomically (temp file + `os.replace`).

### 5.2 LightningDataModule

```python
# <pkg>/data/datamodule.py
from typing import Any, Mapping
import lightning as L
import torch
from torch.utils.data import DataLoader, Subset
from mypkg.utils.config import instantiate, to_serializable

def chronological_split(t_index: torch.Tensor, val_fraction: float, gap: int):
    """Train on t <= cut, validate on t > cut + gap (gap >= window length avoids overlap leakage)."""
    cut = torch.quantile(t_index.float(), 1.0 - val_fraction).item()
    train = torch.nonzero(t_index <= cut).flatten().tolist()
    val = torch.nonzero(t_index > cut + gap).flatten().tolist()
    return train, val

class WindowDataModule(L.LightningDataModule):
    def __init__(self, *, dataset: Mapping[str, Any], batch_size: int, val_fraction: float = 0.2,
                 gap: int = 0, num_workers: int = 0):
        super().__init__()
        self.save_hyperparameters(to_serializable(dict(
            dataset=dataset, batch_size=batch_size, val_fraction=val_fraction, gap=gap, num_workers=num_workers)))

    def setup(self, stage: str | None = None) -> None:
        if getattr(self, "full", None) is not None:
            return                                   # setup runs per stage; build once
        hp = self.hparams
        self.full = instantiate(hp.dataset)
        train_idx, val_idx = chronological_split(self.full.t_index, hp.val_fraction, hp.gap)
        self.train_set, self.val_set = Subset(self.full, train_idx), Subset(self.full, val_idx)

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        hp = self.hparams
        return DataLoader(ds, batch_size=hp.batch_size, shuffle=shuffle, num_workers=hp.num_workers,
                          persistent_workers=hp.num_workers > 0)

    def train_dataloader(self):   return self._loader(self.train_set, shuffle=True)
    def val_dataloader(self):     return self._loader(self.val_set, shuffle=False)
    def predict_dataloader(self): return self._loader(self.val_set, shuffle=False)
```

- **Splits belong to the DataModule and are configurable.** For time series or any overlapping samples, use a **chronological split with a gap** of at least the window length. Random splits of overlapping windows leak, which makes validation optimistic. Add `test_dataloader` for a held-out final period that you never tune on.
- Build in `setup()`, not `__init__`. Under multi-GPU (DDP), `setup` runs on every process. Use `prepare_data()` only for one-time downloads, and assign no state there.
- DataLoader settings: shuffle only for train. Set `persistent_workers=True` when `num_workers > 0`, and `pin_memory=True` on GPU. Seed shuffling through `seed_everything(..., workers=True)`.
- **Data sources:** if you have several raw sources (files, APIs, databases), put a `Registry("source")` or a small factory in `data/sources.py`. Each loader returns one agreed schema, for example a polars frame with `id`, `date` and `value`. The dataset spec then selects the source by name.

---

## 6. Model layer: flexible architecture

### 6.1 Model contract

```python
# <pkg>/models/forecasters.py
from typing import Any, Mapping, NamedTuple
import torch, torch.nn.functional as F
from torch import nn
from mypkg.models.blocks import MLP
from mypkg.utils.config import instantiate

class GaussianOutput(NamedTuple):
    mean: torch.Tensor   # (B, 1)
    scale: torch.Tensor  # (B, 1), strictly positive
    aux: dict            # optional extras (gate weights, attention maps, ...)

class GaussianForecaster(nn.Module):
    """encoder(x) ++ feats -> trunk -> (mean, softplus scale). Encoder is an injected spec."""
    def __init__(self, *, encoder: Mapping[str, Any], trunk_hidden: list[int], num_features: int,
                 min_scale: float = 1e-3):
        super().__init__()
        self.encoder = instantiate(encoder)                                   # owner builds its children
        self.trunk = MLP(in_dim=self.encoder.out_dim + num_features,          # sized from the child
                         hidden_sizes=trunk_hidden, activation="silu")
        self.mean_head = nn.Linear(self.trunk.out_dim, 1)
        self.scale_head = nn.Linear(self.trunk.out_dim, 1)
        self.min_scale = min_scale

    def forward(self, x: torch.Tensor, feats: torch.Tensor) -> GaussianOutput:
        h = self.trunk(torch.cat([self.encoder(x), feats], dim=-1))
        scale = F.softplus(self.scale_head(h)) + self.min_scale              # constraint in the model
        return GaussianOutput(self.mean_head(h), scale, {})
```

Every model must satisfy this contract:

| Requirement | Why |
|---|---|
| a **pure `nn.Module`**: no loss, logging, I/O or Lightning | reusable in tasks, rollouts, exports and tests |
| a **typed output** (`NamedTuple`), with model-specific extras in `aux` | consumers use names, so adding outputs breaks nothing |
| **output constraints inside the model** (`softplus` + floor, `softmax`, `tanh`·bound) | every consumer, including inference, gets valid values |
| **every block exposes `out_dim`** | owners size the next layer, so no dimension arithmetic is duplicated in the config |
| **runtime state in `register_buffer`**, such as temperatures or running statistics | it is saved in `state_dict`, moves with `.to(device)` and survives checkpoint reload |
| **device-agnostic**: create tensors with `x.new_zeros`, `torch.zeros(..., device=x.device)` | the Trainer moves the model, so it runs on CPU, GPU or MPS unchanged |
| **batch-independent per sample**: be wary of `BatchNorm` when inference batches are tiny or autoregressive | inference behaves the same as training |

### 6.2 Building blocks (`<pkg>/models/blocks.py`)

```python
from typing import Any, Mapping, Sequence
import torch
from torch import nn
from mypkg.utils.config import instantiate, is_spec

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}
NORMS = {None: None, "layer": nn.LayerNorm, "batch": nn.BatchNorm1d}

class MLP(nn.Module):
    """Depth and width come from `hidden_sizes`, so adding a layer is a config change."""
    def __init__(self, *, in_dim: int, hidden_sizes: Sequence[int], out_dim: int | None = None,
                 activation: str = "relu", norm: str | None = None, dropout: float = 0.0):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(d, h))
            if NORMS[norm] is not None:
                layers.append(NORMS[norm](h))
            layers += [ACTIVATIONS[activation](), nn.Dropout(dropout)]
            d = h
        if out_dim is not None:
            layers.append(nn.Linear(d, out_dim)); d = out_dim
        self.net, self.out_dim = nn.Sequential(*layers), d

    def forward(self, x): return self.net(x)

class ResidualBlock(nn.Module):
    def __init__(self, *, dim: int, hidden: int, activation: str = "silu", dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, hidden), ACTIVATIONS[activation](), nn.Dropout(dropout),
                                nn.Linear(hidden, dim))
        self.out_dim = dim

    def forward(self, x): return x + self.ff(self.norm(x))

def build_sequential(*, layers: Sequence[Mapping[str, Any]], out_dim: int) -> nn.Sequential:
    """Maximum flexibility: a list of {_target_: nn.Linear, ...} specs -> nn.Sequential.
    `out_dim` is declared (not inferred) so downstream heads can size themselves."""
    seq = nn.Sequential(*[instantiate(s) if is_spec(s) else s for s in layers])
    seq.out_dim = out_dim
    return seq
```

### 6.3 How to add layers or change the architecture (from least to most code)

| Level | Change | Example | Code needed |
|---|---|---|---|
| 1. **Hyperparameter** | depth, width, activation, norm, dropout | `hidden_sizes=[64, 32]` → `[128, 64, 32]`; `norm="layer"` | none |
| 2. **Swap a block** | a different encoder or head class | `encoder=dict(_target_=MLP, ...)` → `dict(_target_=GRUEncoder, ...)` | none, if the block exists |
| 3. **Layer list** | free-form stacks of any `nn` modules or blocks | `build_sequential(layers=[Linear, ResidualBlock, ResidualBlock], out_dim=64)` | none |
| 4. **New block** | a new layer type (attention, conv, gating) | write `class MyBlock(nn.Module)` with keyword-only init and `out_dim`, then reference it | one class plus a contract test |
| 5. **New model family** | different outputs or inputs | a new `nn.Module` with a new output `NamedTuple`, and possibly a new task | a model, plus a task if the objective changes |

A gated model shows that levels 2–4 compose. This one was tested together with the variant config in §4.4:

```python
class MixtureForecaster(nn.Module):
    """K experts + softmax gate, moment-mixed. Temperature is a buffer so it is checkpointed."""
    def __init__(self, *, encoder: Mapping[str, Any], num_features: int, num_experts: int = 3,
                 expert_hidden: int = 32, min_scale: float = 1e-3):
        super().__init__()
        self.encoder = instantiate(encoder)
        d = self.encoder.out_dim + num_features
        self.gate = nn.Linear(d, num_experts)
        self.experts = nn.ModuleList(                                    # ModuleList, not list
            nn.Sequential(nn.Linear(d, expert_hidden), nn.SiLU(), nn.Linear(expert_hidden, 2))
            for _ in range(num_experts))
        self.register_buffer("temperature", torch.tensor(1.0))
        self.min_scale = min_scale

    def forward(self, x, feats) -> GaussianOutput:
        h = torch.cat([self.encoder(x), feats], dim=-1)
        pi = torch.softmax(self.gate(h) / self.temperature, dim=-1)                  # (B, K)
        out = torch.stack([e(h) for e in self.experts], dim=1)                      # (B, K, 2)
        mu_k, sd_k = out[..., 0], F.softplus(out[..., 1]) + self.min_scale
        mean = (pi * mu_k).sum(-1, keepdim=True)
        var = (pi * (sd_k ** 2 + (mu_k - mean) ** 2)).sum(-1, keepdim=True)        # law of total variance
        return GaussianOutput(mean, var.sqrt(), {"gate": pi})
```

Notes on flexibility:

- **Declared dims vs lazy modules.** `nn.LazyLinear` infers `in_features` on the first forward pass, but parameters must be materialised before the optimiser is built and before a checkpoint is loaded. Lightning does not run that dummy forward pass for you. The `out_dim` convention is more explicit and avoids the issue.
- **Number of experts or heads:** make it a config value and use `nn.ModuleList`. Never hard-code three named attributes. Consumers should read `aux["gate"].shape[-1]` and must not assume K.
- **Weight init:** if you need a custom init, put it in a method of the block (`reset_parameters`) called at the end of `__init__`, so loading a checkpoint overrides it naturally.

---

## 7. Task layer: the LightningModule

### 7.1 Template

```python
# <pkg>/tasks/forecasting.py
from typing import Any, Mapping, Sequence
import lightning as L
import torch
from torchmetrics import MeanAbsoluteError, MeanSquaredError, MetricCollection
from mypkg.tasks.objectives import REGULARIZERS
from mypkg.utils.config import instantiate, to_serializable

SCHEDULER_KEYS = ("interval", "frequency", "monitor")      # Lightning lr_scheduler dict keys

class ForecastTask(L.LightningModule):
    def __init__(self, *, model: Mapping[str, Any], loss: Mapping[str, Any], optimizer: Mapping[str, Any],
                 lr_scheduler: Mapping[str, Any] | None = None,
                 regularizers: Sequence[Mapping[str, Any]] = (),
                 temperature_schedule: Mapping[str, Any] | None = None,
                 compile: bool = False):
        super().__init__()
        # 1) persist the *config* (strings only) -> checkpoint is self-describing
        self.save_hyperparameters(to_serializable(dict(
            model=model, loss=loss, optimizer=optimizer, lr_scheduler=lr_scheduler,
            regularizers=list(regularizers), temperature_schedule=temperature_schedule, compile=compile)))
        # 2) build children from config
        self.model = instantiate(model)
        self.loss_fn = instantiate(loss)
        self.regs = [(r["name"], REGULARIZERS.get(r["name"]), float(r["weight"])) for r in regularizers]
        self.temperature_schedule = instantiate(temperature_schedule)
        if compile:
            self.model.compile()        # in-place: state_dict keys unchanged (no "_orig_mod." prefix)
        # 3) metrics are modules: one collection per stage, never shared
        metrics = MetricCollection({"mae": MeanAbsoluteError(), "mse": MeanSquaredError()})
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")

    def forward(self, x, feats):
        return self.model(x, feats)

    def _shared_step(self, batch) -> dict[str, torch.Tensor]:
        output = self(batch.x, batch.feats)
        terms = {"loss_main": self.loss_fn(output, batch)}
        for name, fn, weight in self.regs:
            terms[f"reg_{name}"] = weight * fn(output, batch)
        terms["loss"] = sum(terms.values())
        return {"output": output, **terms}

    def _log_terms(self, stage: str, out: dict, batch_size: int) -> None:
        scalars = {f"{stage}/{k}": v for k, v in out.items() if k.startswith(("loss", "reg_"))}
        self.log_dict(scalars, on_step=stage == "train", on_epoch=True, batch_size=batch_size)

    def training_step(self, batch, batch_idx):
        if self.temperature_schedule is not None and hasattr(self.model, "temperature"):
            self.model.temperature.fill_(self.temperature_schedule(self.global_step))
            self.log("train/temperature", self.model.temperature, batch_size=len(batch.y))
        out = self._shared_step(batch)
        self.train_metrics.update(out["output"].mean, batch.y)
        self._log_terms("train", out, len(batch.y))
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True, batch_size=len(batch.y))
        return out["loss"]

    def validation_step(self, batch, batch_idx):
        out = self._shared_step(batch)
        self.val_metrics.update(out["output"].mean, batch.y)
        self._log_terms("val", out, len(batch.y))
        self.log_dict(self.val_metrics, on_step=False, on_epoch=True, batch_size=len(batch.y))

    def predict_step(self, batch, batch_idx):
        output = self(batch.x, batch.feats)
        return {"mean": output.mean, "scale": output.scale, "y": batch.y, **output.aux}

    def configure_optimizers(self):
        optimizer = instantiate(self.hparams.optimizer, params=self.parameters())
        if self.hparams.lr_scheduler is None:
            return optimizer
        spec = dict(self.hparams.lr_scheduler)
        lightning_opts = {k: spec.pop(k) for k in SCHEDULER_KEYS if k in spec}
        scheduler = instantiate(spec, optimizer=optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, **lightning_opts}}

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["task_target"] = f"{type(self).__module__}.{type(self).__qualname__}"
```

### 7.2 Objectives: losses, regularisers, schedules (`<pkg>/tasks/objectives.py`)

```python
import math
import torch, torch.nn.functional as F
from mypkg.utils.registry import Registry

REGULARIZERS: Registry = Registry("regularizer")

class GaussianNLL(torch.nn.Module):                      # losses: (output, batch) -> scalar
    def forward(self, output, batch) -> torch.Tensor:
        return F.gaussian_nll_loss(output.mean, batch.y, output.scale ** 2, full=False)

@REGULARIZERS.register("gate_load_balance")             # regularisers: same signature, selected by name
def gate_load_balance(output, batch) -> torch.Tensor:
    """KL(mean gate || uniform); zero for models without a gate."""
    pi = output.aux.get("gate")
    if pi is None:
        return output.mean.new_zeros(())
    pbar = pi.mean(0)
    return torch.sum(pbar * (torch.log(pbar + 1e-8) + math.log(pi.shape[-1])))

class CosineSchedule:
    """Stateless scalar schedule: value(step). Driven by trainer.global_step, so resume is exact."""
    def __init__(self, *, start: float, end: float, warmup_steps: int = 0, decay_steps: int = 0):
        self.start, self.end, self.warmup, self.decay = start, end, warmup_steps, decay_steps

    def __call__(self, step: int) -> float:
        """Hold `start` for warmup_steps, cosine to `end` over decay_steps, then hold `end`."""
        if step < self.warmup:
            return self.start
        if self.decay <= 0:
            return self.end
        p = min(1.0, (step - self.warmup) / self.decay)
        return self.end + (self.start - self.end) * 0.5 * (1 + math.cos(math.pi * p))
```

```python
# <pkg>/utils/registry.py
from typing import Callable, Generic, TypeVar
T = TypeVar("T")

class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind, self._items = kind, {}
    def register(self, name: str) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            if name in self._items:
                raise KeyError(f"{self.kind} {name!r} already registered")
            self._items[name] = obj
            return obj
        return deco
    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"Unknown {self.kind} {name!r}; choose from {sorted(self._items)}") from None
    def names(self) -> list[str]:
        return sorted(self._items)
```

**`_target_` or registry?** Use `_target_` for components with constructor parameters: models, blocks, losses, optimisers, callbacks. Use a registry for families of interchangeable functions with one signature that you select by short name, such as regularisers, data sources or augmentations. The registry gives a readable error that lists the valid choices.

### 7.3 Logging best practices

- **Use namespaced keys:** `train/…`, `val/…`, `test/…`. Lightning appends `_step` and `_epoch` when both are on.
- **Log the objective in parts:** `loss_main` (the pure likelihood or error), each `reg_*`, and the total `loss`. Checkpoint, early-stop and compare on `val/loss_main`. The total depends on regulariser weights, so it is not comparable across runs.
- Pass **`batch_size=`** to `self.log` and `self.log_dict` for custom batch types. Otherwise Lightning has to guess the batch size for epoch averaging.
- For metrics, call `metric.update(...)`, then `self.log_dict(metric_collection, on_epoch=True)`. Lightning calls `compute()` and `reset()` at epoch end. Under DDP, add `sync_dist=True` for plain tensors. torchmetrics objects synchronise themselves.
- Use `prog_bar=True` for one or two keys only.

### 7.4 Optimisers and schedulers

- `optimizer` is a spec. The task injects `params=` at build time. For per-group settings, such as no weight decay on norms and biases, build parameter groups in `configure_optimizers` and pass them as `params`.
- `lr_scheduler` is a spec plus Lightning keys (`interval: "epoch"|"step"`, `frequency`, `monitor`). The template strips those keys before instantiating. `ReduceLROnPlateau` needs `monitor="val/loss_main"`.
- **Scalar schedules for non-optimiser values** (regulariser weights, temperatures, teacher forcing): make them **pure functions of `self.global_step`**. Stateful counters drift on resume and need checkpoint plumbing. `global_step` is restored by Lightning automatically.

### 7.5 `torch.compile`

Use `self.model.compile()`, the in-place `nn.Module.compile` (PyTorch ≥ 2.2). It keeps `state_dict` keys unchanged, so checkpoints load into uncompiled models. Avoid `self.model = torch.compile(self.model)`: it wraps the module in an `OptimizedModule`, prefixes the keys with `_orig_mod.` and hides attributes. Keep it switchable from config (`compile=False`), because compilation needs a working C++ toolchain on some platforms.

### 7.6 Hyperparameters

Pass an **explicit serialised dict** to `save_hyperparameters(...)`. Do not rely on Lightning's frame inspection after you have mutated locals. `self.hparams.<key>` is then the single place that `configure_optimizers` and later code read from.

### 7.7 Checkpoint hooks

Use `on_save_checkpoint(checkpoint)` and `on_load_checkpoint(checkpoint)` only for things that are **not** module state: the task class path (above), schema versions and key migrations (§9.3). Module state belongs in parameters and buffers, so it is saved for free.

---

## 8. Trainer, callbacks and loggers

### 8.1 Trainer flags worth putting in config

| Flag | Recommended | Purpose |
|---|---|---|
| `accelerator`, `devices` | `"auto"`, `1` (or `"auto"`) | hardware-agnostic; never hard-code `"cpu"` in a script |
| `precision` | `"32-true"`; `"bf16-mixed"` on modern GPUs | speed and memory |
| `max_epochs` / `max_steps` | config | budget |
| `gradient_clip_val` | `1.0` for NLL/likelihood losses | stability |
| `accumulate_grad_batches` | 1+ | a larger effective batch size |
| `deterministic` | `True` for final runs | reproducibility (uses deterministic kernels, which are slower) |
| `log_every_n_steps` | ≤ the number of batches per epoch | avoids "too few steps" warnings |
| `fast_dev_run` / `overfit_batches` / `limit_train_batches` | in tests and debugging only | smoke tests and the overfit check (§12) |
| `val_check_interval`, `check_val_every_n_epoch` | config | validation cadence |

### 8.2 Callbacks

- **`ModelCheckpoint`:** `monitor="val/loss_main"`, `mode="min"`, `save_last=True` (needed for exact resume), `save_top_k=1..3`. With `/` in metric names, set `auto_insert_metric_name=False` and write the metric into `filename` yourself (template above).
- **`EarlyStopping`:** monitor the same pure metric.
- **`LearningRateMonitor`:** logs the LR of each optimiser group.
- **Custom diagnostics callbacks** go in `<pkg>/callbacks/`. They must be **read-only**: `detach().cpu()` anything they keep. Register `register_forward_hook`s in `on_fit_start` and remove them in `on_fit_end`, `on_exception` and `teardown`. Write artefacts under `trainer.log_dir`. Add them to the config's `callbacks` list. Never hard-wire them into the script behind flags.

### 8.3 Loggers

**Always keep a logger.** `CSVLogger` needs no dependencies. `TensorBoardLogger`, `WandbLogger` and `MLFlowLogger` are a `_target_` swap away. The logger's `log_dir` (`<save_dir>/<name>/version_<n>/`) is the run folder: checkpoints, `hparams.yaml`, `metrics.csv` and your manifest all go there.

### 8.4 Entry script (`train.py`)

```python
"""python train.py --config base [--set task.optimizer.lr=3e-4 trainer.max_epochs=5]"""
import argparse, importlib, json, platform, subprocess
from pathlib import Path
import lightning as L
import torch
from mypkg.utils.config import apply_overrides, instantiate, parse_cli_overrides, resolve, to_serializable

def load_config(name: str, overrides: dict | None = None) -> dict:
    cfg = importlib.import_module(f"configs.{name}").get_config()
    return apply_overrides(cfg, overrides or {})

def write_manifest(log_dir: Path, cfg: dict) -> None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        sha = ""
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(dict(
        config=to_serializable(cfg), git_sha=sha, python=platform.python_version(),
        torch=torch.__version__, lightning=L.__version__), indent=2))

def build(cfg: dict):
    L.seed_everything(cfg["seed"], workers=True)
    datamodule = instantiate(cfg["data"])
    task = instantiate(cfg["task"])
    logger = instantiate(cfg["logger"])
    callbacks = [instantiate(c) for c in cfg["callbacks"]]
    trainer = L.Trainer(**cfg["trainer"], logger=logger, callbacks=callbacks)
    return datamodule, task, trainer

def load_task(ckpt_path, **overrides):
    """Rebuild any task from its checkpoint alone (class path + hparams are stored inside)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return resolve(ckpt["task_target"]).load_from_checkpoint(ckpt_path, map_location="cpu", **overrides)

def main(cfg: dict):
    datamodule, task, trainer = build(cfg)
    write_manifest(Path(trainer.logger.log_dir), cfg)
    trainer.fit(task, datamodule=datamodule)
    best = trainer.checkpoint_callback.best_model_path
    return trainer.validate(task, datamodule=datamodule, ckpt_path=best), best

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="module name under configs/")
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. task.optimizer.lr=3e-4")
    args = p.parse_args()
    print(main(load_config(args.config, parse_cli_overrides(args.set))))
```

Each run produces this folder:

```text
outputs/<name>/version_<n>/
├── config.json      # full experiment config + git SHA + versions (manifest)
├── hparams.yaml     # task + datamodule hparams (written by Lightning)
├── metrics.csv      # every logged metric
└── checkpoints/{best-XX-<metric>.ckpt, last.ckpt}
```

To resume, pass `trainer.fit(task, datamodule=dm, ckpt_path=".../last.ckpt")`. This restores the optimiser, the LR scheduler, the loops and `global_step`, and therefore the scalar schedules as well.

---

## 9. Checkpoints and inference

### 9.1 Loading

```python
task = load_task("outputs/mixture/version_0/checkpoints/best-02--1.1016.ckpt").eval()
with torch.inference_mode():
    x, feats, _, scale = make_inputs(raw_window)        # SAME preprocessing as training
    out = task(x, feats)
    mean_raw = out.mean * scale[:, 1:] + scale[:, :1]   # back to raw units
```

- `load_from_checkpoint` is a **classmethod**: call it on the class. It returns a new instance with the saved hparams. Keyword overrides are passed to `__init__`.
- Weights load with `strict=True` by default. Keep it that way, because silent partial loads hide bugs.
- Inference code **imports `make_inputs`**. It never re-implements preprocessing.

### 9.2 Autoregressive rollouts and simulation

Run them inside `torch.inference_mode()`. Each step:

1. append the new value;
2. re-run `make_inputs` on the rolling raw window;
3. call the model and sample;
4. de-normalise.

Use a dedicated `torch.Generator` for reproducible sampling, and keep rollout code in `<pkg>/` so tests can reach it.

### 9.3 Evolving models without breaking old checkpoints

- If you rename a parameter or sub-module, migrate keys in `on_load_checkpoint(checkpoint)` by rewriting `checkpoint["state_dict"]` in place.
- If you add a constructor argument, give it a default, or migrate `checkpoint["hyper_parameters"]` in the same hook. Otherwise old checkpoints cannot be rebuilt.
- If you move a class, keep a re-export at the old dotted path, or add an alias table to `resolve`.
- Add a `schema_version` to `on_save_checkpoint` when migrations accumulate.

---

## 10. Extension recipes (checklists)

**Add a layer or change depth or width.** This is config only (§6.3, levels 1–3):

1. Edit `hidden_sizes` or the `layers` list in the config, or swap the block `_target_`.
2. Run `test_every_config_builds_and_honours_contract`.

**Add a new block:**

1. Add the class to `<pkg>/models/blocks.py` with keyword-only `__init__`, an `out_dim` attribute, and no `**kwargs`.
2. Add a unit test for the output shape and gradient flow (`loss.backward()` leaves non-None grads).
3. Reference it from a config.

**Add a new model:**

1. Add an `nn.Module` in `<pkg>/models/<family>.py` that returns the existing output `NamedTuple`, or a new one with extras in `aux`.
2. Create `configs/<name>.py` by deriving from `base` and replacing `task.model`.
3. If possible, run a **recovery test** on synthetic data with known ground truth, and an **overfit test** (`Trainer(overfit_batches=1)` drives `loss_main` down).
4. Train with `python train.py --config <name>` and compare `val/loss_main` against the baseline across ≥ 3 seeds.

**Add a loss or regulariser:**

1. A loss is an `nn.Module` with `forward(output, batch)`. Reference it with `task.loss._target_`.
2. A regulariser is a function `(output, batch) -> scalar`, registered with `@REGULARIZERS.register("name")` and enabled with `task.regularizers=[dict(name=..., weight=...)]`.
3. It is logged automatically as `{stage}/reg_<name>`. `loss_main` stays pure.

**Add a metric:**

1. Add it to the `MetricCollection` in the task, or make the collection a config spec. For example, `metrics=dict(mae=dict(_target_=MeanAbsoluteError))` instantiated in the task.
2. For a custom metric, subclass `torchmetrics.Metric` with `add_state(..., dist_reduce_fx="sum")`, `update` and `compute`.

**Add a dataset or data source:**

1. Write a new `Dataset` that returns the **same batch type**, or a new loader in the source registry.
2. Reference it through `data.dataset._target_`.
3. Keep `make_inputs` the only preprocessing path.

**Add a new task family** (classification, multi-horizon, …):

1. Write a new `LightningModule` in `<pkg>/tasks/` following §7.1: config kwargs, then serialised `save_hyperparameters`, then `instantiate` the children, metrics per stage, `configure_optimizers` from the spec, and `task_target`.
2. Write a new base config.
3. `train.py`, `load_task` and the tests work unchanged.

**Add a diagnostic:**

1. Write a read-only `Callback` in `<pkg>/callbacks/`, following §8.2.
2. Add it to the config's `callbacks` list.

**Run a sweep:** loop over `apply_overrides(base, {...})` and call `main(cfg)` with a distinct `logger.name` per variant. Collect `metrics.csv` and `config.json` from each run folder.

---

## 11. Experiment management and reproducibility

- `L.seed_everything(seed, workers=True)`. Set `trainer.deterministic=True` for final numbers.
- Report **mean ± std over ≥ 3 seeds**. A single seed is anecdotal.
- **Change one thing per comparison.** Variants derive from one base config, so every difference is visible in the variant's code.
- Every run folder holds `config.json` (with git SHA and versions), `hparams.yaml`, `metrics.csv` and checkpoints. Nothing about a run should depend on memory or terminal scroll-back.
- Keep raw data, caches and outputs out of git. Commit configs and code.

---

## 12. Testing and quality gates

The following file was run against the reference skeleton, and every test passed. Parametrising over config modules means a new config is tested automatically.

```python
# tests/test_framework.py
import pkgutil
import lightning as L
import pytest
import torch
import configs
from mypkg.data.features import NUM_FEATURES
from mypkg.utils.config import apply_overrides, instantiate
from train import build, load_config, load_task

CONFIGS = [m.name for m in pkgutil.iter_modules(configs.__path__)]

@pytest.mark.parametrize("name", CONFIGS)
def test_every_config_builds_and_honours_contract(name):
    model = instantiate(load_config(name)["task"]["model"])
    out = model(torch.rand(4, 32), torch.rand(4, NUM_FEATURES))
    assert out.mean.shape == (4, 1) and out.scale.shape == (4, 1) and (out.scale > 0).all()

@pytest.mark.parametrize("name", CONFIGS)
def test_fast_dev_run(name, tmp_path):
    cfg = apply_overrides(load_config(name), {"logger.save_dir": str(tmp_path)})
    datamodule, task, _ = build(cfg)
    L.Trainer(fast_dev_run=True, logger=False, enable_checkpointing=False).fit(task, datamodule=datamodule)

def test_checkpoint_round_trip(tmp_path):
    cfg = apply_overrides(load_config("mixture"), {"logger.save_dir": str(tmp_path), "trainer.max_epochs": 2})
    datamodule, task, trainer = build(cfg)
    trainer.fit(task, datamodule=datamodule)
    restored = load_task(trainer.checkpoint_callback.last_model_path).eval()   # last == in-memory state
    task.eval()
    x, f = torch.rand(8, 32), torch.rand(8, NUM_FEATURES)
    with torch.inference_mode():
        assert torch.allclose(restored(x, f).mean, task(x, f).mean)
    assert restored.model.temperature.item() == pytest.approx(task.model.temperature.item())  # buffer persisted
    assert restored.model.temperature.item() != 1.0                                          # schedule applied

def test_overrides_reject_typos():
    with pytest.raises(KeyError):
        apply_overrides(load_config("base"), {"task.optimizer.learning_rate": 1e-3})
```

| Test type | Catches |
|---|---|
| contract (shapes, constraints) per config | broken wiring, dimension mismatches, invalid outputs |
| `fast_dev_run` per config | runtime errors in any step, logging or optimiser config |
| checkpoint round-trip | non-serialisable hparams, state outside `state_dict`, broken `load_task` |
| override typo | silent misconfiguration |
| overfit (`overfit_batches=1`, assert the loss falls) | a model or loss that cannot learn |
| synthetic recovery (known ground truth) | biased objectives or estimators |
| preprocessing parity (dataset output equals `make_inputs` on the raw window) | train/inference skew |

Run `ruff check .`, `black --check .` (line length 120) and `pytest -q` in CI. Type-hint public constructors, since that is also a prerequisite for LightningCLI.

---

## 13. Anti-patterns and their fixes

| Anti-pattern | Consequence | Fix in this framework |
|---|---|---|
| A script imports and builds one fixed task or model class | every new model needs script edits | `_target_` in config, plus `task_target` in the checkpoint and `load_task` |
| `Trainer(logger=False)` | metrics are lost and runs cannot be compared afterwards | always keep a logger (CSV at minimum) |
| Checkpointing on a total loss that includes regularisers | model selection is biased by regulariser weights | log `loss_main` separately and monitor it |
| Preprocessing re-implemented in training, inference and analysis | silent train/inference skew | a single `make_inputs`, imported everywhere |
| Random split over overlapping windows or time series | leaking, optimistic validation | a chronological split with a gap, plus a held-out test period |
| Constructor `**kwargs` catch-alls, or config keys that are instantiated but unused | typos and dead settings go unnoticed | keyword-only signatures, and only the sections a component uses |
| Different defaults in code and config | runs differ from what the config shows | required args for important knobs, with defaults only in the base config |
| Runtime state kept in Python attributes or stateful counters | lost or wrong after reload or resume | `register_buffer`, and schedules as functions of `global_step` |
| `torch.compile` wrapper assigned to the attribute | `_orig_mod.` key prefixes and migration hacks | `module.compile()` in place |
| Positional output tuples (`out[2]`) | adding an output breaks consumers | `NamedTuple` outputs with an `aux` dict |
| Fixed counts of named sub-modules (expert1, expert2, …) | the structure cannot be configured | `nn.ModuleList` sized from config |
| Hard-coded paths or run names inside scripts | runs collide, and outputs land in the wrong place | the logger's `save_dir`/`name` from config, with the run folder from `logger.log_dir` |
| Diagnostics hard-wired into the training script behind flags | the script grows without bound | read-only callbacks listed in the config |
| A single seed and several changes at once | conclusions do not replicate | one change per variant and ≥ 3 seeds |

---

## 14. Quick reference

| I want to… | Touch |
|---|---|
| change depth, width, activation, dropout | the config (`hidden_sizes`, `activation`, …) |
| stack different layers | the config `layers=[...]` with `build_sequential` |
| create a new layer type | `<pkg>/models/blocks.py` (one class) |
| create a new model | `<pkg>/models/<family>.py` plus `configs/<name>.py` |
| change the loss or add a regulariser | `<pkg>/tasks/objectives.py` plus config |
| change the optimiser or scheduler | the config `task.optimizer` / `task.lr_scheduler` |
| change the split, batch size or workers | the config `data.*` |
| change the training budget, precision or hardware | the config `trainer.*` |
| add checkpointing, early stopping or a diagnostic | the config `callbacks` (plus `<pkg>/callbacks/` for new ones) |
| switch the experiment tracker | the config `logger._target_` |
| run a variant from the CLI | `python train.py --config <name> --set a.b=value` |
| load a model for inference | `load_task(ckpt).eval()` + `torch.inference_mode()` + `make_inputs` |
| add a new task type | `<pkg>/tasks/<task>.py` following §7.1, plus a base config |
