"""Typed YAML configuration. Unknown keys fail loudly so typos cannot pass silently."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    name: str
    revision: str
    load_in_4bit: bool = False


@dataclass(frozen=True)
class DataConfig:
    dataset: str
    revision: str
    train_size: int
    val_size: int
    test_size: int
    test_fraction: float = 0.03
    val_fraction: float = 0.03
    max_length_percentile: float = 99.5
    max_length_round_to: int = 8


@dataclass(frozen=True)
class LoraSettings:
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class TrainSettings:
    num_train_epochs: float
    max_steps: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    warmup_fraction: float
    lr_scheduler_type: str
    max_grad_norm: float
    optim: str
    logging_steps: int
    eval_steps: int
    save_steps: int
    save_total_limit: int
    dataloader_num_workers: int


@dataclass(frozen=True)
class EvalSettings:
    batch_size: int
    max_new_tokens: int
    num_databases: int
    rows_per_table: int
    sync_every: int


@dataclass(frozen=True)
class ShipSettings:
    merge: bool
    private: bool
    model_repo: str
    space_repo: str | None = None


@dataclass(frozen=True)
class ProjectConfig:
    run_name: str
    seed: int
    model: ModelConfig
    data: DataConfig
    lora: LoraSettings
    train: TrainSettings
    eval: EvalSettings
    ship: ShipSettings
    smoke: bool = False

    @property
    def data_subdir(self) -> str:
        return "data-smoke" if self.smoke else "data"

    @property
    def run_subdir(self) -> str:
        return f"runs/{self.run_name}"

    @property
    def checkpoint_repo(self) -> str:
        return f"{self.run_name}-checkpoints"

    def eval_name(self, which: str) -> str:
        return f"{self.run_name}__{which}"

    def eval_subdir(self, which: str) -> str:
        return f"evals/{self.eval_name(which)}"


def _build(cls, values: dict, section: str):
    known = {field.name for field in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys in '{section}': {sorted(unknown)}")
    try:
        return cls(**values)
    except TypeError as exc:
        raise ValueError(f"Invalid '{section}' section: {exc}") from exc


def config_from_dict(raw: dict) -> ProjectConfig:
    raw = dict(raw)
    lora = dict(raw["lora"])
    lora["target_modules"] = tuple(lora["target_modules"])
    return _build(
        ProjectConfig,
        {
            **raw,
            "model": _build(ModelConfig, raw["model"], "model"),
            "data": _build(DataConfig, raw["data"], "data"),
            "lora": _build(LoraSettings, lora, "lora"),
            "train": _build(TrainSettings, raw["train"], "train"),
            "eval": _build(EvalSettings, raw["eval"], "eval"),
            "ship": _build(ShipSettings, raw["ship"], "ship"),
        },
        "root",
    )


def apply_smoke(cfg: ProjectConfig) -> ProjectConfig:
    """Shrink a run to a few minutes. Every Hub repo gets a -smoke suffix and stays private."""
    return replace(
        cfg,
        smoke=True,
        run_name=f"{cfg.run_name}-smoke",
        data=replace(cfg.data, train_size=64, val_size=16, test_size=8),
        train=replace(
            cfg.train,
            max_steps=4,
            eval_steps=2,
            save_steps=2,
            logging_steps=1,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=1,
        ),
        eval=replace(cfg.eval, batch_size=4, max_new_tokens=64, sync_every=4),
        ship=replace(
            cfg.ship,
            private=True,
            model_repo=f"{cfg.ship.model_repo}-smoke",
            space_repo=None,
        ),
    )


def load_config(path: str | Path, *, smoke: bool = False) -> ProjectConfig:
    import yaml

    with open(path, encoding="utf-8") as handle:
        cfg = config_from_dict(yaml.safe_load(handle))
    return apply_smoke(cfg) if smoke else cfg
