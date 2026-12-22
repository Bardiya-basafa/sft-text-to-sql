# Chapter 19: YAML and `config.py`

**Runs on:** your laptop.

## Why settings live in their own file

A training run has dozens of settings. If they were scattered through the code, then to try a new learning rate, you'd
hunt through files and risk breaking something. And comparing two runs would mean comparing code.

So settings go in a plain file, and the code reads them. Running the bonus model is then just a different file.

## YAML

**YAML** is a format for settings that people can read. It's like a Python dictionary without most of the punctuation.

**Try it.** Make `labs/lab_yaml.py`:

```python
import yaml

text = """
run_name: my-run        # a comment
seed: 42
learning_rate: 0.0002
smoke: false
space_repo: null
modules: [q_proj, k_proj]
other_list:
  - a
  - b
model:
  name: Qwen/Qwen2.5-0.5B-Instruct
  load_in_4bit: true
"""

data = yaml.safe_load(text)
print(data)
for key, value in data.items():
    print(f"{key}: {value!r} ({type(value).__name__})")
```

Run it with `python -m labs.lab_yaml`.

The rules:

| YAML | Becomes in Python |
|---|---|
| `key: value` | A dict entry |
| Indented keys | A nested dict |
| `[a, b]` or lines starting with `- ` | A list |
| `42` | `int` |
| `0.0002` | `float` |
| `true`, `false` | `True`, `False` |
| `null` | `None` |
| Anything else | `str` |
| `# ...` | A comment |

Indentation counts, and tabs aren't allowed. Use spaces.

`safe_load` only builds plain data. The unsafe alternative can run code hidden in the file. So always use `safe_load`.

### A nasty trap

**Break it.** Add this to your lab:

```python
print(yaml.safe_load("lr: 2e-4"))
print(yaml.safe_load("lr: 2.0e-4"))
print(yaml.safe_load("lr: 0.0002"))
```

You should see:

```text
{'lr': '2e-4'}
{'lr': 0.0002}
{'lr': 0.0002}
```

That first one is a **string**. PyYAML needs a decimal point to recognize scientific notation. Passing the string `'2e-4'` as a learning rate would crash in the
middle of training, or something worse. That's why your config spells it `0.0002`, and a test checks that it's really a float.

## Build it: the config files

Create `configs/lora_qwen05b.yaml`:

```yaml
# Step 1-4: LoRA on Qwen2.5-0.5B-Instruct, float32 weights with fp16 autocast on a T4.
# Runtime estimate (not yet measured): 25-50 minutes for 2 epochs.
# If the ETA in the progress bar is off target, change num_train_epochs.
run_name: qwen2.5-0.5b-lora-text-to-sql
seed: 42

model:
  name: Qwen/Qwen2.5-0.5B-Instruct
  revision: 7ae557604adf67be50417f59c2c2f167def9a775
  load_in_4bit: false

data:
  dataset: b-mc2/sql-create-context
  revision: 9d80a6a118b838d9defc3798d659a54a2ac2ff37
  train_size: 10000
  val_size: 500
  test_size: 200
  test_fraction: 0.03
  val_fraction: 0.03
  max_length_percentile: 99.5
  max_length_round_to: 8

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

train:
  num_train_epochs: 2
  max_steps: -1
  per_device_train_batch_size: 8
  per_device_eval_batch_size: 16
  gradient_accumulation_steps: 2
  learning_rate: 0.0002
  weight_decay: 0.0
  warmup_fraction: 0.05
  lr_scheduler_type: cosine
  max_grad_norm: 1.0
  optim: adamw_torch
  logging_steps: 10
  eval_steps: 125
  save_steps: 125
  save_total_limit: 2
  dataloader_num_workers: 2

eval:
  batch_size: 16
  max_new_tokens: 128
  num_databases: 3
  rows_per_table: 20
  sync_every: 50

ship:
  merge: true
  private: false
  model_repo: qwen2.5-0.5b-text-to-sql
  space_repo: text-to-sql-demo
```

Here's every setting. Many refer to ideas you haven't met yet, so treat this as a map to come back to.

### Top level

| Key | Meaning |
|---|---|
| `run_name` | A name for this experiment. Folders and repos are named after it. |
| `seed` | The starting point for all randomness, so results repeat. |

### `model`

| Key | Meaning |
|---|---|
| `name` | The base model's repo on the Hub |
| `revision` | The exact commit to use (Chapter 13) |
| `load_in_4bit` | Squeeze it to 4 bits? `true` is QLoRA (Chapter 40) |

### `data`

| Key | Meaning |
|---|---|
| `dataset`, `revision` | Which dataset and exact commit |
| `train_size`, `val_size`, `test_size` | How many examples in each split |
| `test_fraction`, `val_fraction` | The share of *schemas* reserved for test and validation (Chapter 22) |
| `max_length_percentile` | Pick the longest allowed example so that this share of the data fits (Chapter 23) |
| `max_length_round_to` | Round that length up to a multiple of this |

### `lora` (Chapter 27)

| Key | Meaning |
|---|---|
| `r` | The size of the sticky notes |
| `alpha` | How strongly they count |
| `dropout` | A share of random switching-off during training |
| `target_modules` | Which layers get sticky notes |

### `train` (Chapters 26, 28 and 29)

| Key | Meaning |
|---|---|
| `num_train_epochs` | How many times to go through the training data |
| `max_steps` | Stop after this many steps. `-1` means use epochs instead. |
| `per_device_train_batch_size` | Examples per training forward pass |
| `per_device_eval_batch_size` | Examples per validation pass |
| `gradient_accumulation_steps` | How many batches to add up before each weight update |
| `learning_rate` | How big each update is |
| `weight_decay` | A small pull of weights toward zero. Off here. |
| `warmup_fraction` | The share of training spent slowly raising the learning rate |
| `lr_scheduler_type` | The shape of the learning rate over time |
| `max_grad_norm` | A cap on how big one update can get |
| `optim` | Which update algorithm to use |
| `logging_steps` | Log the loss every this many steps |
| `eval_steps` | Check the validation loss every this many steps |
| `save_steps` | Save a checkpoint every this many steps |
| `save_total_limit` | How many checkpoints to keep on disk |
| `dataloader_num_workers` | Background helpers that prepare batches |

### `eval` (Chapter 25)

| Key | Meaning |
|---|---|
| `batch_size` | Prompts per generation batch |
| `max_new_tokens` | The longest reply allowed |
| `num_databases` | How many seeded databases each prediction must pass on |
| `rows_per_table` | Fake rows per table |
| `sync_every` | Save predictions to the Hub after about this many examples |

### `ship` (Chapter 34)

| Key | Meaning |
|---|---|
| `merge` | Merge the adapter into the model before publishing? |
| `private` | Keep the published repos private? |
| `model_repo` | The published model's name |
| `space_repo` | The demo's name. `null` means no demo. |

Now create the second one from the answer key, and see how little differs:

```bash
cp answer-key/configs/qlora_qwen15b.yaml configs/qlora_qwen15b.yaml
diff configs/lora_qwen05b.yaml answer-key/configs/lora_qwen05b.yaml
diff configs/lora_qwen05b.yaml configs/qlora_qwen15b.yaml
```

The second `diff` shows that only the comments, `run_name`, the `model` section and the `ship` section differ. `data`, `lora`, `train` and `eval` are identical, which is what makes
the two runs a fair comparison.

## From YAML to typed objects

`yaml.safe_load` gives you a dictionary. You could use it directly, like `cfg["train"]["learning_rate"]`, but dictionaries have a dangerous property.

**Think about this.** Say you misspell a key in the YAML as `learning_rat: 0.1`. With a plain dictionary:

- The misspelled key sits there, and nothing ever reads it.
- The code uses a default, or crashes hours later.
- You trained for an hour with the wrong setting.

So the project turns the dictionary into strict dataclasses, which reject anything unexpected straight away.

## Build it: `src/config.py`

```python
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
```

One dataclass per YAML section. The fields match the keys exactly. `frozen=True` means no code can quietly change a setting partway through a run.

```python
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
```

The whole configuration, plus some computed names. All the file locations come from these helpers. So nobody ever types `"runs/" + name` in a second place and gets it slightly wrong.

```python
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
```

**`_build`** is the strict gatekeeper. It takes a dataclass and a dictionary.

1. It lists the fields the class knows.
2. Any key in the dictionary that isn't a field causes an error, naming the bad key.
3. `cls(**values)` creates the object. A *missing* required key raises a `TypeError`, which gets rewrapped into a clearer `ValueError`.

**`config_from_dict`** builds each section, and then the whole. `{**raw, "model": ...}` copies the raw dictionary and overwrites the sections with built objects. `target_modules` becomes a tuple, because a frozen class shouldn't hold a changeable list.

### Smoke mode

Here's a brilliant idea that the entire project leans on. Before spending an hour on a real run, you do a tiny version of everything in a few minutes, to find bugs cheaply. It's named after electronics testing: you turn it on and check that no smoke comes out.

```python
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
```

`replace` makes a modified copy (Chapter 3). Smoke mode changes the sizes *and* the names. Every repo and folder gets a `-smoke` suffix, so a test can never touch your real results. It's private too, and it skips the public demo.

`import yaml` sits inside `load_config`, so that importing this file doesn't need PyYAML installed. The notebooks import some project code before they've installed anything.

## Check it

```bash
diff src/config.py answer-key/src/config.py
```

**Try it.** Make `labs/lab_config.py`:

```python
from dataclasses import replace

from src.config import config_from_dict, load_config

cfg = load_config("configs/lora_qwen05b.yaml")
print(cfg.run_name, cfg.train.learning_rate, type(cfg.train.learning_rate).__name__)
print(cfg.lora.target_modules)
print(cfg.run_subdir, cfg.checkpoint_repo, cfg.eval_subdir("base"))

smoke = load_config("configs/lora_qwen05b.yaml", smoke=True)
print(smoke.run_name, smoke.data.train_size, smoke.train.max_steps, smoke.ship.space_repo)
print(smoke.data_subdir, smoke.run_subdir, smoke.eval_subdir("base"))

try:
    cfg.seed = 1
except Exception as exc:
    print("frozen:", type(exc).__name__)

import yaml

raw = yaml.safe_load(open("configs/lora_qwen05b.yaml", encoding="utf-8"))
raw["train"]["learning_rat"] = 0.1
try:
    config_from_dict(raw)
except ValueError as exc:
    print("typo:", exc)

raw = yaml.safe_load(open("configs/lora_qwen05b.yaml", encoding="utf-8"))
del raw["train"]["learning_rate"]
try:
    config_from_dict(raw)
except ValueError as exc:
    print("missing:", exc)

qlora = load_config("configs/qlora_qwen15b.yaml")
print("fair comparison:", cfg.data == qlora.data, cfg.train == qlora.train, cfg.lora == qlora.lora)
```

Run it with `python -m labs.lab_config`. You should see:

- `qwen2.5-0.5b-lora-text-to-sql 0.0002 float`
- A tuple of the seven module names
- `runs/...`, `...-checkpoints`, `evals/...__base`
- The smoke names, with `64`, `4` and `None`
- `frozen: FrozenInstanceError`
- `typo:` naming `learning_rat`
- `missing:` naming `learning_rate`
- `fair comparison: True True True`

**Break it.** Add `learing_rate: 0.1` under `train:` in your YAML file, and run the lab. It stops at once, with a helpful error. Remove it.

```bash
diff configs/lora_qwen05b.yaml answer-key/configs/lora_qwen05b.yaml
git add -A
git commit -m "Add typed configuration"
git push
```

The tests for this file also import `pipeline.py`, so you'll add them in Chapter 37.

## You're done when

- [ ] You can write YAML with a nested section and a list, from memory.
- [ ] You can explain why `2e-4` is dangerous in YAML.
- [ ] You can explain why the project uses frozen dataclasses rather than plain dictionaries.
- [ ] You can explain what smoke mode changes, and why it renames everything.
- [ ] You can look at any key in the YAML, and say roughly what it does.

Next: [Chapter 20: `runtime.py`](20-runtime.md)
