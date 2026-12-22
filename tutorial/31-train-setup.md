# Chapter 31: `train.py` part 1: the safety checks

**Runs on:** your laptop, for reading and writing. You'll run it in Chapter 33.

GPU time is scarce. An hour of training spent with a broken setting is an hour gone. So the theme of this file is **prove everything is right before you start.**

## Build it: the top

Create `src/train.py`:

```python
"""Step 3 and 5: LoRA or QLoRA training with TRL's SFTTrainer.

Before any time is spent training, this checks that:
- the training chat template renders exactly what Qwen's official template renders
- labels cover the assistant answer and nothing else
- only LoRA weights are trainable, and they are float32 (fp16 grad scaling needs that)

Checkpoints go to a private Hub repo. Rerunning this module resumes from the newest
checkpoint found locally or on the Hub. Best-adapter selection also survives a disconnect,
which the Trainer's load_best_model_at_end does not once local disk is gone.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from src.runtime import configure_process_env

configure_process_env()

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    set_seed,
)
from trl import SFTConfig, SFTTrainer  # noqa: E402

from src.config import ProjectConfig, load_config  # noqa: E402
from src.curves import LOSS_CURVE_NAME, plot_loss_curve  # noqa: E402
from src.data import ensure_length_stats, load_split  # noqa: E402
from src.generate import build_bnb_config  # noqa: E402
from src.hub import (  # noqa: E402
    RUN_SYNC_IGNORE,
    hub_enabled,
    repo_id,
    restore_artifacts,
    sync_artifacts,
)
from src.prompts import TRAINING_CHAT_TEMPLATE  # noqa: E402
from src.runtime import (  # noqa: E402
    artifacts_dir,
    package_versions,
    peak_vram_gb,
    require_gpu,
)

_GENERATION_TAG_RE = re.compile(r"\{%-?\s*generation\s*-?%\}")
_TEMPLATE_SAMPLE = [
    {"role": "system", "content": "system text"},
    {"role": "user", "content": "user text"},
    {"role": "assistant", "content": "SELECT 1"},
]
_REQUIRED_ARGS = {
    "output_dir", "fp16", "bf16", "gradient_checkpointing", "assistant_only_loss",
    "eval_strategy", "save_strategy", "save_steps", "push_to_hub", "hub_strategy",
}  # fmt: skip
```

As in `generate.py`, `configure_process_env()` runs first, before `torch`.

## Build it: safety check 1, the template

The training needs a template with `{% generation %}` tags. Qwen's official template doesn't have them. So you swap in a different template.

**The danger:** if the training template's text differs even slightly from the official one, say by one newline, the model trains on one format and answers in another. It would run fine, and it would quietly be worse. You'd never know why.

```python
def install_training_template(tokenizer: Any) -> None:
    """Install a template with generation markers, proven identical to the official one."""
    official = tokenizer.chat_template
    candidates = []
    try:
        from trl.chat_template_utils import get_training_chat_template

        patched = get_training_chat_template(tokenizer)
        if isinstance(patched, str) and patched:
            candidates.append(patched)
    except Exception as exc:
        print(f"TRL template helper unavailable ({type(exc).__name__}: {exc}).")
    candidates.append(TRAINING_CHAT_TEMPLATE)

    def render(template: str) -> tuple[str, str]:
        full = tokenizer.apply_chat_template(
            _TEMPLATE_SAMPLE, tokenize=False, chat_template=template
        )
        prompt = tokenizer.apply_chat_template(
            _TEMPLATE_SAMPLE[:-1],
            tokenize=False,
            add_generation_prompt=True,
            chat_template=template,
        )
        return full, prompt

    expected = render(official)
    for candidate in candidates:
        if _GENERATION_TAG_RE.search(candidate) and render(candidate) == expected:
            tokenizer.chat_template = candidate
            print("Training chat template renders identically to the official template.")
            return
    raise RuntimeError(
        "No training chat template with generation markers matches the official one. "
        f"Official render: {expected!r}"
    )
```

It tries two candidates, in order: TRL's own helper, then your local one from `prompts.py`. Each must pass both tests:

1. It contains generation tags. `_GENERATION_TAG_RE` also allows the `{%-` form with dashes.
2. It renders *exactly* the same text as the official template, both for a full conversation and for a generation prompt.

If neither passes, it refuses to train. The check is a proof by comparison. So you don't need to trust that either template is right.

The `try` wrapped around TRL's helper handles the helper not existing in some version, or not supporting this model.

## Build it: loading the model for training

```python
def load_training_model(cfg: ProjectConfig) -> Any:
    kwargs: dict[str, Any] = {"revision": cfg.model.revision, "attn_implementation": "sdpa"}
    if cfg.model.load_in_4bit:
        kwargs.update(
            quantization_config=build_bnb_config(), dtype=torch.float16, device_map={"": 0}
        )
    else:
        # Float32 weights with fp16 autocast. Fp16 weights would crash the grad scaler.
        kwargs["dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)
    model.config.use_cache = False
    if cfg.model.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model
```

Compare this to your toy from Chapter 29. It's the same, plus a branch for 4-bit loading, which is Chapter 40's subject. `use_cache = False` for the reasons in Chapter 28, and `float32` for the crash you caused there.

## Build it: counting steps

```python
def count_optimizer_steps(
    examples: int, batch_size: int, accumulation: int, epochs: float, max_steps: int
) -> int:
    if max_steps > 0:
        return max_steps
    per_epoch = max(math.ceil(math.ceil(examples / batch_size) / accumulation), 1)
    return math.ceil(per_epoch * epochs)
```

You did this by hand in Chapter 26. It's needed because warmup is given as a *number of steps*, while your config says 5%. Both divisions round up, because a partial batch is still a batch.

## Build it: every training setting

```python
def build_training_args(
    cfg: ProjectConfig, output_dir: Path, *, max_length: int, total_steps: int
) -> SFTConfig:
    """Build SFTConfig, dropping optional arguments that this TRL version does not accept."""
    train = cfg.train
    use_gpu = torch.cuda.is_available()
    push = hub_enabled()
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": cfg.run_name,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "num_train_epochs": train.num_train_epochs,
        "max_steps": train.max_steps,
        "per_device_train_batch_size": train.per_device_train_batch_size,
        "per_device_eval_batch_size": train.per_device_eval_batch_size,
        "gradient_accumulation_steps": train.gradient_accumulation_steps,
        "learning_rate": train.learning_rate,
        "weight_decay": train.weight_decay,
        "warmup_steps": int(train.warmup_fraction * total_steps),
        "lr_scheduler_type": train.lr_scheduler_type,
        "max_grad_norm": train.max_grad_norm,
        "optim": train.optim,
        # The T4 has no bf16. TRL defaults bf16 on when it is unset, so set both.
        "fp16": use_gpu,
        "bf16": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "assistant_only_loss": True,
        "max_length": max_length,
        "packing": False,
        "logging_strategy": "steps",
        "logging_steps": train.logging_steps,
        "eval_strategy": "steps",
        "eval_steps": train.eval_steps,
        "save_strategy": "steps",
        "save_steps": train.save_steps,
        "save_total_limit": train.save_total_limit,
        "save_only_model": False,
        "load_best_model_at_end": False,
        "prediction_loss_only": True,
        "report_to": "tensorboard",
        "dataloader_num_workers": train.dataloader_num_workers,
        "dataloader_pin_memory": use_gpu,
        "push_to_hub": push,
        "hub_model_id": repo_id(cfg.checkpoint_repo) if push else None,
        "hub_strategy": "checkpoint",
        "hub_private_repo": True,
    }
    accepted = {field.name for field in dataclasses.fields(SFTConfig)}
    missing_required = _REQUIRED_ARGS - accepted
    if missing_required:
        raise RuntimeError(f"SFTConfig no longer accepts: {sorted(missing_required)}")
    dropped = sorted(set(kwargs) - accepted)
    if dropped:
        print(f"WARNING: this TRL version does not accept {dropped}; continuing without them.")
    return SFTConfig(**{key: value for key, value in kwargs.items() if key in accepted})
```

You know most of these. The new ones:

| Setting | Why |
|---|---|
| `data_seed` | Fixes the order of shuffling. |
| `packing: False` | Packing joins several short examples into one long one. Here, each example stays separate. |
| `logging_strategy: steps` | Log at regular steps, rather than per epoch |
| `eval_strategy`, `save_strategy: steps` | Same for validation and saving |
| `save_only_model: False` | **Include optimizer and scheduler state in each checkpoint.** You can't resume properly without them. |
| `load_best_model_at_end: False` | Your callback handles this. Chapter 32 explains why. |
| `prediction_loss_only: True` | During validation, keep only the loss, not all the predictions. It saves a lot of memory. |
| `dataloader_num_workers` | Background helpers that prepare batches, so the GPU doesn't wait |
| `dataloader_pin_memory` | Speeds up copying to the GPU. Pointless without one. |
| `push_to_hub` | Upload checkpoints to the Hub |
| `hub_model_id` | Which repo |
| `hub_strategy: checkpoint` | Keep the newest checkpoint in a `last-checkpoint/` folder there, so it can be resumed from |
| `hub_private_repo` | Keep it private |

### The bottom part: guarding against library changes

Libraries rename settings over time, which is a big source of errors in tutorials. So `dataclasses.fields(SFTConfig)` asks the class which settings it accepts.

- **A setting you can't do without** (`_REQUIRED_ARGS`) being gone is a hard stop. For instance, without `assistant_only_loss` the training would be wrong.
- **An optional setting** being gone gets a warning, and is dropped.

So a small rename doesn't crash an hour into a run, while a dangerous one still stops you immediately.

## Build it: safety check 2, the trainable weights

```python
def verify_trainable_parameters(model: Any) -> None:
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters: the LoRA adapter is frozen.")
    not_lora = [name for name, _ in trainable if "lora_" not in name]
    if not_lora:
        raise RuntimeError(f"Non-LoRA parameters are trainable: {not_lora[:5]}")
    wrong_dtype = [name for name, p in trainable if p.dtype != torch.float32]
    if wrong_dtype:
        raise RuntimeError(f"LoRA parameters must be float32 for fp16: {wrong_dtype[:5]}")
    print(f"Verified {len(trainable)} trainable float32 LoRA tensors.")
```

Three ways this could be wrong, all of which would otherwise cost you a run:

1. **Nothing is trainable.** Training runs, loss doesn't move, and you'd waste an hour.
2. **Non-LoRA weights are trainable.** You're using far more memory, and damaging the base.
3. **Wrong dtype.** The grad scaler crashes, as in Chapter 28.

## Build it: safety check 3, the labels

```python
def verify_label_mask(
    trainer: Any, tokenizer: Any, rows: list[dict[str, Any]], samples: int = 4
) -> None:
    """Fail unless the non-masked labels decode to exactly the answer plus end-of-turn."""
    count = min(samples, len(trainer.train_dataset))
    batch = trainer.data_collator([trainer.train_dataset[index] for index in range(count)])
    for index in range(count):
        labels = batch["labels"][index]
        kept = labels[labels != -100].tolist()
        decoded = tokenizer.decode(kept, skip_special_tokens=False)
        expected = rows[index]["messages"][-1]["content"] + "<|im_end|>"
        if " ".join(decoded.split()) != " ".join(expected.split()):
            raise RuntimeError(
                "Labels are not limited to assistant tokens.\n"
                f"Decoded labels: {decoded!r}\nExpected: {expected!r}"
            )
    print(f"Verified labels on {count} examples: loss covers assistant tokens only.")
```

This is the same thing you did by eye in Chapter 29, as code. It builds a real batch, using the trainer's real collator. Then it asserts that the graded tokens spell out exactly the answer plus `<|im_end|>`.

If `<|im_end|>` were missing, the model wouldn't learn to stop. If the system prompt were present, it would waste effort on the wrong text. This catches both.

`" ".join(decoded.split())` normalizes whitespace, so only a real difference counts.

## You can't run it yet

The rest of the file comes in the next chapter. Compare what you've written:

```bash
diff <(head -n 238 src/train.py) <(head -n 238 answer-key/src/train.py)
```

## Think it through

Answer these before moving on. Look back at the code as needed.

1. A future version of TRL renames `fp16` to `mixed_precision_16`. What happens when you run this?
2. Someone edits `TRAINING_CHAT_TEMPLATE` and removes a `\n`. What happens?
3. Someone removes `tokenizer.chat_template = candidate`. Which check catches it? (Hint: Which template does the collator use then?)
4. Someone sets `dtype=torch.float16` in `load_training_model`. Which check catches it, and what would have happened without it?

**Answers:**

1. `fp16` is in `_REQUIRED_ARGS`, so it stops immediately with a clear message.
2. `render(candidate) == expected` fails for the local template, and if TRL's helper also fails or is unavailable, it raises an error, showing the expected render.
3. `verify_label_mask`, or TRL's own check. The official template has no generation tags, so the assistant mask can't be built.
4. `verify_trainable_parameters`, if the LoRA weights came out as `float16`. Without it, the scaler would crash at the first update, as in Chapter 28. It's a fast failure either way, and this one has a clear message.

## You're done when

- [ ] You can name the three safety checks, and what failure each one prevents.
- [ ] You can explain why the training template needs proving at all.
- [ ] You can explain `save_only_model: False`.
- [ ] You can explain what `hub_strategy: checkpoint` does.
- [ ] You can explain how the code survives a renamed setting.
- [ ] `diff` on the first 238 lines is silent.

Next: [Chapter 32: `train.py` part 2](32-train-resume.md)
