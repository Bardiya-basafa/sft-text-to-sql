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
import uuid
from pathlib import Path
from typing import Any

from src.runtime import WANDB_PROJECT, configure_process_env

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


def count_optimizer_steps(
    examples: int, batch_size: int, accumulation: int, epochs: float, max_steps: int
) -> int:
    if max_steps > 0:
        return max_steps
    per_epoch = max(math.ceil(math.ceil(examples / batch_size) / accumulation), 1)
    return math.ceil(per_epoch * epochs)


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
        "report_to": "wandb" if os.environ.get("WANDB_API_KEY") else "none",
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


def _checkpoint_step(path: Path) -> int:
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    return int(state.get("global_step", 0))


def _checkpoint_usable(path: Path) -> bool:
    return (path / "trainer_state.json").exists() and (
        path / "adapter_model.safetensors"
    ).exists()


def find_resume_checkpoint(cfg: ProjectConfig, run_dir: Path) -> Path | None:
    """Return the newest complete checkpoint across local disk and the Hub."""
    candidates = [
        path
        for path in (run_dir / "checkpoints").glob("checkpoint-*")
        if path.is_dir() and _checkpoint_usable(path)
    ]
    if hub_enabled():
        # This sits outside output_dir so the Trainer's root upload cannot re-push it.
        resume_dir = run_dir / "hub_resume"
        try:
            snapshot_download(
                repo_id=repo_id(cfg.checkpoint_repo),
                allow_patterns=["last-checkpoint/*"],
                local_dir=str(resume_dir),
            )
            hub_checkpoint = resume_dir / "last-checkpoint"
            if _checkpoint_usable(hub_checkpoint):
                candidates.append(hub_checkpoint)
        except Exception as exc:
            print(f"No Hub checkpoint available ({type(exc).__name__}).")
    if not candidates:
        return None
    newest = max(candidates, key=_checkpoint_step)
    if not (newest / "optimizer.pt").exists():
        print(f"WARNING: {newest} has no optimizer state; the optimizer restarts.")
    return newest


class DurableRunCallback(TrainerCallback):
    """Keeps the best adapter, peak VRAM and elapsed time on disk and on the Hub."""

    def __init__(self, cfg: ProjectConfig, run_dir: Path, peft_model: Any, state: dict) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.peft_model = peft_model
        self.state = state
        self.base_seconds = float(state.get("train_seconds", 0.0))
        self.session_start = time.monotonic()

    def persist(self, global_step: int) -> None:
        self.state["train_seconds"] = round(
            self.base_seconds + time.monotonic() - self.session_start, 1
        )
        self.state["last_step"] = global_step
        for key, value in peak_vram_gb().items():
            self.state[key] = max(float(self.state.get(key, 0.0)), value)
        write_run_state(self.run_dir, self.state)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        loss = (metrics or {}).get("eval_loss")
        if loss is None or loss >= self.state.get("best_eval_loss", math.inf):
            return
        self.state["best_eval_loss"] = loss
        self.state["best_step"] = state.global_step
        self.peft_model.save_pretrained(str(self.run_dir / "best_adapter"))
        self.persist(state.global_step)
        print(f"New best adapter at step {state.global_step}: eval_loss={loss:.4f}")
        sync_artifacts(self.cfg.run_subdir, ignore_patterns=RUN_SYNC_IGNORE)

    def on_save(self, args, state, control, **kwargs):
        self.persist(state.global_step)
        sync_artifacts(self.cfg.run_subdir, ignore_patterns=RUN_SYNC_IGNORE)


class StopAfterSteps(TrainerCallback):
    """Save and stop at a given step. The smoke run uses this to simulate a disconnect."""

    def __init__(self, steps: int) -> None:
        self.steps = steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.steps:
            control.should_save = True
            control.should_training_stop = True
        return control


def read_run_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run_state.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"wandb_run_id": uuid.uuid4().hex[:12]}


def write_run_state(run_dir: Path, state: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def train(
    cfg: ProjectConfig,
    *,
    stop_after_steps: int | None = None,
    wipe_local_checkpoints: bool = False,
    require_resume: bool = False,
) -> None:
    gpu = require_gpu()
    print("GPU:", gpu)
    set_seed(cfg.seed)

    run_dir = artifacts_dir() / cfg.run_subdir
    restore_artifacts(cfg.run_subdir)
    metrics_path = run_dir / "train_metrics.json"
    if metrics_path.exists() and stop_after_steps is None:
        print(f"Training already finished: {metrics_path}")
        print(metrics_path.read_text(encoding="utf-8"))
        return
    if wipe_local_checkpoints:
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
        shutil.rmtree(run_dir / "hub_resume", ignore_errors=True)

    run_state = read_run_state(run_dir)
    write_run_state(run_dir, run_state)
    if cfg.smoke:
        os.environ["WANDB_PROJECT"] = f"{WANDB_PROJECT}-smoke"
    os.environ["WANDB_RUN_ID"] = run_state["wandb_run_id"]
    os.environ["WANDB_RESUME"] = "allow"

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)
    tokenizer.padding_side = "right"
    length_stats = ensure_length_stats(cfg, tokenizer)
    max_length = length_stats["max_length"]
    dropped = set(length_stats["dropped_ids"])
    train_rows = [row for row in load_split(cfg, "train") if row["id"] not in dropped]
    val_rows = [row for row in load_split(cfg, "val") if row["id"] not in dropped]
    print(f"Train: {len(train_rows)} | Val: {len(val_rows)} | max_length: {max_length}")

    install_training_template(tokenizer)
    train_dataset = Dataset.from_list([{"messages": row["messages"]} for row in train_rows])
    eval_dataset = Dataset.from_list([{"messages": row["messages"]} for row in val_rows])

    if hub_enabled():
        HfApi().create_repo(repo_id=repo_id(cfg.checkpoint_repo), private=True, exist_ok=True)

    model = load_training_model(cfg)
    total_steps = count_optimizer_steps(
        len(train_rows),
        cfg.train.per_device_train_batch_size,
        cfg.train.gradient_accumulation_steps,
        cfg.train.num_train_epochs,
        cfg.train.max_steps,
    )
    print(f"Optimizer steps: {total_steps}")

    durable = DurableRunCallback(cfg, run_dir, model, run_state)
    callbacks: list[TrainerCallback] = [durable]
    if stop_after_steps is not None:
        callbacks.append(StopAfterSteps(stop_after_steps))

    trainer = SFTTrainer(
        model=model,
        args=build_training_args(
            cfg, run_dir / "checkpoints", max_length=max_length, total_steps=total_steps
        ),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    verify_trainable_parameters(model)
    verify_label_mask(trainer, tokenizer, train_rows)

    resume_from = find_resume_checkpoint(cfg, run_dir)
    resumed_step = _checkpoint_step(resume_from) if resume_from else 0
    if require_resume and resume_from is None:
        raise RuntimeError("Expected a checkpoint to resume from, but none was found on the Hub.")
    print(f"Resuming from {resume_from} (step {resumed_step})" if resume_from else "Fresh start.")

    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    if stop_after_steps is not None:
        durable.persist(trainer.state.global_step)
        print(f"Stopped on request at step {trainer.state.global_step}.")
        return

    final_metrics = trainer.evaluate()
    durable.persist(trainer.state.global_step)
    trainer.log(peak_vram_gb())

    metrics = {
        "run_name": cfg.run_name,
        "model": cfg.model.name,
        "quantization": "4-bit NF4" if cfg.model.load_in_4bit else "none",
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "max_length": max_length,
        "epochs": cfg.train.num_train_epochs,
        "effective_batch_size": cfg.train.per_device_train_batch_size
        * cfg.train.gradient_accumulation_steps,
        "global_step": trainer.state.global_step,
        "resumed_from_step": resumed_step,
        "train_seconds": run_state["train_seconds"],
        "train_loss": result.metrics.get("train_loss"),
        "final_eval_loss": final_metrics.get("eval_loss"),
        "best_eval_loss": run_state.get("best_eval_loss"),
        "best_step": run_state.get("best_step"),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_vram_allocated_gb": run_state.get("peak_vram_allocated_gb"),
        "peak_vram_reserved_gb": run_state.get("peak_vram_reserved_gb"),
        **gpu,
        "versions": package_versions(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    sync_artifacts(cfg.run_subdir, ignore_patterns=RUN_SYNC_IGNORE)
    print(json.dumps(metrics, indent=2))

    if os.environ.get("WANDB_API_KEY"):
        import wandb

        if wandb.run is not None:
            wandb.run.summary.update(
                {key: value for key, value in metrics.items() if key != "versions"}
            )
            wandb.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--wipe-local-checkpoints", action="store_true")
    parser.add_argument("--require-resume", action="store_true")
    args = parser.parse_args()
    train(
        load_config(args.config, smoke=args.smoke),
        stop_after_steps=args.stop_after_steps,
        wipe_local_checkpoints=args.wipe_local_checkpoints,
        require_resume=args.require_resume,
    )


if __name__ == "__main__":
    main()
