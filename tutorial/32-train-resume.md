# Chapter 32: `train.py` part 2: surviving a disconnect

**Runs on:** your laptop for writing, with an optional CPU test at the end.

Here's the story you're building for. It's minute 35 of 45. Colab disconnects you. Everything on that machine is gone. You reconnect, run the same command, and training continues from step 1000, on the same loss chart.

## What a checkpoint is

A *checkpoint* is a complete snapshot of training, like a save in a video game. It holds:

| File | What it holds |
|---|---|
| `adapter_model.safetensors`, `adapter_config.json` | The sticky notes so far |
| `optimizer.pt` | AdamW's memory of past gradients |
| `scheduler.pt` | Where we are in the learning-rate curve |
| `trainer_state.json` | The current step, the log history, the best metric so far |
| `rng_state.pth` | The state of the random number generators |
| `training_args.bin` | The settings |

With the optimizer state, resuming continues smoothly. Without it, the optimizer's memory restarts and the loss gets a bump.

Each step of `save_steps: 125` writes a folder called `checkpoint-125`, `checkpoint-250`, and so on. `save_total_limit: 2` keeps only the newest two on disk. `hub_strategy="checkpoint"` also uploads the newest one to `last-checkpoint/` on the Hub.

## Build it: finding where to resume

Continue `src/train.py`:

```python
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
```

- **`_checkpoint_usable`** rejects half-written checkpoints. A crash while saving could leave a folder with only some of its files. It's the same "only trust what's complete" idea as `_splits_current`.
- **`find_resume_checkpoint`** collects candidates from both places, then picks the highest step using `max(..., key=_checkpoint_step)`.

**Why check both places?** Local could be newer, if you're still on the same machine and an upload hadn't finished. Or the Hub could be the only one left, if the machine vanished. Comparing steps handles every case.

**Why download to `hub_resume/` and not inside `checkpoints/`?** The Trainer uploads its output folder to the Hub. If the download went into `checkpoints/`, it would get re-uploaded on the next save. Keeping it outside avoids a pointless loop.

## Build it: the callback

A *callback* is your code, which the Trainer calls at certain moments. You subclass `TrainerCallback` and override the events you care about, using the inheritance from Chapter 3.

```python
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
```

### Why not `load_best_model_at_end`?

The Trainer has a built-in option for keeping the best model. But it depends on the best checkpoint still being on local disk at the end. After a disconnect, the disk is gone, and `save_total_limit` may have removed that checkpoint anyway. So the option fails in the very situation this project is built for.

So this callback does it differently. **Every time validation loss reaches a new low, it saves the adapter right away, and uploads it.** The best version is always safe, on the Hub, whatever happens later.

- **`on_evaluate`** runs after each validation pass. If it's the best so far, save it. `math.inf` is the default, so the first evaluation is always "the best so far". `(metrics or {})` handles `metrics` being `None`.
- **`on_save`** runs after each checkpoint. It uploads the run's progress.
- **`persist`** updates a small state file. `train_seconds` adds this session's time to the total from previous sessions, so your reported training time is right even across disconnects. Peak VRAM keeps the maximum across sessions, too.

`self.state` here is your own dictionary, and it's different from the `state` argument, which is the Trainer's state object.

## Build it: stopping on purpose

```python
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
    return {}


def write_run_state(run_dir: Path, state: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
```

**`StopAfterSteps`** is for testing. How do you test resuming without waiting for Colab to actually kill you? You stop yourself, delete the local checkpoints, and then demand a resume from the Hub. That's a real test of the whole recovery path. `control` is how a callback sends instructions back to the Trainer.

**`read_run_state`** loads saved state, or starts with an empty one. It holds the best loss, the peak VRAM and the time so far, so those survive all restarts.

## Build it: the main function

```python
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
    # Restored with run_dir after a disconnect, so the charts continue.
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tensorboard")
```

Part one: getting ready.

1. Check the GPU, and set the seed.
2. Restore the run's state from the Hub.
3. **`train_metrics.json` existing means training finished.** This file gets written last, so it's the "all done" marker. Rerunning a finished training does nothing, which makes the pipeline safe to rerun.
4. `wipe_local_checkpoints` is for the smoke test's simulated disaster.
5. Tell TensorBoard to write inside the run folder. That folder is synced to the Hub, so the charts survive a disconnect. Smoke runs have their own run folder, so real charts stay clean.

```python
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
    # On 4-bit models, SFTTrainer casts the adapter to bf16, which the T4 lacks. Undo that now,
    # before trainer.train() creates the optimizer.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    verify_trainable_parameters(model)
    verify_label_mask(trainer, tokenizer, train_rows)
```

Part two: assembling. It's the toy from Chapter 29, with real data. Long rows are removed using `dropped_ids`, and the safety checks run just before training starts.

`Dataset.from_list` makes a `datasets` object from your records, keeping only `messages`.

```python
    resume_from = find_resume_checkpoint(cfg, run_dir)
    resumed_step = _checkpoint_step(resume_from) if resume_from else 0
    if require_resume and resume_from is None:
        raise RuntimeError("Expected a checkpoint to resume from, but none was found.")
    print(f"Resuming from {resume_from} (step {resumed_step})" if resume_from else "Fresh start.")

    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    if stop_after_steps is not None:
        durable.persist(trainer.state.global_step)
        print(f"Stopped on request at step {trainer.state.global_step}.")
        return

    final_metrics = trainer.evaluate()
    durable.persist(trainer.state.global_step)
    trainer.log(peak_vram_gb())
```

Part three: training. `trainer.train(resume_from_checkpoint=path)` restores everything: weights, optimizer, schedule, step count. `require_resume` is the smoke test's strict demand: **if resuming fails, the test fails.** Otherwise a silent fresh start would look like success.

```python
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
    plot_loss_curve(trainer.state.log_history, run_dir / LOSS_CURVE_NAME)
    sync_artifacts(cfg.run_subdir, ignore_patterns=RUN_SYNC_IGNORE)
    print(json.dumps(metrics, indent=2))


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
```

Part four: recording. This goes to `train_metrics.json`, the "finished" marker, and is used for the model card and results table. The loss curve is saved beside it as `loss_curve.png`, drawn from the history that the Trainer keeps in its checkpoints.

## Check it

```bash
diff src/train.py answer-key/src/train.py
python -c "import ast; ast.parse(open('src/train.py').read()); print('syntax OK')"
```

## Optional: run it on your CPU

This checks the whole file on your laptop, with no GPU and no Hub. It's slow, but it works through every line for real. Budget 15 minutes or more, depending on your machine. `env -u` removes the token, so nothing gets uploaded.

```bash
env -u HF_TOKEN SFT_ALLOW_CPU=1 \
  python -m src.train --config configs/lora_qwen05b.yaml --smoke --stop-after-steps 2
```

Watch for, in order:

```text
GPU: {'gpu_name': 'cpu', 'gpu_total_gb': 0.0}
Train: ... | Val: ... | max_length: ...
Training chat template renders identically to the official template.
trainable params: ...
Optimizer steps: 4
Verified ... trainable float32 LoRA tensors.
Verified labels on 4 examples: loss covers assistant tokens only.
Fresh start.
...
New best adapter at step 2: eval_loss=...
Stopped on request at step 2.
```

A `\` at the end of a line means the command continues on the next one.

**If any line fails, this is exactly where a bug in the original might show up.** Run the `diff`, and if it's silent, send Claude the output.

Now run again without `--stop-after-steps`:

```bash
env -u HF_TOKEN SFT_ALLOW_CPU=1 \
  python -m src.train --config configs/lora_qwen05b.yaml --smoke
```

It should print `Resuming from ...checkpoint-2 (step 2)`, and finish at step 4 with a JSON summary. Look at what it made:

```bash
ls artifacts/runs/qwen2.5-0.5b-lora-text-to-sql-smoke/
ls artifacts/runs/qwen2.5-0.5b-lora-text-to-sql-smoke/best_adapter
python -m json.tool artifacts/runs/qwen2.5-0.5b-lora-text-to-sql-smoke/run_state.json
```

Clean up, so that the later Colab smoke test starts fresh:

```bash
rm -rf artifacts/runs/qwen2.5-0.5b-lora-text-to-sql-smoke
```

```bash
git add -A
git commit -m "Add training with resume"
git push
```

## You're done when

- [ ] You can list what's in a checkpoint, and why the optimizer state matters.
- [ ] You can explain why `load_best_model_at_end` wouldn't work here.
- [ ] You can explain how the best adapter survives a disconnect.
- [ ] You can explain how `train_seconds` stays right across sessions.
- [ ] You can explain how the TensorBoard charts continue after a crash.
- [ ] You can explain what `require_resume` protects against.
- [ ] `diff src/train.py answer-key/src/train.py` is silent.

Next: [Chapter 33: Running the real training](33-run-training.md)
