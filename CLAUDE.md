# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Fine-tunes Qwen2.5 with LoRA/QLoRA to turn a question plus a table schema into SQLite SQL. The real
runtime is a free Colab or Kaggle T4 whose session can vanish at any time; most design choices follow
from that. Only the CPU tests are meant for a machine without a GPU.

## Commands

```bash
make test                                             # all CPU tests
python -m pytest tests/test_sql_eval.py               # one file
python -m pytest tests/test_prompts.py -k extraction  # one test by name
python -m compileall -q src space tests               # the other CI check

make smoke        # tiny end-to-end GPU run, including a simulated disconnect and resume
make lora         # full LoRA run; make qlora for the QLoRA run compared with it
make clean-smoke  # delete smoke state, locally and on the Hub
make readme       # fill the README results from the Hub (no GPU); readme-lora for LoRA only

# Selected steps: preflight,data,baseline,train,merge,eval,report,ship,space
python -m src.pipeline --config configs/lora_qwen05b.yaml --steps eval,report
```

The tests need only `pytest` and `PyYAML`, at the versions pinned in `.github/workflows/ci.yml`. No
linter is configured. `make smoke`, `lora` and `qlora` create or publish Hugging Face repos when signed
in, and `make publish` creates the GitHub repo and pushes.

## Architecture

**Process model.** `src/pipeline.py` maps each step to `python -m src.<module>` commands and runs each in
its own process, so GPU memory is released between steps. Notebooks are thin wrappers that call the same
modules through `runtime.run_module`; logic belongs in `src/`, not in cells. Secrets and platform state
reach the subprocesses through environment variables (`HF_TOKEN`, `SFT_HUB_LOGIN`, `SFT_ARTIFACTS`).

**State and resume.** All state lives under `artifacts_dir()`: `data/`, `runs/<run_name>/`,
`evals/<run_name>__{base,finetuned}/`. Steps call `restore_artifacts` at the start and `sync_artifacts`
as they progress, mirroring to one private Hub dataset repo. Training checkpoints go to a separate
`<run_name>-checkpoints` model repo. Hub sync failures warn instead of raising, and everything must also
work with no Hub login (`hub_enabled()` is false). Drive is an optional second store: mounted on Colab,
mirrored with rclone by `src/drive.py` on Kaggle.

**What makes a step skip work:**

- Data splits: reused while the split settings match.
- Eval predictions: reused while the fingerprint in `evaluate.py` matches (prompt, model, test ids,
  adapter weights and so on). Scoring always reruns. Add any new input that affects generation to it.
- Merge: reused while the adapter hash matches.
- Training: skipped whenever `train_metrics.json` exists, **with no config check**. After changing
  hyperparameters, use a new `run_name`, or the old run is reused or resumed.

**Smoke mode** (`apply_smoke` in `src/config.py`) shrinks the config and adds `-smoke` to the run name and
Hub repos. `clean_smoke_state` deletes repos based on that suffix, so any new repo or path a smoke run
writes needs it too.

**Scoring** (`src/sql_eval.py`, standard library only). The dataset has schemas but no rows, so execution
accuracy compares results on several seeded in-memory SQLite databases, filled with values derived from
the literals in both queries. A prediction must match on all of them. Model output is untrusted: it runs
behind an authorizer, a timeout and a row cap. Splits are assigned by schema hash, so test schemas never
appear in training.

**Training** (`src/train.py`) checks before training that the chat template renders exactly like Qwen's,
that labels cover only the assistant answer, and that only float32 LoRA weights are trainable. The best
adapter is tracked by `DurableRunCallback`, not `load_best_model_at_end`, which would not survive losing
the local disk. The LoRA run is merged before eval and shipping; the QLoRA run ships as an unmerged
adapter with no Space.

## Constraints that are easy to break

- **Import weight.** `src/runtime.py` and `src/drive.py` are imported in the notebook kernel before
  packages are installed, so they must stay standard library only at import time. CI has no torch or
  transformers, so modules the tests import must load heavy packages inside functions. `src/train.py` and
  `src/generate.py` are the exceptions.
- **`configure_process_env()` must run before torch is imported.** It pins one GPU, because Kaggle's
  T4 x2 would otherwise trigger DataParallel.
- **T4 precision.** No bf16. The LoRA run keeps float32 weights under fp16 autocast, because fp16 weights
  crash the grad scaler. `SFTTrainer` casts the adapter to bf16 on 4-bit models, so `train()` casts it back
  to float32 after building the trainer and before the optimizer exists.

## Copies to keep in sync

- `space/app.py` duplicates the prompt and SQL extraction code in `src/prompts.py` so the Space is
  self-contained (tested).
- Package pins: `requirements.txt`, `space/requirements.txt` and `sdk_version` in `space/README.md`
  (tested), plus `ci.yml` and the `pip install` line in `README.md` (not tested). torch is deliberately
  unpinned in the root file, to use the image's CUDA build.
- `notebooks/` and `notebooks/kaggle/` must run the same modules in the same order, and be committed
  without outputs (tested).
- Both configs must share data and hyperparameters so the LoRA vs QLoRA comparison is fair (tested).
- `tutorial/` walks through rebuilding these files and has readers diff against them, in places by line
  number. Update the matching chapter when code changes.
- `README.md` results sit between `<!-- RESULTS:... -->` markers that `src/report.py` fills. Do not edit
  them by hand.
