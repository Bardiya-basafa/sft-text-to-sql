# Teach a Tiny Model a New Job

[![CI](https://github.com/Bardiya-basafa/sft-text-to-sql/actions/workflows/ci.yml/badge.svg)](https://github.com/Bardiya-basafa/sft-text-to-sql/actions/workflows/ci.yml)

Fine-tune Qwen2.5-0.5B-Instruct with LoRA to turn a natural-language question plus a table schema
into SQL, on a free T4 GPU. The pipeline covers evaluation, training, packaging and a live demo,
and it can resume after a session disconnects.

| | |
|---|---|
| **Model** | `<hf-username>/qwen2.5-0.5b-text-to-sql` |
| **Demo** | `<hf-username>/text-to-sql-demo` |
| **Base model** | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| **Data** | [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) |
| **Experiment tracking** | TensorBoard, saved with each run |

## Results

Scored on 200 test examples whose schemas never appear in training. The same prompt and SQL
extraction apply to both models.

<!-- RESULTS:base_vs_finetuned:START -->
| Metric | Base | Fine-tuned |
|---|---|---|
| Execution accuracy | _fill in_ | _fill in_ |
| Exact match | _fill in_ | _fill in_ |
| Valid SQL rate | _fill in_ | _fill in_ |
| Execution accuracy on empty tables (inflated, reference only) | _fill in_ | _fill in_ |
| Peak VRAM at inference (allocated) | _fill in_ | _fill in_ |
| Seconds per example | _fill in_ | _fill in_ |
<!-- RESULTS:base_vs_finetuned:END -->

### LoRA vs QLoRA

Same data split and hyperparameters, on a larger model loaded in 4-bit.

<!-- RESULTS:lora_vs_qlora:START -->
| Model | Quantization | Execution accuracy | Exact match | Train peak VRAM (allocated) | Train peak VRAM (reserved) | Eval peak VRAM | Train time | Trainable params |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | none | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Qwen/Qwen2.5-1.5B-Instruct | 4-bit NF4 | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
<!-- RESULTS:lora_vs_qlora:END -->

### Example outputs

<!-- RESULTS:examples:START -->
_Fill in from `artifacts/results/<run_name>_examples.md`, or run `make readme`._
<!-- RESULTS:examples:END -->

## How execution accuracy is measured

The dataset provides `CREATE TABLE` statements but no rows, and on empty tables nearly any valid
query returns the same empty result. So each comparison runs on 3 seeded SQLite databases filled
with synthetic rows built from the literals in both queries, including values on either side of
each comparison. A prediction counts only if it matches the gold result on all 3.

- Results compare as multisets, or as ordered lists when the gold query has a top-level `ORDER BY`.
- The empty-table score is reported for reference, to show how much it inflates accuracy.
- Model output is untrusted: queries run in memory, read-only, with a timeout and a row cap.
- Splits are assigned by a hash of the schema text, so test schemas are unseen in training.

## Setup

**1. Publish the repo.** The notebooks clone from GitHub. Requires an authenticated `gh`.

```bash
bash scripts/publish_github.sh
```

If you use a different GitHub account or repo name, update `REPO_URL` in the notebooks.

**2. Connect Hugging Face.** Checkpoints and the finished model are saved to your account. Either:

- **Sign in with your browser.** Do nothing in advance. The first cell prints a link; open it and
  approve. You repeat this in each new session, and someone has to be there to do it.
- **Add a token as a secret** named `HF_TOKEN`, with write access, from
  [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). On Colab use the key icon
  in the sidebar, on Kaggle use Add-ons > Secrets. Kaggle's Save & Run All needs this one.

To run without a Hugging Face account, see [below](#without-a-hugging-face-account).

**3. Select the GPU.** Colab opens with a T4 selected. On Kaggle, choose GPU T4 x2 and turn Internet
on, which needs a phone-verified account. The code uses one of the two GPUs, and stops with a clear error if Kaggle assigns a P100.

### Without a Hugging Face account

Set `USE_HF = False` in the notebook. The base models and dataset are public, so training, evaluation
and the report still work. What changes:

- **Nothing is published.** The finished model is prepared in the artifacts folder instead: `merged/`
  for LoRA or `release/` for QLoRA, under `runs/<run_name>/`.
- **Nothing is backed up to the Hub.** Set `USE_DRIVE = True` to be able to resume in a new session.
  Without it, a session that ends early loses its progress.
- **Use `00_run_all`** if Drive is off, because the step-by-step notebooks can then only share results
  within one session.
- **Downloads are anonymous,** so the Hub may rate-limit them. If one fails, wait and run again.

To publish later, keep the artifacts on Drive, then run again with `USE_HF = True`.

### Google Drive on Kaggle (optional)

Progress is saved to the Hugging Face Hub unless `USE_HF = False`. `USE_DRIVE = True` also keeps it in
`MyDrive/sft-text-to-sql/artifacts`, the same folder on both platforms, so a run started on one can
continue on the other. Do not run both on it at the same time.

| | Colab | Kaggle |
|---|---|---|
| How it works | Mounts Drive | Restores the folder at the start, then mirrors changes every 2 minutes and after each step |
| Login | Asks in the notebook | One-time setup below, then unattended |
| Lost at most if killed | Unflushed writes | About 2 minutes, plus any upload in progress |

Kaggle cannot mount Drive, so it uses [rclone](https://rclone.org). One-time setup:

1. In the [Google Cloud console](https://console.cloud.google.com/), create a project, enable the
   Google Drive API, and create an OAuth client of type **Desktop app**. Publish the app under
   Audience, because logins for an app in testing mode expire after a week. rclone has a
   [step-by-step guide](https://rclone.org/drive/#making-your-own-client-id).
2. On your own computer, [install rclone](https://rclone.org/downloads/) and run
   `bash scripts/setup_kaggle_drive.sh`. It opens a browser to log in, then prints one line.
3. On Kaggle, save that line as the secret `GDRIVE_RCLONE_CONF` and tick it for the notebook.

That secret gives full access to your Drive, so treat it like a password. To revoke it, remove the app
in your [Google account connections](https://myaccount.google.com/connections). Files deleted by the
mirror, such as old checkpoints, go to the Drive trash.

## How to run

### Everything at once

Open `00_run_all` in [Colab](https://colab.research.google.com/github/Bardiya-basafa/sft-text-to-sql/blob/main/notebooks/00_run_all.ipynb) or [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/bardiya-basafa/sft-text-to-sql/blob/main/notebooks/kaggle/00_run_all.ipynb), and choose Run all.

1. Keep `SMOKE = True` for the first run. It takes a few minutes, tests every step on a tiny subset,
   stops training partway, deletes the local checkpoints, and requires training to resume from the
   Hub. It writes only to private `*-smoke` repos.
2. Set `SMOKE = False` and run all again for the real run.
3. Set `RUN_QLORA = True` to add the bonus run.

The report step ends with a `SEND THIS BACK` block holding the metrics and environment details.

**Unattended:** on Kaggle, Save Version > Save & Run All keeps going with the browser closed. It needs the
`HF_TOKEN` secret.

### Step by step

The links open Colab. The Kaggle versions are in [`notebooks/kaggle/`](notebooks/kaggle), with an Open in
Kaggle badge at the top of each. Each notebook runs top to bottom on its own, restores what it needs from the Hub, and stops at the
first error.

| Step | Notebook | What it does | Estimated time on a T4 |
|---|---|---|---|
| 1 | [`01_baseline_eval`](https://colab.research.google.com/github/Bardiya-basafa/sft-text-to-sql/blob/main/notebooks/01_baseline_eval.ipynb) | Runs the CPU tests, then evaluates the base model on 200 test examples | 5 min |
| 2 | [`02_data_prep`](https://colab.research.google.com/github/Bardiya-basafa/sft-text-to-sql/blob/main/notebooks/02_data_prep.ipynb) | Builds the splits and chat records, and picks `max_length` | 3 min |
| 3 | [`03_train_lora`](https://colab.research.google.com/github/Bardiya-basafa/sft-text-to-sql/blob/main/notebooks/03_train_lora.ipynb) | Trains LoRA, logging to TensorBoard | 30-45 min target |
| 4 | [`04_final_eval_and_ship`](https://colab.research.google.com/github/Bardiya-basafa/sft-text-to-sql/blob/main/notebooks/04_final_eval_and_ship.ipynb) | Merges, evaluates, reports, pushes the model, deploys the Space | 10 min |
| 5 | [`05_qlora_bonus`](https://colab.research.google.com/github/Bardiya-basafa/sft-text-to-sql/blob/main/notebooks/05_qlora_bonus.ipynb) | Runs the QLoRA pipeline and compares it with LoRA | 1.5-3 hours |

These times are estimates until your first run replaces them.

### Training charts

On Colab, notebooks 00, 03 and 05 open TensorBoard above the training cell. On both platforms the loss
curve is shown after training and saved as `runs/<run_name>/loss_curve.png` in the artifacts. To
browse the full logs later, download the private `sft-text-to-sql-artifacts` dataset repo and run
`tensorboard --logdir runs` inside it.

### After a disconnect

Run the same notebook again. Nothing else is needed.

| Work | Saved to | Lost at most |
|---|---|---|
| Data splits | Private Hub dataset repo | Nothing, because the splits are deterministic |
| Eval predictions | Private Hub dataset repo | 50 examples |
| Training checkpoints | Private Hub model repo, plus Drive if `USE_DRIVE = True` | 125 optimizer steps |
| Best adapter and peak VRAM | Private Hub dataset repo | The latest eval interval |
| TensorBoard logs and loss curve | Private Hub dataset repo | Points since the last checkpoint, which are logged again on resume |

### Command line

The notebooks call these same commands.

```bash
make test                    # CPU tests
make smoke                   # tiny end-to-end run, including a Hub resume
make lora                    # steps 1-4
make qlora                   # step 5
make clean-smoke             # delete smoke state and *-smoke repos
make readme                  # fill this README's results from the Hub
python -m src.pipeline --config configs/lora_qwen05b.yaml --steps eval,report
```

`make readme` needs no GPU. Run it on your own machine with `HF_TOKEN` set, after
`pip install huggingface_hub==2.4.0 PyYAML==6.0.3`. Use `make readme-lora` if only the LoRA run has
finished.

## Automation

| What | How |
|---|---|
| One-command pipeline | `src/pipeline.py` runs each step in its own process and skips finished work |
| Resume | Every step restores its state from the Hub on start |
| Pre-run checks | `src/runtime.py` checks package pins, the GPU and the Hub token before any long run |
| Pre-training checks | `src/train.py` stops if the chat template, assistant-only labels or adapter weights are wrong |
| Stale result protection | Eval discards saved predictions if the prompt, test set or adapter changes |
| Model card | `src/ship.py` writes it from the run's real metrics |
| Space deploy | `src/ship.py` creates the Space, sets `MODEL_ID` and uploads `space/` |
| README results | `make readme` replaces the tables and examples above |
| CI | GitHub Actions runs the CPU tests and compile checks on every push |
| Drift checks | Tests fail if the Space's prompt code or package pins differ from `src/` |

## Repo layout

```text
configs/    YAML hyperparameters for the LoRA and QLoRA runs
notebooks/  One Colab notebook per step, plus 00_run_all
  kaggle/      The same notebooks for Kaggle
scripts/    GitHub publishing and Kaggle Drive setup
space/      Gradio app, requirements and Space metadata
src/
  config.py    Typed YAML config and smoke mode
  curves.py    Loss curve image
  data.py      Schema-disjoint splits, chat records, max_length selection
  drive.py     Google Drive mirror for Kaggle
  evaluate.py  Resumable batched eval
  generate.py  Model loading and deterministic generation
  hub.py       Hub namespace and artifact storage
  pipeline.py  Runs all steps
  prompts.py   Prompt format and SQL extraction
  report.py    Result tables, statistics and README filling
  runtime.py   Process setup, secrets and preflight checks
  ship.py      Merge, model card, push and Space deploy
  sql_eval.py  Exact match and execution accuracy
  train.py     SFTTrainer with LoRA or QLoRA
tests/      CPU-only pytest suite
tutorial/   Beginner's guide to rebuilding this project from an empty folder
```

## Configuration highlights

| Setting | LoRA run | QLoRA run |
|---|---|---|
| Model | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
| Weights | float32 | 4-bit NF4, fp16 compute |
| Precision | fp16, gradient checkpointing | fp16, gradient checkpointing |
| LoRA | r=16, alpha=32, dropout=0.05 | same |
| Target modules | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` | same |
| Batch | 8 x 2 accumulation | same |
| Learning rate | 2e-4, cosine, 5% warmup | same |
| Epochs | 2 | same |
| Ships as | Merged model plus Space | Adapter |

## Limitations

- 200 test examples give wide confidence intervals, so check the reported interval and McNemar
  p-value before trusting a small difference.
- Synthetic rows can miss differences that only real data would show, so execution accuracy is an
  upper bound on true semantic accuracy. `COUNT(*)` and `COUNT(col)` score the same because the
  generated rows contain no NULLs.
- Result order is only compared when the gold query has a top-level `ORDER BY`, and ties can still
  fall in any order.
- The dataset is mostly short single-table questions, so long joins and nested queries are weak spots.
- Column types in the dataset are inferred, and many numeric-looking columns are `VARCHAR`.
- The model targets SQLite and is not evaluated on other dialects.
- Generated SQL needs review before it runs against real data.

## Learn to build it

[`tutorial/`](tutorial/README.md) rebuilds this project step by step, starting from zero experience
with any of its tools.

## Credits

Base models are Apache 2.0, by the Qwen team. The dataset is CC BY 4.0, by b-mc2, built from WikiSQL
and Spider.
