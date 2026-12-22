# Chapter 30: Weights & Biases

**Runs on:** your laptop.

## What it's for

Training prints numbers for an hour. If the session dies, the output goes with it. And you can't look at a wall of numbers and see a trend.

**Weights & Biases** (W&B, or `wandb`) is a website that your training sends its numbers to. You get live charts, which you can look at from your phone, and they stay there forever. You can compare runs side by side, too.

**Think of it like this:** a flight recorder. Whatever happens to the plane, the record survives.

## Set it up

**Build it.**

1. Sign up at <https://wandb.ai>. The free tier is enough.
2. Find your API key at <https://wandb.ai/authorize>. It's another secret, so treat it like your HF token.
3. Give it to your terminal without showing it:

```bash
read -s WANDB_API_KEY
export WANDB_API_KEY
```

4. On Colab, add it to Secrets with the name `WANDB_API_KEY`, and turn on notebook access. On Kaggle, use Add-ons > Secrets.

`wandb` is already installed, from `requirements.txt`.

## Your first run

**Try it.** Make `labs/lab_wandb.py`. It fakes a training run, so you can learn the dashboard with no GPU.

```python
import math
import random

import wandb

run = wandb.init(
    project="wandb-playground",
    name="fake-training",
    config={"learning_rate": 0.0002, "batch_size": 8, "note": "just practising"},
)
print("Open this:", run.url)

rng = random.Random(0)
for step in range(1, 201):
    train_loss = 2.5 * math.exp(-step / 40) + 0.2 + rng.random() * 0.05
    wandb.log({"train/loss": train_loss, "train/learning_rate": 0.0002 * (1 - step / 200)}, step=step)
    if step % 25 == 0:
        val_loss = 2.5 * math.exp(-step / 40) + 0.3
        wandb.log({"eval/loss": val_loss}, step=step)

run.summary["best_eval_loss"] = 0.32
run.finish()
```

Run it with `python -m labs.lab_wandb`, and open the URL it prints.

The pieces:

| Word | Meaning |
|---|---|
| **Project** | A folder of related runs |
| **Run** | One training session |
| **`config`** | The settings for that run, saved with it so you can filter and compare |
| **`wandb.log({...}, step=n)`** | Record some numbers at a given step. Each name becomes a chart. |
| **`summary`** | Final values for the run, shown in the runs table |
| **`run.finish()`** | Mark it complete |

On the website, look at the charts, click **Overview** to see the `config` and `summary`, then **System** to see CPU and memory charts, which W&B records automatically. On a GPU, that page includes GPU memory and use.

A name like `train/loss` groups charts into sections by what's before the slash.

Run the lab again, changing `name="fake-training-2"` and the `40` to `20`. On the project page, both runs appear on the same chart. That's how you compare experiments.

## Resuming a run

This matters here. If Colab dies during training, you don't want the second half on a new, separate chart. W&B can continue a run if you give it the same id.

**Try it.** Make `labs/lab_wandb_resume.py`:

```python
import sys

import wandb

part = int(sys.argv[1])
start = 1 if part == 1 else 51

run = wandb.init(project="wandb-playground", id="resume-demo-1", name="resume-demo", resume="allow")
print("step when starting:", run.step)
for step in range(start, start + 50):
    wandb.log({"value": step * 0.1}, step=step)
run.finish()
```

```bash
python -m labs.lab_wandb_resume 1
python -m labs.lab_wandb_resume 2
```

The website shows **one** run, with one unbroken line. `resume="allow"` means "continue this id if it exists, otherwise start it".

W&B ignores any logged step that's lower than one it's already seen, and warns you. That's normal after a resume. The trainer goes back to its last checkpoint, which can be slightly before the crash.

## How the project uses it

The project never calls `wandb.log` itself. The Trainer does it. You set one option:

```python
"report_to": "wandb" if os.environ.get("WANDB_API_KEY") else "none",
```

And the other details travel by environment variable, set in `configure_process_env` and in `train()`:

| Variable | Purpose |
|---|---|
| `WANDB_PROJECT` | The project name, `sft-text-to-sql` |
| `WANDB_WATCH=false` | Don't log every gradient |
| `WANDB_LOG_MODEL=false` | Don't upload model files |
| `WANDB_RUN_ID` | The run's id, stored in `run_state.json` so it survives a disconnect |
| `WANDB_RESUME=allow` | Continue that id if it exists |

The `run_name` setting becomes the run's display name. At the end of training, `train.py` adds the final metrics to the run's summary and calls `wandb.finish()`.

So with no key at all, everything still works, without the charts.

## Tidy up

You can delete the playground project from its page, in **Project settings**. The next chapters only use `sft-text-to-sql` and `sft-text-to-sql-smoke`.

## You're done when

- [ ] Your fake run shows charts on the website.
- [ ] You can explain the difference between `config`, `log` and `summary`.
- [ ] You've compared two runs on one chart.
- [ ] You've resumed a run with the same id, and seen one unbroken line.
- [ ] `WANDB_API_KEY` is in your Colab secrets.
- [ ] You can explain why the run id has to be saved somewhere that survives a disconnect.

Next: [Chapter 31: `train.py` part 1](31-train-setup.md)
