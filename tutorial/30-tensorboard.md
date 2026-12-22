# Chapter 30: TensorBoard

**Runs on:** your laptop.

## What it's for

Training prints numbers for an hour. If the session dies, the output goes with it. And you can't look at a wall of numbers and see a trend.

**TensorBoard** fixes both. Your training writes its numbers to small log files, and TensorBoard turns those files into charts in your browser. There's no account, no key and no website. The files are yours.

**Think of it like this:** a flight recorder, and the machine that reads it. Training writes the recording. TensorBoard plays it back.

`tensorboard` is already installed, from `requirements.txt`.

## Your first run

**Try it.** Make `labs/lab_tensorboard.py`. It fakes a training run, so you can learn the charts with no GPU.

```python
import math
import random
import sys

from torch.utils.tensorboard import SummaryWriter

name = sys.argv[1]
speed = float(sys.argv[2])

rng = random.Random(0)
with SummaryWriter(log_dir=f"artifacts/playground/{name}") as writer:
    for step in range(1, 201):
        train_loss = 2.5 * math.exp(-step / speed) + 0.2 + rng.random() * 0.05
        writer.add_scalar("train/loss", train_loss, step)
        if step % 25 == 0:
            writer.add_scalar("eval/loss", 2.5 * math.exp(-step / speed) + 0.3, step)
```

Run it twice, with different settings, then start TensorBoard:

```bash
python -m labs.lab_tensorboard slow 40
python -m labs.lab_tensorboard fast 20
tensorboard --logdir artifacts/playground
```

Open the address it prints, usually <http://localhost:6006>. Press `Ctrl+C` in the terminal when you've finished.

The pieces:

| Word | Meaning |
|---|---|
| **Run** | One folder of log files. The folder's name is the run's name. |
| **`log_dir`** | The folder this run writes to |
| **`add_scalar(name, value, step)`** | Record one number at a given step. Each name becomes a chart. |
| **`--logdir`** | The parent folder. TensorBoard shows every run inside it. |

Both runs appear on the same chart, in different colours. That's how you compare experiments. A name like `train/loss` groups charts into sections by what's before the slash.

The **Smoothing** slider draws a calmer line through noisy points. Turn it to 0 to see the real values.

## Resuming a run

This matters here. If Colab dies during training, you don't want the second half on a new, separate chart.

**Try it.** Make `labs/lab_tensorboard_resume.py`:

```python
import sys

from torch.utils.tensorboard import SummaryWriter

start = 1 if sys.argv[1] == "1" else 51

with SummaryWriter(log_dir="artifacts/playground/resume-demo") as writer:
    for step in range(start, start + 50):
        writer.add_scalar("value", step * 0.1, step)
```

```bash
python -m labs.lab_tensorboard_resume 1
python -m labs.lab_tensorboard_resume 2
ls artifacts/playground/resume-demo
```

There are **two** log files in one folder, and TensorBoard shows **one** run with one line. The rule is simple: same folder, same run.

So continuing the charts after a disconnect means getting the old files back into the folder before training starts again. The project already does that for everything in the run folder, through the Hub.

After a real resume, you may see a few steps drawn twice. The trainer goes back to its last checkpoint, which can be slightly before the crash, and logs those steps again. That's normal.

## How the project uses it

The project never calls `add_scalar` itself. The Trainer does it. You set one option:

```python
"report_to": "tensorboard",
```

And one environment variable, set in `train()`, that says where to write:

```python
os.environ["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tensorboard")
```

That puts the logs inside the run folder, so they're synced to your private artifacts repo with everything else.

## Build it: the loss curve image

TensorBoard needs a live server, and Kaggle doesn't reliably show one inside a notebook. So the project also saves a plain picture at the end of training. A picture works everywhere, including on a finished Kaggle version page.

It needs no log files. The Trainer keeps every logged number in a list called `log_history`, and saves it in each checkpoint. After a resume, the list still covers the whole run.

This is ordinary matplotlib, like the token-length chart in Chapter 23, so copy it and read it through:

```bash
cp answer-key/src/curves.py src/curves.py
cp answer-key/tests/test_curves.py tests/test_curves.py
python -m pytest tests/test_curves.py
```

`loss_series` sorts the list into training and validation points. It's separate from the drawing, so it can be tested without drawing anything.

## Tidy up

```bash
rm -rf artifacts/playground
```

## You're done when

- [ ] You've seen your two fake runs on one chart.
- [ ] You can explain what `--logdir` points at.
- [ ] You've resumed a run in the same folder, and seen one line.
- [ ] You can explain why the logs have to be saved somewhere that survives a disconnect.
- [ ] `tests/test_curves.py` passes.

Next: [Chapter 31: `train.py` part 1](31-train-setup.md)
