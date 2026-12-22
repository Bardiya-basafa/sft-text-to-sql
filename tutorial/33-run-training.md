# Chapter 33: Running the real training

**Runs on:** Colab with a T4.

Today you train for real. You start with a smoke test, so that if anything's wrong, you find out in minutes rather than in an hour.

## Prepare the session

Open a new Colab notebook on a T4. Make sure `HF_TOKEN` is in Secrets, with notebook access on.

**Cell 1:**

```python
!git clone --depth 1 https://github.com/YOUR-USERNAME/text-to-sql-rebuild.git
%cd text-to-sql-rebuild
!pip install -q -r requirements.txt
```

**Cell 2:**

```python
from google.colab import userdata
import os

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

**Cell 3:** check everything.

```python
!python -m src.runtime --preflight --config configs/lora_qwen05b.yaml --smoke
```

You need to see `Preflight passed.`

## Step 1: the smoke test

This runs 4 training steps and tests a real disaster. `--stop-after-steps 2` stops training partway, as if Colab had killed it. The second command deletes all local checkpoints, so the **only** way to continue is from the Hub, and `--require-resume` makes it fail if that doesn't work.

**Cell 4:**

```python
!python -m src.train --config configs/lora_qwen05b.yaml --smoke --stop-after-steps 2
```

Check for: both `Verified` lines, then `Fresh start.`, then `New best adapter at step 2`, then `Stopped on request at step 2.`

**Cell 5:**

```python
!python -m src.train --config configs/lora_qwen05b.yaml --smoke --wipe-local-checkpoints --require-resume
```

Check for: `Resuming from .../hub_resume/last-checkpoint (step 2)`, and a final JSON summary with `"global_step": 4` and `"resumed_from_step": 2`.

**That line is the proof that recovery works.** Your checkpoint left the machine, was deleted from the machine, came back, and training carried on.

Have a look at these in your browser:

- **Hub:** your private repo `qwen2.5-0.5b-lora-text-to-sql-smoke-checkpoints`, with its `last-checkpoint/` folder.
- **Hub:** your `sft-text-to-sql-artifacts` repo, under `runs/`.
- **Hub:** in that same run folder, `tensorboard/` holds log files from both commands, and `loss_curve.png` shows one unbroken history.

If you need to run the smoke test again, clear the old state first, because a finished smoke run says "Training already finished":

```python
!python -c "from src.config import load_config; from src.hub import clean_smoke_state; clean_smoke_state(load_config('configs/lora_qwen05b.yaml', smoke=True))"
```

### If something goes wrong

| Message | Meaning | What to do |
|---|---|---|
| `Package pins not satisfied` | `pip install` didn't take | Rerun the install. Choose Runtime > Restart session. Rerun. |
| `No GPU found` | No T4 attached | Runtime > Change runtime type |
| `HF_TOKEN is read-only` | The wrong kind of token | Make a Write token, and update the secret |
| `No training chat template ... matches` | The templates differ from Qwen's | Send Claude the message: it prints the expected render |
| `Labels are not limited to assistant tokens` | The label mask is wrong | Send Claude the message |
| `SFTConfig no longer accepts` | A TRL version mismatch | Check the pins, then send Claude the message |
| `Expected a checkpoint to resume from` | The Hub upload didn't arrive | Check the checkpoint repo in your browser. Send Claude the log. |
| `CUDA out of memory` | The batch doesn't fit | See "Out of memory" below |

Remember that no one has run this code before you. A real bug here is a useful finding. Copy the whole output and send it to Claude, along with your `diff` result.

## Step 2: real training

**Before cell 6,** open the charts. A notebook runs one cell at a time, so this has to come before the training starts:

```python
%load_ext tensorboard
%tensorboard --logdir artifacts/runs
```

**Cell 6:**

```python
!python -m src.train --config configs/lora_qwen05b.yaml
```

Nothing else has to change. In this chapter's order, your data is already on the Hub, so it's restored, not rebuilt.

Keep the browser tab open. Colab may disconnect an idle session. Use TensorBoard's refresh button to see new points.

### What you'll see, in order

```text
GPU: {'gpu_name': 'Tesla T4', 'gpu_total_gb': ...}
Train: 99xx | Val: 49x | max_length: ...
Training chat template renders identically to the official template.
trainable params: ... || all params: ... || trainable%: ...
Optimizer steps: ...
Verified ... trainable float32 LoRA tensors.
Verified labels on 4 examples: loss covers assistant tokens only.
Fresh start.
```

Then a progress bar, with lines like `{'loss': ..., 'grad_norm': ..., 'learning_rate': ...}` every 10 steps. Every 125 steps, there's a validation pass and a checkpoint.

### Check the speed right away

The progress bar shows something like `50/1244 [01:30<35:00, 1.71s/it]`.

| Part | Meaning |
|---|---|
| `50/1244` | Optimizer steps done, out of the total |
| `[01:30<35:00` | Time so far, then the estimated time left |
| `1.71s/it` | Seconds per step |

The 30-45 minute target is an estimate that nobody has measured yet. Your bar is the first real measurement. Don't forget that each validation pass and checkpoint adds time, on top of the bar's estimate.

If the estimated total is far outside your target, stop, and change `num_train_epochs` in the YAML. For example, 1 epoch rather than 2 cuts the time in half. Then push the change and restart.

### Read the charts

In TensorBoard, tick the run whose name has no `-smoke`.

| Chart | What you hope to see | Worrying sign |
|---|---|---|
| `train/loss` | Falls fast at the start, then flattens | Flat from the start, or `nan` |
| `eval/loss` | Falls, then flattens, near the train loss | Rises steadily while train loss falls: overfitting. `best_adapter` handles this. |
| `train/learning_rate` | Rises for the first 5%, then a smooth cosine fall. Just like your Chapter 26 lab. | Anything else |
| `train/grad_norm` | Bumpy but stable | Huge spikes, or `nan` |

GPU memory isn't charted during training. The peak is measured and appears in the final summary, and as `train/peak_vram_allocated_gb` in TensorBoard. Compare it with your Chapter 28 measurements.

Each time the validation loss hits a new low, the log says `New best adapter at step N`.

## Step 3: test the disconnect for real

You have tested this at small scale. Now do it at full scale. It's scary the first time, and that's why you should do it once.

Once you've seen a checkpoint saved at step 250 or later:

1. **Runtime > Disconnect and delete runtime.** Everything on that machine is gone.
2. Connect again. Run cells 1, 2 and 3. Preflight needs `--smoke` removed:

```python
!python -m src.runtime --preflight --config configs/lora_qwen05b.yaml
```

3. Run cell 6 again, the same command.

You should see:

```text
Resuming from .../hub_resume/last-checkpoint (step 250)
```

Open TensorBoard again, and **the earlier points are still there,** because the logs were restored from the Hub. The progress bar jumps to step 250.

Keep in mind that `train_seconds` counts both sessions' time, but not the gap in between.

## Out of memory

If you see `CUDA out of memory` during training, change these in the YAML:

```yaml
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
```

The effective batch size stays at 16, and memory use falls by about half. Push the change, then restart. A checkpoint made with different settings may not resume cleanly, so if you changed these, it's cleaner to delete the checkpoint repo on the Hub and start over.

## Step 4: read the final numbers

Training ends with a JSON summary. Write these down:

| Field | Meaning |
|---|---|
| `global_step` | Total updates |
| `resumed_from_step` | The last step resumed from. Non-zero is proof of a recovery. |
| `train_seconds` | Real training time, across sessions |
| `train_loss` | The average training loss |
| `best_eval_loss`, `best_step` | The best validation result, and when it happened |
| `final_eval_loss` | The validation result at the end. If this is higher than best, it began overfitting. |
| `trainable_parameters` | How many numbers you trained |
| `peak_vram_allocated_gb`, `peak_vram_reserved_gb` | How close you came to the limit |

**Is `best_step` near the end?** Then more training might have helped. **Is it far before the end?** Then the extra steps weren't helping. Either way, `best_adapter` holds the best one.

Check that `best_adapter/` and `train_metrics.json` are in your artifacts repo on the Hub. Then disconnect the runtime.

**Congratulations. You've trained an AI model.** You don't yet know if it's any good. The loss going down doesn't prove the SQL is right. That's what the next chapter's final exam is for.

## You're done when

- [ ] The smoke test passed, with `"resumed_from_step": 2`.
- [ ] Real training finished, and you've got the final JSON summary.
- [ ] You read the charts, and can say whether it overfit.
- [ ] You disconnected partway through, and saw training resume on the same charts.
- [ ] `best_adapter/` is on the Hub.
- [ ] You've written down your training time and your peak VRAM.

Part 7 is finished.

Next: [Chapter 34: `ship.py`](34-ship.md)
