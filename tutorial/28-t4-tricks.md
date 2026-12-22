# Chapter 28: Fitting training on a small GPU

**Runs on:** Colab with a T4.

A T4 has about 15 GB of VRAM. Training uses far more memory than generating, because PyTorch has to remember enough to compute gradients. This chapter covers the four tricks that make it fit, and you'll measure each one.

## Where the memory goes

| Thing | Grows with |
|---|---|
| The model's weights | The model's size |
| Trainable weights' gradients | How many are trainable (LoRA keeps this small) |
| Optimizer memory | How many are trainable |
| **Activations**: the intermediate results of every layer, kept for `backward()` | Batch size x sequence length x number of layers |

Activations are usually the largest. So that's what most of the tricks target.

## Your measuring tool

**Try it.** New Colab notebook, on a T4.

```python
!pip install -q transformers==5.22.1 accelerate==1.15.0
```

```python
import gc

import torch
from transformers import AutoModelForCausalLM

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def peak(batch_size, length=128, checkpointing=False, autocast=True, weights=torch.float32):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(NAME, revision=REVISION, dtype=weights).to("cuda")
    model.config.use_cache = False
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    ids = torch.randint(0, 1000, (batch_size, length), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()

    used = torch.cuda.max_memory_allocated() / 1024**3
    del model, ids, loss
    gc.collect()
    torch.cuda.empty_cache()
    return round(used, 2)


print("baseline, batch 8:", peak(8), "GB")
```

This loads the full model and does one training step, training every weight. Later, LoRA will reduce that part. Your numbers will vary, so focus on the *differences*.

`gc.collect()` makes Python's garbage collector clean up right now, so that the next measurement starts clean.

## Trick 1: small batches

```python
for size in (2, 4, 8):
    print(f"batch {size}:", peak(size), "GB")
```

Memory grows with batch size. And it grows with length too:

```python
for length in (64, 128, 256):
    print(f"length {length}:", peak(8, length=length), "GB")
```

This is what Chapter 23's `max_length` was protecting you from.

## Trick 2: gradient accumulation

Small batches fit in memory, but they give noisy gradients. Accumulation gives you the benefit of a big batch, while using the memory of a small one.

Remember how gradients add up unless you clear them? Use that on purpose. Do two small batches and only then update:

```python
# Normal: batch of 16
loss = compute_loss(batch_of_16)
loss.backward()
optimizer.step()
optimizer.zero_grad()

# Accumulation: 2 batches of 8, the same effect as a batch of 16
for batch in two_batches_of_8:
    loss = compute_loss(batch) / 2      # divide, since gradients get added
    loss.backward()                     # gradients pile up
optimizer.step()
optimizer.zero_grad()
```

**Think of it like this:** you can only carry 8 books at a time, and you want to move 16 before deciding where the shelf goes. Make two trips, and then decide.

Your config: `per_device_train_batch_size: 8` and `gradient_accumulation_steps: 2`. The *effective batch size* is 16, at the memory cost of 8.

It's why "steps" can be confusing. A **batch** is one forward pass. An **optimizer step** is one weight update. Here, 2 batches make 1 step. `max_steps`, `eval_steps` and `save_steps` all count optimizer steps.

## Trick 3: gradient checkpointing

Normally every layer's intermediate results stay in memory until `backward()` needs them. **Gradient checkpointing** throws them away, and recalculates them when they're needed.

**Think of it like this:** rather than saving every page of your rough working, you save only the start of each section. If you need page 7 later, you redo the working from the start of that section. It takes more time and much less paper.

```python
print("off:", peak(8, checkpointing=False), "GB")
print("on: ", peak(8, checkpointing=True), "GB")
```

There should be a big drop. The cost is speed: perhaps 20-30% slower, because of the recalculating.

Two details from your code:

- **`use_reentrant=False`** selects the newer implementation of this feature, which PyTorch recommends and which plays well with PEFT.
- **`model.config.use_cache = False`** is required. The cache from Chapter 24 stores work for reuse while generating, and that conflicts with throwing work away. So during training it's off, and it gets switched back on before the model is saved.

## Trick 4: mixed precision, or fp16

Chapter 17 showed that a 16-bit float takes half the memory of a 32-bit one. **Mixed precision** runs the heavy calculations in 16 bits, and keeps the weights in 32.

```python
print("autocast off:", peak(8, autocast=False), "GB")
print("autocast on: ", peak(8, autocast=True), "GB")
```

It's faster and uses less memory. `torch.autocast` picks, for each operation, whether 16 bits is safe. That's the "mixed" part.

### The underflow problem and the grad scaler

Recall that `float16` can't hold very small numbers: `1e-8` becomes `0`. Gradients are often tiny. So in `float16`, many would silently round down to zero, and those knobs would stop learning.

The fix is a **gradient scaler**, and the idea is clever:

1. Before `backward()`, multiply the loss by a large number, such as 65,536.
2. All the gradients are now 65,536 times larger, so they no longer underflow.
3. Before updating the weights, divide them back down.

**Try it.**

```python
tiny = torch.tensor(1e-8)
print("float16 keeps it?     ", tiny.to(torch.float16).item())
scaled = tiny * 65536
print("scaled, then float16: ", scaled.to(torch.float16).item())
print("scaled back in float32:", scaled.to(torch.float16).float().item() / 65536)
```

The first prints 0. The last is close to `1e-8` again. You don't write this yourself: setting `fp16=True` makes the trainer do it.

### The crash this project avoids

**Break it.** The scaler divides the gradients back down, and it has to do this in `float32`. If your *weights* are `float16`, their gradients are too, and the scaler refuses.

```python
model = torch.nn.Linear(4, 4).to("cuda").to(torch.float16)
optimizer = torch.optim.AdamW(model.parameters())
scaler = torch.amp.GradScaler("cuda")

with torch.autocast("cuda", dtype=torch.float16):
    loss = model(torch.randn(2, 4, device="cuda", dtype=torch.float16)).sum()

scaler.scale(loss).backward()
try:
    scaler.unscale_(optimizer)
except ValueError as exc:
    print("ERROR:", exc)
```

You should see `Attempting to unscale FP16 gradients.` This is one of the most common errors in fine-tuning tutorials. Hence this rule:

> **Trainable weights must be `float32`. The calculations run in `float16` through autocast.**

That's why `train.py` loads the model with `dtype=torch.float32`, and why `verify_trainable_parameters` checks this before starting. For inference, there's no scaler, so `float16` weights are fine.

### What about bf16?

`bf16` has the range of `float32`, so it needs no scaler. It's the better option on modern GPUs. But the T4 doesn't support it, as you saw in Chapter 17. And TRL may turn `bf16` on by default if it's unset, so your code sets both flags explicitly: `fp16=True, bf16=False`.

## Trick 5: a memory setting

GPU memory can become *fragmented*: lots of small gaps, none big enough for the next request. It's like a car park with plenty of free spaces, but no two together. You can get an OOM with plenty of memory technically free.

`PYTORCH_ALLOC_CONF=expandable_segments:True`, from `configure_process_env`, lets PyTorch manage memory in a way that reduces this.

## Putting it together

```python
print("everything off, batch 16:", peak(16, autocast=False), "GB")
print("everything on,  batch 8: ", peak(8, checkpointing=True, autocast=True), "GB")
```

Write down both numbers. It's the same effective batch size for training, with a much smaller memory bill. And LoRA reduces it further, because only 2% of weights need gradients and optimizer memory.

In your project:

| Trick | Setting |
|---|---|
| Small batch | `per_device_train_batch_size: 8` |
| Accumulation | `gradient_accumulation_steps: 2` |
| Checkpointing | `gradient_checkpointing: True` |
| Mixed precision | `fp16: True` |
| Only train a little | LoRA |
| Short sequences | `max_length` chosen from data |

If training hits an OOM on a T4, the first thing to try is `per_device_train_batch_size: 4` with `gradient_accumulation_steps: 4`. The effective batch size stays at 16, with half the memory.

Disconnect your runtime now to save quota.

## You're done when

- [ ] You've measured each trick's effect on real memory use.
- [ ] You can explain gradient accumulation using the books picture.
- [ ] You can explain the difference between a batch and an optimizer step.
- [ ] You can explain gradient checkpointing, and what it costs.
- [ ] You can explain why `use_cache` has to be off during training.
- [ ] You can explain what the grad scaler does, and why.
- [ ] You've seen the `Attempting to unscale FP16 gradients` error, and can explain why the weights have to be `float32`.

Next: [Chapter 29: TRL, Accelerate and your first fine-tune](29-trl.md)
