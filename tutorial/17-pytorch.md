# Chapter 17: PyTorch and GPUs

**Runs on:** Colab with a T4. Start a new notebook, and choose the T4 runtime.

**PyTorch** (`torch`) is the maths engine underneath everything here. Transformers, PEFT and TRL are all built on it. You won't write much PyTorch
directly, but the project's code uses a few pieces, and error messages will mention them.

## Tensors

A *tensor* is a grid of numbers. That's all.

| Number of dimensions | Called | Example |
|---|---|---|
| 0 | A single number (scalar) | `7` |
| 1 | A row (vector) | `[1, 2, 3]` |
| 2 | A table (matrix) | A batch of token ids |
| 3 | A stack of tables | A batch of tokens, each one a list of numbers |

**Try it.** Each block is a cell.

```python
import torch

t = torch.tensor([1.0, 2.0, 3.0])
print(t)
print("shape:", t.shape)
print("dtype:", t.dtype)
print("device:", t.device)
```

A tensor has three properties, and most errors you'll ever see are about one of them being wrong.

- **shape:** the size in each dimension.
- **dtype:** how each number is stored.
- **device:** whether it lives on the CPU or the GPU.

```python
zeros = torch.zeros(2, 3)
print(zeros, zeros.shape)
print(torch.randn(2, 2))            # random numbers
print(torch.tensor([[1, 2], [3, 4]]).tolist())    # back to plain Python
print(torch.tensor(5).item())       # a single number back to Python
print(zeros.numel())                # how many numbers in total: 6
```

## Shapes in this project

A batch of tokenized text has the shape `(batch, sequence)`: how many examples, and how long each one is.

```python
ids = torch.tensor([
    [101, 102, 103, 104, 105],
    [201, 202, 203, 204, 205],
])
print(ids.shape)          # torch.Size([2, 5])
print(ids[0])             # the first example
print(ids[:, 0])          # the first token of every example
print(ids[:, 3:])         # from position 3 onward, in every example
```

The `:` means "everything in this dimension". You just learned the one piece of slicing that matters most:

```python
# from src/generate.py
completions = output[:, encoded["input_ids"].shape[1] :]
```

`generate` returns the prompt followed by the new tokens. If the prompt is 3 tokens long, `output[:, 3:]` keeps only the new tokens.

### Boolean masks

You can select using a true/false tensor.

```python
labels = torch.tensor([-100, -100, 5, 6, -100])
print(labels != -100)             # tensor([False, False,  True,  True, False])
print(labels[labels != -100])     # tensor([5, 6])
```

Hold on to that one. `-100` is how a label says "don't grade this position". Chapter 26 explains it, and the safety check in Chapter 31 uses this exact line.

## Maths

```python
a = torch.tensor([1.0, 2.0])
b = torch.tensor([3.0, 4.0])
print(a + b, a * b)                     # element by element
print(a.sum(), a.mean())

A = torch.randn(2, 3)
B = torch.randn(3, 4)
print((A @ B).shape)                    # matrix multiplication: (2, 3) @ (3, 4) = (2, 4)
```

`@` is matrix multiplication. Neural networks are mainly this, repeated. Note the rule: the inner sizes must match. Chapter 27 uses it to explain LoRA.

**Break it.**

```python
try:
    torch.randn(2, 3) @ torch.randn(2, 3)
except RuntimeError as exc:
    print(exc)
```

This is the classic `mat1 and mat2 shapes cannot be multiplied` error.

## The device

```python
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"{total:.1f} GB")
```

You should see `True`, `Tesla T4` and about 15 GB. `/ 1024**3` converts bytes to gigabytes. These are the same calls `require_gpu` makes in Chapter 20.

Moving a tensor to the GPU:

```python
cpu_tensor = torch.ones(2)
gpu_tensor = cpu_tensor.to("cuda")
print(cpu_tensor.device, gpu_tensor.device)
print(torch.zeros(1, device="cuda"))   # or create it there directly
```

**Break it.** Both tensors in a calculation must be on the same device.

```python
try:
    cpu_tensor + gpu_tensor
except RuntimeError as exc:
    print(exc)
```

You will meet `Expected all tensors to be on the same device`. It's one of the most common errors in deep learning. That's why `generate.py` does this:

```python
device = next(model.parameters()).device
encoded = {key: value.to(device) for key, value in encoded.items()}
```

It asks where the model lives, and moves the input there.

### How much faster is it?

```python
import time

def timed(device):
    x = torch.randn(4000, 4000, device=device)
    start = time.monotonic()
    y = x @ x
    if device == "cuda":
        torch.cuda.synchronize()    # GPU work happens in the background, so wait for it
    return round(time.monotonic() - start, 3)

print("cpu: ", timed("cpu"))
print("cuda:", timed("cuda"))
```

The GPU should be many times faster. The exact number depends on the machine you were given.

## How numbers are stored: dtypes

Each number takes up a fixed amount of memory, and a smaller format is less precise.

| dtype | Bytes per number | Range and precision |
|---|---|---|
| `torch.float32` | 4 | The usual standard. Wide range, good precision. |
| `torch.float16` | 2 | Half the memory. Small range. Largest value about 65,000. |
| `torch.bfloat16` | 2 | Half the memory. Same wide range as float32, with less precision. |

**Try it.**

```python
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    big = torch.tensor(70000.0).to(dtype)
    tiny = torch.tensor(1e-8).to(dtype)
    print(dtype, "70000 ->", big.item(), "| 1e-8 ->", tiny.item())
```

Look at `float16`: 70000 becomes `inf`, which means infinity, and `1e-8` becomes `0`. Those are called *overflow* and *underflow*. You'll see in Chapter 28 how they threaten training, and how the project gets around them.

```python
print("T4 supports bf16:", torch.cuda.is_bf16_supported())
```

That should print `False`. It's why this whole project uses `fp16` rather than `bf16`. (In training settings, `fp16` means 16-bit floats and `bf16` means bfloat16.)

### Memory arithmetic

```python
n = 500_000_000
for name, size in [("float32", 4), ("float16", 2)]:
    print(name, round(n * size / 1024**3, 2), "GB")
```

## Watching GPU memory

```python
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

x = torch.zeros(1024, 1024, 256, device="cuda")     # 1024*1024*256*4 bytes = 1 GB
print("allocated:", round(torch.cuda.memory_allocated() / 1024**3, 2))
print("reserved: ", round(torch.cuda.memory_reserved() / 1024**3, 2))

del x
torch.cuda.empty_cache()
print("after delete, allocated:", round(torch.cuda.memory_allocated() / 1024**3, 2))
print("peak allocated:", round(torch.cuda.max_memory_allocated() / 1024**3, 2))
```

There are two different numbers here:

- **Allocated:** memory that tensors are really using.
- **Reserved:** memory PyTorch has taken from the GPU and is holding in its own pool. It's always at least as large as allocated.

**Think of it like this:** allocated is the food on your plate, and reserved is everything on the table, including what you haven't served yet.

`max_memory_allocated` remembers the *peak*. That's what your project's results table reports, and it's in `peak_vram_gb` in Chapter 20. Run out of memory only once, at the peak, and you crash, no matter how little you use the rest of the time.

### Running out of memory

**Break it.** Ask for far too much:

```python
try:
    huge = torch.zeros(10_000_000_000, device="cuda")      # 40 GB
except torch.cuda.OutOfMemoryError as exc:
    print("OOM:", str(exc)[:200])
```

*OOM* means "out of memory". You'll see this often. `generate.py` catches this exact error and retries with a smaller batch.

## Two contexts you'll see

**`torch.inference_mode()`** says "I'm only using the model, not training it". PyTorch then skips the bookkeeping needed for learning, which saves memory and time.

```python
x = torch.ones(2, requires_grad=True)
print((x * 2).requires_grad)
with torch.inference_mode():
    print((x * 2).requires_grad)
```

That prints `True` and then `False`.

**`torch.autocast(...)`** says "do the maths in a smaller format where it's safe". Chapter 28 covers this.

```python
with torch.autocast("cuda", dtype=torch.float16):
    a = torch.randn(4, 4, device="cuda")      # created as float32
    print((a @ a).dtype)
```

`a` starts as `float32`, and the matrix multiplication runs in `float16`. So it prints `torch.float16`.

## You're done when

- [ ] You can state the three properties of a tensor.
- [ ] You can read `output[:, n:]`, and say what it keeps.
- [ ] You can read `labels[labels != -100]`, and say what it keeps.
- [ ] You've seen the "same device" error, and you know how it's fixed.
- [ ] You can explain why `float16` can't hold 70,000.
- [ ] You can explain allocated versus reserved memory.
- [ ] You've caused an OOM on purpose and caught it.

Next: [Chapter 18: Transformers, running a real model](18-transformers.md)
