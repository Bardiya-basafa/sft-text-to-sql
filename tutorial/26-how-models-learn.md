# Chapter 26: How a model learns

**Runs on:** your laptop.

Before you train half a billion knobs, you'll train two. Everything that happens in the big model is here too, small enough to watch.

## The idea, as a game

Imagine you're blindfolded on a hilly field, and you want to reach the lowest point. You can't see, but you can feel the slope under your feet. So you:

1. Feel which way is downhill.
2. Take a small step that way.
3. Repeat.

That's training. The field's height at any spot is the *loss*, a number that says how wrong the model is. Your position is the model's weights. Feeling the slope is called computing the *gradient*. And your step size is the *learning rate*.

Formally this is called **gradient descent**.

| Word | Meaning |
|---|---|
| **Weight** | A knob the model can adjust |
| **Loss** | A single number: how wrong the model was. Lower is better. |
| **Gradient** | For each knob, which direction and how strongly it affects the loss |
| **Learning rate** | How big a step to take |
| **Step** | One update of the weights |

## Train two knobs by hand

Your "model" is a line: `y = w * x + b`. It has two knobs, `w` and `b`. The true answer is `w = 2, b = 1`, and you'll make it discover that from data.

**Try it.** Make `labs/lab_learn.py`:

```python
import torch

# The data. In real life, these are the examples with answers.
x = torch.linspace(-1, 1, 100)
y = 2 * x + 1

# The knobs. They start knowing nothing. requires_grad says "track these for learning".
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

learning_rate = 0.1

for step in range(201):
    prediction = w * x + b                  # 1. forward pass: make a guess
    loss = ((prediction - y) ** 2).mean()   # 2. measure how wrong it is
    loss.backward()                         # 3. backward pass: compute the gradients

    with torch.no_grad():                   # 4. update the knobs
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    w.grad.zero_()                          # 5. clear the gradients for next time
    b.grad.zero_()

    if step % 25 == 0:
        print(f"step {step:3d}  loss {loss.item():.6f}  w {w.item():.3f}  b {b.item():.3f}")
```

Run it with `python -m labs.lab_learn`.

You should see the loss fall toward 0, `b` reach 1 quickly, and `w` climb to about 2. **Nobody told it the answer. It found it from the data.**

Those five numbered lines are the training loop of every neural network on earth. The big model just has half a billion knobs rather than two.

- **`loss.backward()`** is the magic. PyTorch recorded every calculation, and it works backward through them to find each knob's gradient. This is called *backpropagation*.
- **`w -= learning_rate * w.grad`** moves against the gradient, since the gradient points uphill.
- **`grad.zero_()`** matters because gradients add up by default. That sounds like a bug, but Chapter 28 uses it as a feature.

**Break it.** The learning rate decides everything. Try these values for `learning_rate`:

| Value | What should happen |
|---|---|
| `0.001` | Hardly moves. Tiny steps, so it would take forever. |
| `0.5` | Fast |
| `1.5` | The loss explodes to `inf` or `nan`. Steps are so big that it jumps clean over the valley, and further up the other side each time. |

`nan` means "not a number". If you see a loss of `nan` in real training, something has blown up, and the learning rate is the first suspect.

## The same thing, using PyTorch's tools

Nobody writes the loop that way in real code. Here's the normal form.

**Try it.** Make `labs/lab_learn2.py`:

```python
import torch

torch.manual_seed(0)

x = torch.linspace(-1, 1, 100).unsqueeze(1)    # shape (100, 1)
y = 2 * x + 1

model = torch.nn.Linear(1, 1)                  # holds w and b for you
optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)

print("before:", model.weight.item(), model.bias.item())

for step in range(200):
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()         # update the knobs
    optimizer.zero_grad()    # clear the gradients

print("after: ", model.weight.item(), model.bias.item())
print("number of knobs:", sum(p.numel() for p in model.parameters()))
```

- **`torch.nn.Linear`** is one layer. It's the same kind of thing as `q_proj` in your model, just far smaller.
- **`AdamW`** is a smarter stepping rule than the plain one above. It keeps a running memory of past gradients, so each knob gets its own effective step size. This is your config's `optim: adamw_torch`, and it's the standard choice for language models.

## Epochs and batches

Your dataset has 10,000 examples. Calculating the loss on all of them for each single step would be far too slow. So you grab a few at a time.

| Word | Meaning |
|---|---|
| **Batch** | The few examples used for one step |
| **Batch size** | How many that is |
| **Epoch** | One full trip through all the training data |

Each batch gives a rough, noisy idea of the true slope. It's good enough, and vastly cheaper.

The arithmetic matters, because it tells you how long training takes:

```text
examples:           10,000
batch size:         8
batches per epoch:  10,000 / 8 = 1,250
accumulation:       2   (Chapter 28: two batches per update)
updates per epoch:  1,250 / 2 = 625
epochs:             2
total updates:      625 * 2 = 1,250
```

Your config's `eval_steps: 125` means checking every 10%.

## How a language model's loss works

For a line, the loss was the squared distance. For a language model, the question at each position is: **how much probability did you give to the correct next token?**

The loss is called **cross-entropy**. For one token, it's `-log(probability of the correct token)`.

| Probability given to the right token | Loss | Meaning |
|---|---|---|
| 0.99 | 0.01 | Nearly perfect |
| 0.90 | 0.11 | Good |
| 0.50 | 0.69 | Coin flip |
| 0.10 | 2.30 | Bad |
| 0.01 | 4.61 | Terrible |

The final loss is the average over all the graded tokens. So when your training log says `loss: 0.4`, the model is giving the right token roughly `e^-0.4 = 67%` probability, on a typical token.

**Try it.** Make `labs/lab_ce.py`:

```python
import math

import torch
import torch.nn.functional as F

for p in (0.99, 0.9, 0.5, 0.1, 0.01):
    print(f"p={p:<5} loss={-math.log(p):.2f}")

# Three positions, three possible tokens. These are raw scores: logits.
logits = torch.tensor([
    [2.0, 0.5, 0.1],
    [0.1, 3.0, 0.2],
    [0.1, 0.2, 4.0],
])
right = torch.tensor([0, 1, 2])
wrong = torch.tensor([2, 0, 1])
print("mostly right guesses:", F.cross_entropy(logits, right).item())
print("wrong guesses:       ", F.cross_entropy(logits, wrong).item())

# -100 means: do not grade this position.
partial = torch.tensor([-100, -100, 2])
print("only the last position:", F.cross_entropy(logits, partial).item())
```

Run it. The "right" loss is small and the "wrong" loss is large.

The last line is what makes this project's training work.

## Labels and -100

During training, you give the model the correct text as `labels`. A trick here: **positions marked `-100` are skipped when computing the loss.**

Remember what the model sees. You only want to grade it on the answer:

```text
tokens:  <|im_start|> system ... <|im_start|> assistant \n SELECT COUNT ( * ) <|im_end|> \n
labels:  -100         -100   ... -100         -100      -100 SELECT COUNT ( * ) <|im_end|> -100
```

The model gets all the context as input, but it's only graded on the tokens it's supposed to write. If it were graded on everything, it'd spend effort learning to recite your system prompt, and the loss number would mean less.

That's what `assistant_only_loss` does (Chapter 29), and `verify_label_mask` proves it's working before training begins (Chapter 31).

One more detail: each position predicts the *next* token. The model shifts the labels by one inside itself, so `labels` can be a straight copy of `input_ids` with some positions masked.

## Overfitting: the model that memorized the homework

Watch two numbers during training:

- **Training loss:** how it's doing on the homework.
- **Validation loss:** how it's doing on the practice test, which it never learns from.

```text
         loss
          |  \
          |   \___                     training loss keeps falling
          |    \  \____
          |     \      \_____
          |      \___________  ___     validation loss
          |                  \/   \__  starts rising: overfitting
          +----------------------------> steps
                           ^
                         the best moment
```

Early on, both fall: it's really learning. Later, the training loss keeps falling, but validation loss stops falling and may start rising. It's now memorizing the homework's details rather than learning general skills. That's *overfitting*.

**Your defence is to save the version with the lowest validation loss.** That's the `best_adapter`. Whether training ends up overfitting or not, you keep the best moment.

Other tools in your config:

| Setting | How it helps |
|---|---|
| `dropout: 0.05` | During training, randomly ignore 5% of the LoRA signal. The model can't rely too much on any single path. It's why you call `model.eval()` for answers: that turns dropout off. |
| `weight_decay: 0.0` | Gently pull weights toward zero. Off here. |
| LoRA itself | With few trainable numbers, there's less capacity to memorize. |

## Changing the learning rate over time

A fixed learning rate isn't ideal. At the start, big steps could damage things, because gradients are wild. At the end, big steps keep you bouncing around the valley floor.

The usual recipe:

- **Warmup:** rise from 0 to the full rate over the first few steps. Your config: 5%.
- **Cosine decay:** then fall gently to 0, along a smooth curve.

**Try it.** Make `labs/lab_schedule.py`:

```python
import math

total, warmup, peak = 1250, 62, 0.0002


def learning_rate(step):
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


for step in (0, 31, 62, 300, 656, 1000, 1250):
    print(f"step {step:5d}  lr {learning_rate(step):.6f}")
```

You should see 0, then 0.0001 at step 31, the peak of 0.0002 at step 62, 0.0001 at the midpoint of step 656, and 0 at the end. In Chapter 33 you'll see this exact curve on your W&B dashboard.

## Gradient clipping

Occasionally a batch produces a huge gradient, and a single update could wreck the model. `max_grad_norm: 1.0` caps it. If all the gradients taken together measure larger than 1.0, they get scaled down to fit. The direction stays the same, but the step is limited.

## Seeds and reproducibility

Random things happen in training: initial LoRA values, shuffling, dropout. `seed: 42` fixes where the randomness starts, so a rerun should come out about the same. Exact equality isn't guaranteed on a GPU, and resuming from a checkpoint can differ a little. That's why results are reported with a confidence interval (Chapter 36).

## You're done when

- [ ] You can write the 5-line training loop from memory: forward, loss, backward, step, zero.
- [ ] You can explain what happens with a too-large and a too-small learning rate.
- [ ] You can define batch, epoch and step, and calculate the number of steps for a given size.
- [ ] You can explain what a loss of 0.69 means.
- [ ] You can explain what `-100` in the labels does, and why this project uses it.
- [ ] You can draw the overfitting picture, and say which point `best_adapter` saves.
- [ ] You can sketch the warmup and cosine shape.

Next: [Chapter 27: LoRA and PEFT](27-lora-and-peft.md)
