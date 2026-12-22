# Chapter 27: LoRA and PEFT

**Runs on:** your laptop. The last lab loads the real model (about 2 GB of RAM).

## The problem with normal fine-tuning

Training every weight in a half-billion-parameter model means storing a gradient for every one, plus the optimizer's memory about each. That's several times the model's size in VRAM. Worse, you could damage what the model already knows.

## The sticky-note idea, with real numbers

Inside the model, a layer like `q_proj` is mainly a big table of numbers `W`. Say it's 1000 by 1000. That's 1,000,000 weights.

**LoRA** (Low-Rank Adaptation) freezes `W` and adds a small correction beside it. The correction is built from two thin tables multiplied together:

```text
   W               B            A
1000 x 1000   +  1000 x 16  @  16 x 1000
(frozen)         (trainable)   (trainable)

1,000,000        16,000     +  16,000  =  32,000 new numbers
```

`B @ A` produces a full 1000 by 1000 table, the same shape as `W`, so the two can be added together. But it's described by only 32,000 numbers, about 3% as many.

**Think of it like this:** a shop's price list has a million entries, and you want to change them. Rewriting every price is slow. But if your changes follow a few patterns, such as "10% off all fruit" and "add tax to all imports", you only need to write down those patterns. That's what `r = 16` means: you're allowing 16 patterns of change.

The trade-off is that LoRA can't express *any* change, just changes that follow a limited number of patterns. In practice, that's plenty for teaching a new skill.

## The settings

| Setting | Your value | Meaning |
|---|---|---|
| `r` | 16 | The number of "patterns", which is the rank. Higher is more flexible, and uses more memory. |
| `alpha` | 32 | How strongly the correction counts. The actual multiplier is `alpha / r`, so 2 here. |
| `dropout` | 0.05 | During training, randomly switch off 5% of the signal going into the correction. |
| `target_modules` | 7 names | Which layers get a correction. |

So the output of a layer becomes:

```text
output = W(x) + B(A(dropout(x))) * (alpha / r)
```

**A clever detail:** `B` starts at all zeros, so the correction starts at exactly zero. The model begins training behaving **exactly** like the base model, and it can only drift away gradually. Nothing gets damaged on step one.

## Build one from scratch

The best way to understand this is to write it yourself. It's about ten lines.

**Try it.** Make `labs/lab_lora.py`:

```python
import torch
from torch import nn

torch.manual_seed(0)


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False          # freeze the textbook
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)           # the note starts out empty
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def count(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# A "pretrained" layer.
base = nn.Linear(100, 100)
lora = LoraLinear(base, r=4, alpha=8)

print("total numbers:    ", count(lora))
print("trainable numbers:", count(lora, trainable_only=True))

x = torch.randn(256, 100)

print("starts identical to the base?", torch.equal(lora(x), base(x)))

# The "new job": the base output, plus a low-rank change the base can't do.
secret_b = torch.randn(100, 2) * 0.5
secret_a = torch.randn(2, 100) * 0.5
with torch.no_grad():
    target = base(x) + x @ secret_a.T @ secret_b.T

frozen_before = base.weight.clone()
optimizer = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr=0.01)

for step in range(401):
    loss = nn.functional.mse_loss(lora(x), target)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")

print("base weights unchanged?", torch.equal(base.weight, frozen_before))

# Merging: bake the note into the book.
with torch.no_grad():
    merged = nn.Linear(100, 100)
    merged.bias.copy_(base.bias)
    merged.weight.copy_(base.weight + (lora.lora_B.weight @ lora.lora_A.weight) * lora.scale)
    print("merged gives the same output?", torch.allclose(merged(x), lora(x), atol=1e-4))
```

Run it with `python -m labs.lab_lora`.

You should see:

- **Total numbers** 10,900 (the base's 10,100, plus 800 new). **Trainable** only 800.
- **`starts identical` is `True`.** Because `B` is all zeros.
- **The loss falls** steeply, even though only the notes are being trained.
- **Base weights unchanged is `True`.** The textbook wasn't touched.
- **Merged gives the same output is `True`.** You added `B @ A` into `W`, and now one plain table does the whole job. That's what `merge_and_unload` does in Chapter 34, for all the layers in your model.

**Break it.** Change `r=4` to `r=1`, leaving the secret change with rank 2. The final loss stays noticeably higher, because the notes don't have enough patterns to express the change. Then try `r=8`. That's what the `r` setting really controls.

## PEFT: the library that does this for you

**PEFT** (Parameter-Efficient Fine-Tuning) is Hugging Face's library for this. It finds the layers you name, wraps each one with exactly the kind of class you just wrote, and freezes everything else.

**Try it.** Make `labs/lab_peft.py`:

```python
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

model = AutoModelForCausalLM.from_pretrained(NAME, revision=REVISION, dtype=torch.float32)

config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)
peft_model = get_peft_model(model, config)
peft_model.print_trainable_parameters()

print("--- one wrapped layer")
print(peft_model.base_model.model.model.layers[0].self_attn.q_proj)

print("--- what's trainable")
names = [name for name, p in peft_model.named_parameters() if p.requires_grad]
print(len(names), "tensors, for example:")
for name in names[:4]:
    print(" ", name)
print("all contain 'lora_':", all("lora_" in name for name in names))

print("--- saving")
peft_model.save_pretrained("labs/my_adapter")
```

Run it with `python -m labs.lab_peft`, then look at what got saved:

```bash
ls -la labs/my_adapter
python -m json.tool labs/my_adapter/adapter_config.json | head -n 30
```

What you should see:

- **`print_trainable_parameters`** says something like `trainable params: 8,5xx,xxx || all params: 50x,xxx,xxx || trainable%: 1.7`. So under 2% of the model is being trained. (My estimate is from the model's shape. Trust your output.)
- **The wrapped layer** has `base_layer`, `lora_dropout`, `lora_A`, `lora_B`: the same parts you just wrote yourself.
- **`adapter_model.safetensors`** is small, tens of megabytes. The whole model is about 1 GB or more. It's your sticky notes.
- **`adapter_config.json`** records the settings, and which base model it belongs with.

| Setting | Meaning |
|---|---|
| `bias="none"` | Don't train the layers' bias values. Weights only. |
| `task_type="CAUSAL_LM"` | Tells PEFT this is a next-token model |

### safetensors

Model files could use Python's `pickle` format, but loading a pickle file can run hidden code, so opening a stranger's model could compromise your computer. **safetensors** is a format that holds only numbers. It can't run anything, and it's also faster to load. Always prefer it.

## Loading an adapter back

Add to your lab:

```python
print("--- loading it back, on a fresh base")
fresh = AutoModelForCausalLM.from_pretrained(NAME, revision=REVISION, dtype=torch.float32)
loaded = PeftModel.from_pretrained(fresh, "labs/my_adapter")
print(type(loaded).__name__)

print("--- merging")
merged = loaded.merge_and_unload(safe_merge=True)
print(type(merged).__name__)
print("any lora layers left?", any("lora_" in name for name, _ in merged.named_parameters()))
```

Note what you've learned:

| Function | What it does |
|---|---|
| `get_peft_model(model, config)` | Adds **new, empty** notes, for training |
| `PeftModel.from_pretrained(model, path)` | Attaches **saved** notes |
| `merge_and_unload()` | Bakes the notes in, and gives back a plain model |

`safe_merge=True` checks for broken values while merging, and raises an error rather than producing a broken model silently.

## Why target both attention and MLP?

Your config targets all seven layer types. Many tutorials only target attention. Including the MLP layers gives the adapter more ability to change, at the cost of more trainable numbers. And since the data and settings match for both of your models, the comparison between them stays fair.

```bash
rm -rf labs/my_adapter
```

## You're done when

- [ ] You can work out how many numbers a LoRA on a 1000 by 1000 layer needs at `r = 16`.
- [ ] You can explain why the model behaves identically to the base at the very start of training.
- [ ] You wrote `LoraLinear`, and saw that its base weights never changed.
- [ ] You saw merging produce the same output.
- [ ] You can explain the difference between `get_peft_model` and `PeftModel.from_pretrained`.
- [ ] You saw what `r = 1` does, and you can explain it.
- [ ] You can explain why safetensors is safer than pickle.

Next: [Chapter 28: Fitting training on a small GPU](28-t4-tricks.md)
