# Chapter 40: QLoRA and bitsandbytes

**Runs on:** Laptop for the first lab, Colab for the second, then Kaggle or Colab for the real run. The real run is estimated at 1.5-3 hours, and that estimate hasn't been measured.

This is the bonus step. You've trained a tiny model well. Now you ask a bigger question: **could you fit a model three times the size on the same free GPU, and would it do better?**

## The problem

Each weight in `float32` takes 4 bytes. The numbers get big fast:

| Format | Bytes per weight | 0.5B model | 1.5B model |
|---|---|---|---|
| `float32` | 4 | 2 GB | **6 GB** |
| `float16` | 2 | 1 GB | 3 GB |
| 4-bit | 0.5 | 0.25 GB | **0.75 GB** |

A T4 has about 15 GB. If 6 GB is used just to hold the weights, then training has much less room for activations, which Chapter 28 showed are the biggest user of memory.

**QLoRA** means *quantized LoRA*. You store the frozen base weights in only 4 bits each, and train LoRA on top as usual. The paper that introduced it is "QLoRA: Efficient Finetuning of Quantized LLMs" (Dettmers and others, 2023).

Why is it possible at all? Because of what LoRA does. **The base weights never change during training.** They don't need the precision to absorb tiny updates. Only the sticky notes learn, and the notes stay in full `float32`.

## What quantization means

To *quantize* means to round every value to one of a small set of allowed values.

4 bits can only count to 16 (`2 x 2 x 2 x 2`). So a 4-bit weight can only be one of 16 possible values.

**Think of it like this:** a photo can have millions of colours. Now say you have to redraw it with a box of just 16 crayons. Each colour in the photo gets replaced by the closest crayon. It's not the same picture, but you can still see what it is. And the question that really matters is: **which 16 crayons do you put in the box?**

If the photo is mostly a blue sky, it makes no sense to have 16 evenly spread colours from the whole rainbow. You want many blues, and only a few of everything else.

Model weights have the same situation. Most are close to zero, in a bell shape, with few far away. So NF4 puts its 16 levels where the weights are.

### Try it: pick your crayons

Make `labs/lab_nf4.py`:

```python
import torch

torch.manual_seed(0)


def snap(values, levels):
    """Replace each value with its nearest level."""
    edges = (levels[:-1] + levels[1:]) / 2
    return levels[torch.bucketize(values, edges)]


def error(values, levels):
    return ((values - snap(values, levels)) ** 2).mean().item()


print("--- Snapping to allowed levels ---")
print(snap(torch.tensor([0.1, 0.4, 0.9]), torch.tensor([0.0, 0.5, 1.0])))

print("\n--- Which 16 levels? ---")
weights = torch.randn(1_000_000)  # a million pretend weights, in a bell shape

even = torch.linspace(weights.min().item(), weights.max().item(), 16)

fractions = (torch.arange(16) + 0.5) / 16
bell = torch.quantile(weights[:100_000], fractions)

print("even levels:", [round(x, 2) for x in even.tolist()])
print("bell levels:", [round(x, 2) for x in bell.tolist()])
print("even error:", round(error(weights, even), 4))
print("bell error:", round(error(weights, bell), 4))
```

Run it with `python -m labs.lab_nf4`.

**The snap demo** prints `tensor([0.0000, 0.5000, 1.0000])`. 0.1 is nearest to 0, 0.4 to 0.5, and 0.9 to 1.

Here's how `snap` works. If the levels are 0, 0.5 and 1, the halfway points are 0.25 and 0.75. `torch.bucketize` tells you which gap each value falls in. Then `levels[...]` looks up that gap's level.

**The levels.** The even ones are spaced equally from the lowest weight to the highest. The bell ones crowd around zero (about -0.08, 0.08, -0.24, 0.24...) and spread out towards the edges (about -1.86 and 1.86). `torch.quantile` gives you "the value that a given fraction of the data falls below", so each bell level gets the same share of the weights. These numbers were worked out by hand from the bell curve, so yours should be close, not identical.

**The error.** The bell levels should win clearly: roughly 0.02 against roughly 0.035, again as a hand estimate. It's the same number of bits and the same data, with less damage, only from choosing the levels well.

**NF4** means *Normal Float 4*: 4 bits, with levels shaped like the normal distribution, which is the mathematical name for a bell curve. Its real table is a bit different from this one, because the authors worked it out from real model weights. The idea is the same.

### Try it: one scale doesn't fit all

There's a problem. NF4 uses **one fixed table of levels** from about -1 to 1, but real layers aren't that spread out. Weights in a layer might all be tiny. Let's see the damage, and the fix. Add this to your lab:

```python
print("\n--- Scaling each block ---")
table = bell / bell.abs().max()  # a fixed table, from -1 to 1

layer = torch.randn(1_000_000) * 0.03  # a layer whose weights are all small
print("no scaling:", error(layer, table))

blocks = layer.view(-1, 64)
scales = blocks.abs().max(dim=1, keepdim=True).values
rebuilt = snap(blocks / scales, table) * scales
print("one scale per 64 numbers:", ((blocks - rebuilt) ** 2).mean().item())
```

With no scaling, nearly all the weights land on the same two levels closest to zero. The fix is to split the weights into blocks of 64, and for each block:

1. Find its biggest value, and divide the block by that, so it fills the table's -1 to 1.
2. Round to the table. That's 4 bits per weight.
3. Store that block's scale.

To read a value, multiply it back by the scale. Your second number should be **far** smaller, by something like a hundred times.

**Double quantization** handles the next problem. Those scales take up space too. One 32-bit scale per 64 weights adds `32 / 64 = 0.5` bits per weight. So bitsandbytes squeezes the scales as well, to 8 bits each, in groups. This brings the overhead down to about 0.13 bits per weight, the figure from the QLoRA paper. It's rounding the rounding information, hence "double".

## The library: bitsandbytes

**bitsandbytes** is the library that does this for real. It provides 4-bit versions of PyTorch's `Linear` layer. You don't call it directly. You give Transformers a settings object, and it swaps the layers as the model loads.

You already wrote that settings object, in Chapter 24:

```python
def build_bnb_config() -> BitsAndBytesConfig:
    # The compute dtype is fp16 because the T4 has no bf16 support.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
```

| Setting | Meaning |
|---|---|
| `load_in_4bit=True` | Store the weights in 4 bits |
| `bnb_4bit_quant_type="nf4"` | Use the bell-shaped levels |
| `bnb_4bit_use_double_quant=True` | Squeeze the scales too |
| `bnb_4bit_compute_dtype=torch.float16` | **What precision to calculate in** |

That last one needs explaining. A GPU can't multiply packed 4-bit values directly. So every time a layer runs, bitsandbytes unpacks its weights to `float16`, does the sum and throws away the unpacked copy. The storage stays small, while the calculation stays reasonably precise. The cost is extra time, for the unpacking.

**Think of it like this:** a vacuum-packed duvet. It takes up little room in the wardrobe, but you have to unpack it each time you use it.

The T4 has no `bf16` support (Chapter 28), which is why the project uses `float16` here.

## Try it: see it on a GPU

Open a new Colab notebook on a T4.

```python
!pip install -q transformers==5.22.1 accelerate==1.15.0 bitsandbytes==0.50.2 peft==0.21.2
```

**First, 16 bits, as a comparison:**

```python
import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def gb(model):
    return round(model.get_memory_footprint() / 1e9, 2)


model_16 = AutoModelForCausalLM.from_pretrained(
    NAME, revision=REVISION, dtype=torch.float16, device_map={"": 0}
)
print("weights:", sum(p.numel() for p in model_16.parameters()) / 1e9, "billion")
print("float16 size:", gb(model_16), "GB")

del model_16
gc.collect()
torch.cuda.empty_cache()
```

`get_memory_footprint` adds up the size of the model's weights. You should see about 3 GB.

**Now, 4 bits:**

```python
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

model_4 = AutoModelForCausalLM.from_pretrained(
    NAME, revision=REVISION, quantization_config=bnb, dtype=torch.float16, device_map={"": 0}
)
print("4-bit size:", gb(model_4), "GB")
```

You should see a big drop, but probably **not all the way to 0.75 GB**. Let's find out why:

```python
attention = model_4.model.layers[0].self_attn.q_proj
embedding = model_4.model.embed_tokens

print(type(attention).__name__, attention.weight.dtype)
print(type(embedding).__name__, embedding.weight.dtype, embedding.weight.shape)
```

```text
Linear4bit torch.uint8
Embedding torch.float16 torch.Size([151936, ...])
```

Only `Linear` layers get packed. The word-embedding table isn't a `Linear` layer, so it stays at 16 bits, and with over 150,000 tokens it's a big table. `uint8` means bytes: the packed values are stored two to a byte. The 0.75 GB in the table at the start of this chapter was the ideal, and now you've seen the real number. That kind of check is worth doing whenever someone quotes you a figure.

**Does it still work?**

```python
tokenizer = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
messages = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
with torch.inference_mode():
    output = model_4.generate(**inputs, max_new_tokens=10, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

After all that rounding, it should still answer sensibly. That's the surprise in quantization: bell-shaped rounding does remarkably little harm.

Don't close this notebook yet. You'll use it again below.

## Getting ready to train

Look at the 4-bit parts of `load_training_model`, in your `src/train.py`:

```python
if cfg.model.load_in_4bit:
    kwargs.update(
        quantization_config=build_bnb_config(), dtype=torch.float16, device_map={"": 0}
    )
```

`device_map={"": 0}` means "put everything on GPU 0". There's no `.to("cuda")` afterwards, because 4-bit weights get packed as they load onto the GPU, and can't be moved around in the usual way.

```python
if cfg.model.load_in_4bit:
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
```

`prepare_model_for_kbit_training` comes from PEFT, and handles the things that go wrong when you train on a squeezed model. It does these four jobs:

| Job | Why |
|---|---|
| Freezes all the weights | The base must never learn. 4-bit weights can't take gradient updates anyway. |
| Turns remaining `float16` layers into `float32` | Layers that aren't packed, such as normalization layers, are delicate. 16-bit numbers can make them unstable. |
| Makes the inputs carry gradients | With everything frozen and gradient checkpointing on, the gradient chain can get cut, and the LoRA layers would learn nothing (Chapter 28) |
| Turns on gradient checkpointing | Saves memory, as in Chapter 28 |

The next lines are the same as for the plain LoRA run, and that's the point: `LoraConfig`, `get_peft_model`, done.

### Try it: where the notes live

Back in your notebook, run:

```python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model_4 = prepare_model_for_kbit_training(
    model_4,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)
config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)
model_4 = get_peft_model(model_4, config)
model_4.print_trainable_parameters()

layer = model_4.base_model.model.model.layers[0].self_attn.q_proj
frozen = layer.base_layer.weight
note = layer.lora_A["default"].weight

print(type(layer).__module__, type(layer).__name__)
print("base weight:", frozen.dtype, "trainable:", frozen.requires_grad)
print("LoRA note:  ", note.dtype, "trainable:", note.requires_grad)
```

```text
peft.tuners.lora.bnb Linear4bit
base weight: torch.uint8 trainable: False
LoRA note:   torch.float32 trainable: True
```

**This is the whole idea of QLoRA, in two lines of output.** The huge frozen part is 4 bits. The tiny learning part is 32 bits. Tiny updates would vanish in low precision, and the frozen weights don't get any updates at all.

During training, `float32` notes and `float16` calculations have to meet. That's what `torch.autocast` handles, in the trainer and in `generate.py`. It's why the model card's usage code has a `with torch.autocast(...)` line for the adapter.

There's a catch, found on the first real run. When the base model is 4-bit, TRL's `SFTTrainer` quietly converts the notes to `bf16`, which the T4 doesn't support. So `train.py` converts them back to `float32` right after it creates the trainer. `verify_trainable_parameters` is the check that caught this.

You can now disconnect this runtime.

## Why QLoRA doesn't merge

In Chapter 34, you merged the LoRA notes into the base weights to make one plain model. QLoRA doesn't, and there's a real reason why.

Merging means computing `weight + correction`. But a 4-bit weight can only be one of 16 levels. So the merged result would have to be **rounded again**. And the correction is small: usually smaller than the gap between levels. So most of what you trained rounds away to nothing.

**Think of it like this:** you've got a ruler that only has centimetre marks, and you need to add 2 millimetres to a measurement. The mark doesn't move. Your careful correction is gone.

### Try it: watch training vanish

Add this to `labs/lab_nf4.py`:

```python
print("\n--- Merging into 4 bits ---")
stored = snap(blocks / scales, table) * scales
correction = torch.randn_like(blocks) * 0.001  # a pretend LoRA correction

merged = snap((stored + correction) / scales, table) * scales
changed = (merged != stored).float().mean().item()
print(f"weights that changed at all: {changed:.2%}")
```

Run it. By a hand estimate, far less than 1% of the weights change. The other 99% or more stay exactly the same, so nearly all of the correction is gone. The size of this correction is made up for the lab, but the problem is real.

There's a second reason, and it applies more widely: **what you tested must be what ships.** The final eval scored the 4-bit base plus the adapter. Any other combination is a different model, and your numbers wouldn't describe it.

So QLoRA ships the adapter by itself. A user downloads the base model, packs it the same way, and adds your adapter. The model card's usage section shows how.

(You could reload the base in full precision and merge there, which avoids the rounding. But the notes learned to correct the *rounded* weights, so you'd have a new model and you'd have to test it again. The project doesn't do this.)

A test guards this, which you met in Chapter 37:

```python
def test_only_qlora_quantizes_and_only_lora_merges(self):
    lora = load_config(LORA)
    qlora = load_config(QLORA)
    assert not lora.model.load_in_4bit and lora.ship.merge
    assert qlora.model.load_in_4bit and not qlora.ship.merge
```

## There's no QLoRA program

You might be expecting to write a new file now. You don't have to. **You've already built everything.** Run this:

```bash
grep -n "load_in_4bit" src/*.py
grep -n "ship.merge" src/*.py
```

Those few lines are all the code that treats the two runs differently. Everything else, from data to reports, is shared. Here's what those places do:

| File | Difference for QLoRA |
|---|---|
| `generate.py` | Loads with the 4-bit settings |
| `train.py` | Loads with the 4-bit settings, and calls `prepare_model_for_kbit_training` |
| `runtime.py` | Preflight checks that `bitsandbytes` imports |
| `evaluate.py` | Loads the base plus the adapter rather than a merged model, and includes 4-bit in its fingerprint |
| `ship.py` | Skips the merge, pushes the adapter, writes different usage code in the card |
| `report.py` | Labels the row `4-bit NF4` |
| `pipeline.py` | `merge` and `space` become empty lists |

So the only new thing is the config:

```bash
diff configs/lora_qwen05b.yaml configs/qlora_qwen15b.yaml
```

You read this diff in Chapter 19. Now you understand every line:

| Setting | LoRA | QLoRA | Why |
|---|---|---|---|
| `run_name` | `qwen2.5-0.5b-lora-...` | `qwen2.5-1.5b-qlora-...` | Keeps their files apart |
| `model.name`, `revision` | 0.5B | 1.5B | The larger model |
| `load_in_4bit` | `false` | `true` | The whole point |
| `ship.merge` | `true` | `false` | See above |
| `ship.model_repo` | `qwen2.5-0.5b-...` | `qwen2.5-1.5b-qlora-...` | A separate Hub page |
| `ship.space_repo` | `text-to-sql-demo` | `null` | One demo is enough |

And what isn't in that list is just as important. The `data`, `lora` and `train` sections and the seed are **identical**, and `test_runs_share_data_and_hyperparameters_for_a_fair_comparison` makes sure they stay so. Both runs also read the same `data/` folder, so they train on the same examples and are tested on the same 200 questions. If you changed anything else, you wouldn't know which change caused the difference in results.

**Think of it like this:** to test whether a new fertilizer works, you grow two plants in the same soil, with the same water and the same sun, changing only the fertilizer.

## Run the smoke test

As always, start small. It costs minutes, and it could save hours. The easiest way tests both runs together and shows you the comparison table.

1. Make sure your latest code is pushed, with `git push`.
2. Open `00_run_all` in Colab.
3. Change the settings to `SMOKE = True` and `RUN_QLORA = True`.
4. Turn on notebook access for your secrets, and choose **Runtime > Run all**.

It first runs the LoRA smoke, and then the QLoRA one. It has to download the 1.5B model, so this takes longer than last time. In the QLoRA part, check for:

```text
bitsandbytes import OK
Run: qwen2.5-1.5b-qlora-text-to-sql-smoke | model: Qwen/Qwen2.5-1.5B-Instruct | smoke: True
...
=== merge: not applicable to this config, skipping ===
...
Resuming from .../hub_resume/last-checkpoint (step 2)
...
=== space: not applicable to this config, skipping ===
```

And near the end, a `LoRA vs QLoRA` table with two rows. The numbers mean nothing yet, but it proves that the comparison works.

## The real run

### Before you start

Your LoRA run has to be finished, with its results on the Hub. You did that in Chapters 33 and 34.

**This run publishes.** Notebook 05 ends by pushing the adapter to a **public** model repo. If you'd like it private, set `ship.private: true` in `configs/qlora_qwen15b.yaml`, and push that change before starting.

### On Kaggle (recommended)

A run this long suits Kaggle, because **Save & Run All** keeps going with your browser closed.

1. On Kaggle, choose **Create > New Notebook**.
2. Choose **File > Import Notebook**, and give it `notebooks/kaggle/05_qlora_bonus.ipynb` from your repo. If the screen has changed, download the file from GitHub and upload it instead.
3. In the settings panel, set **Accelerator** to **GPU T4 x2**, and turn **Internet** on.
4. Choose **Add-ons > Secrets**. Add `HF_TOKEN`, and tick it for this notebook.
5. Check the first code cell: your `REPO_URL`, and `SMOKE = False`.
6. Choose **Save Version**, then **Save & Run All**, and confirm.

You can now close the browser. The notebook's code handles the two GPUs and the Kaggle paths, as you saw earlier:

- `configure_process_env` hides the second GPU.
- The Kaggle notebook clones into `/kaggle/working`.
- `load_secrets` reads Kaggle's secrets rather than Colab's.

To follow along, open the notebook's version page on Kaggle, which shows the printed logs. The loss curve appears there when training ends.

**If it dies,** run **Save & Run All** again. Everything restores from the Hub, the same as on Colab: the baseline's predictions, the training checkpoint, the eval progress.

**Keep an eye on your quota.** Kaggle gives you about 30 GPU hours per week, as Chapter 16 mentioned. A failed run counts too.

### Or on Colab

Open `05_qlora_bonus` in Colab, and choose **Run all**. Keep the tab open, and after a disconnect, choose **Run all** again.

### What's different about this run

- **Slower steps.** It's a bigger model, plus unpacking weights on every layer. Look at the progress bar's `s/it`, and compare it with your LoRA run. That's your first real measurement of the 1.5-3 hours.
- **VRAM.** Look at the peak VRAM in the final summary. You're seeing whether 4-bit really does make this fit.
- **More trainable parameters.** `print_trainable_parameters` shows a larger number than in the 0.5B run. LoRA's notes have sizes based on each layer's width, and this model's layers are wider.

## Read the comparison

Find the `SEND THIS BACK` block at the end of the log. It has a table with these columns:

| Column | The question it answers |
|---|---|
| Execution accuracy (95% CI) | Which gets more right, and do the intervals overlap? |
| Exact match | The stricter text comparison. Is the pattern the same? |
| Train peak VRAM (allocated) | How much memory did training really use? |
| Train peak VRAM (reserved) | How close was it to running out? |
| Eval peak VRAM | What would running this model need? |
| Train time | What did the extra capacity cost? |
| Trainable params | How much did it learn with? |

Before you read the accuracy, write down your guess. It's easy to fool yourself after the fact.

**Don't assume that bigger wins.** A larger model has more capacity, but its weights are heavily rounded and it got the same 2 epochs. Your result might go either way, and either one is a real finding.

### Try it: is the difference real?

The table gives each model's interval, but as you learned in Chapter 36, the better tool for two models on the same questions is McNemar's test. Same questions, so it can use the pairs. Your code has everything it needs.

Make `labs/lab_compare.py`:

```python
from src.config import load_config
from src.report import discordant_pairs, load_run, mcnemar_exact

lora = load_run(load_config("configs/lora_qwen05b.yaml"))
qlora = load_run(load_config("configs/qlora_qwen15b.yaml"))

only_lora, only_qlora = discordant_pairs(lora["tuned_scored"], qlora["tuned_scored"])
print("Only LoRA got it right: ", only_lora)
print("Only QLoRA got it right:", only_qlora)
print("p-value:", round(mcnemar_exact(only_lora, only_qlora), 4))
```

With `HF_TOKEN` set in your terminal, run `python -m labs.lab_compare`. It restores both runs from the Hub. No GPU needed.

| p-value | What you can honestly say |
|---|---|
| Below about 0.05 | The difference is probably real |
| Above that | "With 200 questions, I can't tell them apart." |

That second sentence is a good, honest result. It's much better than announcing that one model beat another by 1.5%, when the difference is just noise.

Then there's the question of whether it's worth it. Weigh the accuracy gain (if any) against the extra training time, the bigger download, and the need for a GPU and bitsandbytes to use it.

### Fill in the README

```bash
make readme
git diff README.md
```

The `lora_vs_qlora` table now has real numbers. Check the rows against your `SEND THIS BACK` block. Then write a sentence or two under the table saying what you found, in your own words. A table tells people the numbers. You should tell them what the numbers mean.

```bash
git add README.md
git commit -m "Add the LoRA vs QLoRA results"
git push
```

## You're done when

- [ ] You can explain what 4-bit quantization is, using the crayon idea.
- [ ] You can explain the N, the F and the 4 in NF4, and what double quantization squeezes.
- [ ] You've seen bell-shaped levels beat even ones in your lab.
- [ ] You've seen `Linear4bit` and `uint8` on a real model, and can explain why the size isn't exactly 0.75 GB.
- [ ] You can name the four jobs of `prepare_model_for_kbit_training`.
- [ ] You can explain why LoRA notes stay `float32` while the base is 4-bit.
- [ ] You can give two reasons why QLoRA doesn't merge.
- [ ] You can explain why no new program was needed for QLoRA.
- [ ] The smoke test passed, the real run finished, and your README has both rows.
- [ ] You've worked out the McNemar p-value, and can say honestly whether one model beat the other.

Next: [Chapter 41: The final run and the debugging handbook](41-final-run.md)
