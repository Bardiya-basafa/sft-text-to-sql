# Chapter 18: Transformers, running a real model

**Runs on:** Colab with a T4. A laptop works too, but it's slow. To use a laptop, remove `device_map` and use `torch.float32`.

**Transformers** is Hugging Face's library for downloading and running models. With a few lines, you can load almost any published model. In this chapter
you load the actual model you're going to train, and see what it can and can't do.

## Load the model

**Try it.** In a new Colab notebook with a T4, run this first:

```python
!pip install -q transformers==5.22.1
```

Then in a new cell:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(
    NAME,
    revision=REVISION,
    dtype=torch.float16,
    device_map={"": 0},
    attn_implementation="sdpa",
)
model.eval()
print("loaded on", model.device)
```

Every argument here has a reason:

| Argument | Meaning |
|---|---|
| `AutoModelForCausalLM` | Load the right class for this repo. "Causal LM" means a model that predicts the next token. |
| `revision` | Use this exact commit. |
| `dtype=torch.float16` | Store the weights in 16 bits. **Always set this.** In Transformers 5 the default is whatever the checkpoint uses, which is `bf16` here, and a T4 doesn't support that. |
| `device_map={"": 0}` | Put the whole model on GPU 0. The empty string `""` means "the whole model". |
| `attn_implementation="sdpa"` | Use PyTorch's built-in fast attention. |

`model.eval()` switches off training-only behaviour such as dropout (Chapter 26). You always do this before using a model for answers.

## Look inside

```python
print(model)
```

Read the output. You'll see the stack from Chapter 13: an embedding layer, a list of `Qwen2DecoderLayer` blocks, and inside each one, `self_attn` containing
`q_proj`, `k_proj`, `v_proj`, `o_proj`, and `mlp` containing `gate_proj`, `up_proj`, `down_proj`. Those are the seven names in your config.

```python
total = sum(p.numel() for p in model.parameters())
print(f"{total:,} parameters")
print(next(model.parameters()).dtype)
print("VRAM used:", round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
```

There's the "0.5B" for real: roughly half a billion parameters, and about 1 GB of VRAM at 2 bytes each.

`next(model.parameters())` grabs the first weight tensor, which is a quick way to find out its dtype and device.

## See the guessing machine

Chapter 13 said a model only guesses the next token. Now you can watch it.

```python
inputs = tok("SELECT COUNT(*) FROM", return_tensors="pt").to(model.device)
with torch.inference_mode():
    logits = model(**inputs).logits

print("logits shape:", logits.shape)      # (batch, sequence, vocabulary)
probabilities = torch.softmax(logits[0, -1].float(), dim=-1)
top = torch.topk(probabilities, 8)
for probability, token_id in zip(top.values.tolist(), top.indices.tolist()):
    print(f"{probability:6.3f}  {tok.decode(token_id)!r}")
```

The model gives a score for every token in its vocabulary, at each position. Those raw scores are called *logits*. `logits[0, -1]` is the first example's last position, meaning its guess for what's next. `softmax` converts scores into probabilities that add up to 1.

Now write the generation loop by hand:

```python
ids = tok("SELECT COUNT(*) FROM", return_tensors="pt").input_ids.to(model.device)
for _ in range(8):
    with torch.inference_mode():
        next_id = model(input_ids=ids).logits[0, -1].argmax()
    ids = torch.cat([ids, next_id[None, None]], dim=1)
    print(repr(tok.decode(ids[0])))
```

Each round: run the model, take the top guess, append it, repeat. **That loop is the whole secret.** `model.generate` is this loop plus conveniences. `argmax` picks the largest. `next_id[None, None]` adds two dimensions, turning one number into a shape that can be joined to `ids`.

## Generate properly

```python
messages = [
    {"role": "system", "content": "You are an expert SQL assistant. Reply with the SQL only."},
    {"role": "user", "content": "Schema:\nCREATE TABLE head (age INTEGER, name VARCHAR)\n\nQuestion: How many heads are older than 56?"},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)

with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=128)

new_tokens = output[:, inputs["input_ids"].shape[1]:]
print(tok.batch_decode(new_tokens, skip_special_tokens=True)[0])
```

`**inputs` unpacks the dictionary (Chapter 3). `max_new_tokens` is a limit on the reply's length. `skip_special_tokens=True` hides things like `<|im_end|>`.

Run this cell **three times**.

**The output may change between runs.** Before you trained anything, the model's defaults were causing randomness. That would be a disaster for an exam.

## Sampling: why your exam needs it off

Remember the list of probabilities. There are two ways to choose from it:

- **Greedy:** always take the top one. It's deterministic: the same input gives the same output.
- **Sampling:** roll weighted dice. Great for creative writing. Terrible for a fair test.

These settings control it:

| Setting | Effect |
|---|---|
| `do_sample` | `True` rolls dice, and `False` is greedy |
| `temperature` | Lower sharpens the probabilities, and higher flattens them |
| `top_k` | Only roll among the top K tokens |
| `top_p` | Only roll among tokens that make up the top P of the probability |
| `repetition_penalty` | Above 1.0, it penalizes tokens that have already appeared |

See the model's defaults:

```python
print(model.generation_config)
```

Look for `do_sample=True` and `repetition_penalty` above 1. **This is a trap.** SQL repeats itself all the time: `SELECT a, b FROM t WHERE t.a = ...`. A repetition penalty pushes the model *away* from the correct tokens. Your project turns these off on every single call:

```python
settings = dict(
    max_new_tokens=128,
    do_sample=False,
    temperature=None,
    top_p=None,
    top_k=None,
    repetition_penalty=1.0,
    pad_token_id=tok.pad_token_id,
    eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")],
)
with torch.inference_mode():
    output = model.generate(**inputs, **settings)
print(tok.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

Run this cell three times. Now the output never changes. Setting `temperature=None` and friends to `None` clears the model's defaults, which would otherwise produce warnings or errors. `eos_token_id` lists which tokens mean "stop".

Have a look at what the untrained model actually says. It may well include a markdown fence or an explanation, even though you asked it not to. That's the job `extract_sql` does, and it's what training will improve.

**Try this:** ask it a harder question. Use two tables and a join. See where it goes wrong.

## Batches and the padding trap

Generating several prompts at once is far faster. Here's the trap from Chapter 14.

```python
questions = [
    "How many heads are there?",
    "List the names of all heads older than 56, sorted by name, and show their ages too.",
]
prompts = [
    tok.apply_chat_template(
        [
            {"role": "system", "content": "You are an expert SQL assistant. Reply with the SQL only."},
            {"role": "user", "content": f"Schema:\nCREATE TABLE head (age INTEGER, name VARCHAR)\n\nQuestion: {q}"},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    for q in questions
]

for side in ("right", "left"):
    tok.padding_side = side
    batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**batch, **settings)
    print(f"=== padding on the {side}")
    for reply in tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True):
        print(repr(reply))
```

Look at the first question's answer in each. With right padding, the short prompt's real text is followed by padding, and the model then has to continue from that padding. The output for it should look worse or different. With left padding, both are right.

Transformers usually prints a warning about this, too. Now you know why it matters.

## Running out of memory, then recovering

One last piece of `generate.py`. A big batch might not fit. Rather than crash, cut the batch in half and try again:

```python
def generate_safely(batch):
    try:
        return run(batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        middle = len(batch) // 2
        return generate_safely(batch[:middle]) + generate_safely(batch[middle:])
```

A function that calls itself is called *recursive*. Each half can be split again, down to a batch of one. If even one example won't fit, it gives up by re-raising the error. You'll write the real version in Chapter 24.

## Save your notebook

Choose **File > Save a copy in Drive**, if you'd like to keep these experiments. Then release the GPU, to save your quota: **Runtime > Disconnect and delete runtime**. Make that a habit whenever you finish.

## You're done when

- [ ] You can load a model with a chosen dtype and device.
- [ ] You can find `q_proj` and `gate_proj` in the printed model.
- [ ] You wrote the generation loop by hand and watched it grow the text.
- [ ] You can explain greedy versus sampling, and why the exam must be greedy.
- [ ] You can explain why a repetition penalty hurts SQL.
- [ ] You've seen what right padding does in a batch.
- [ ] You've seen what the untrained model writes.
- [ ] You've disconnected the runtime, so you aren't wasting GPU quota.

Part 3 is finished. Now you can talk to the model. Next, you'll build the plumbing that keeps everything organized and safe.

Next: [Chapter 19: YAML and `config.py`](19-yaml-and-config.md)
