# Chapter 24: `generate.py`

**Runs on:** your laptop. This will load the model, using about 2 GB of RAM. It's slow on a CPU, and that's fine for a short test.

You met everything in this file by hand in Chapter 18. Now you turn it into something reusable and careful.

## Build it: `src/generate.py`

```python
"""Model loading and deterministic batched generation.

Sampling and repetition-penalty settings are overridden on every call. Qwen's bundled
generation_config enables sampling and a repetition penalty, which would make evaluation
non-deterministic and penalize the repeated tokens that SQL naturally contains.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.runtime import configure_process_env

configure_process_env()

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from src.config import ProjectConfig  # noqa: E402
```

Look at the order here. `configure_process_env()` runs **before** `import torch`. That's essential, since libraries read variables like `CUDA_VISIBLE_DEVICES` when they load. A code-style checker would complain that imports must come first, and `# noqa: E402` tells it that this exception is deliberate.

This is the first project file that imports `torch` at the top. It's fine here, because only GPU steps ever import this file. And importing it runs `configure_process_env` automatically.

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

These settings are for squeezing a model down to 4 bits. Chapter 40 explains them. Just type it for now. `train.py` uses it too, so it lives in one shared place.

## Build it: loading a model

```python
def load_inference_model(
    cfg: ProjectConfig,
    *,
    model_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Load the base model or a merged model, with an optional adapter on top."""
    source = str(model_path) if model_path else cfg.model.name
    revision = None if model_path else cfg.model.revision
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    tokenizer.padding_side = "left"

    use_gpu = torch.cuda.is_available()
    kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
    if use_gpu:
        kwargs["device_map"] = {"": 0}
    if cfg.model.load_in_4bit and model_path is None:
        kwargs["quantization_config"] = build_bnb_config()
        kwargs["dtype"] = torch.float16
    else:
        # Transformers 5 defaults to the checkpoint dtype (bf16 for Qwen), so set it.
        kwargs["dtype"] = torch.float16 if use_gpu else torch.float32

    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tokenizer
```

This one function loads every model you'll ever test. Three cases:

| Call | Loads |
|---|---|
| `load_inference_model(cfg)` | The base model from the Hub |
| `load_inference_model(cfg, model_path=merged)` | A merged model from a local folder |
| `load_inference_model(cfg, adapter_path=adapter)` | The base model, with sticky notes attached |

Going through it:

- **`source` and `revision`:** a local folder has no revision, so it's `None` in that case.
- **`padding_side = "left"`:** for generating, as you saw in Chapter 18. Forgetting this is the classic bug.
- **`kwargs`:** a dictionary of options, built up step by step and unpacked with `**`. It keeps the logic tidy, since options depend on the situation.
- **The dtype:** `float16` on the GPU, since it fits and is fast. `float32` on the CPU, since CPUs do 16-bit floats poorly.
- **`from peft import PeftModel`:** imported only when needed. Chapter 27 explains PEFT.

## Build it: generation settings

```python
def generation_kwargs(tokenizer: Any, max_new_tokens: int) -> dict[str, Any]:
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "repetition_penalty": 1.0,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": [
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ],
    }
```

This is the setup from Chapter 18: greedy, with no repetition penalty.

`use_cache=True` is new. During generating, the model would otherwise recompute everything for all earlier tokens at each step. The cache stores that work, which makes generating much faster. During *training* it has to be off, for reasons in Chapter 28.

## Build it: generating

```python
def _generate_once(
    model: Any, tokenizer: Any, batch: list[list[dict[str, str]]], max_new_tokens: int
) -> list[str]:
    texts = [
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in batch
    ]
    device = next(model.parameters()).device
    encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    use_gpu = torch.cuda.is_available()
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type="cuda" if use_gpu else "cpu", dtype=torch.float16, enabled=use_gpu
        ),
    ):
        output = model.generate(**encoded, **generation_kwargs(tokenizer, max_new_tokens))
    completions = output[:, encoded["input_ids"].shape[1] :]
    return tokenizer.batch_decode(completions, skip_special_tokens=True)
```

Each piece, from your earlier labs:

1. **Render** each chat to text, ending in the cue for the assistant.
2. **Find the model's device**, and tokenize with padding.
3. **Move the inputs** to that device, or you'd get the "same device" error.
4. **Run `generate`** without tracking learning (`inference_mode`) and in 16-bit where sensible (`autocast`).
5. **Slice off the prompt**, and decode only the new tokens.

`with (a, b):` opens two contexts at once. `enabled=use_gpu` makes `autocast` do nothing on a CPU.

Why autocast here, if the weights are already `float16`? For QLoRA, the adapter's weights stay in `float32`, while the rest is compressed. Autocast handles the mix safely, and it's harmless the rest of the time.

```python
def generate_texts(
    model: Any, tokenizer: Any, batch: list[list[dict[str, str]]], max_new_tokens: int
) -> list[str]:
    """Generate one completion per prompt, halving the batch on a CUDA OOM."""
    try:
        return _generate_once(model, tokenizer, batch, max_new_tokens)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        middle = len(batch) // 2
        return generate_texts(model, tokenizer, batch[:middle], max_new_tokens) + generate_texts(
            model, tokenizer, batch[middle:], max_new_tokens
        )
```

This is the out-of-memory recovery from Chapter 18. A batch of long prompts doesn't kill the run. It just goes slower.

## Check it

```bash
diff src/generate.py answer-key/src/generate.py
```

**Try it.** Make `labs/lab_generate.py`:

```python
import time

from src.config import load_config
from src.data import load_split
from src.generate import generate_texts, load_inference_model
from src.prompts import build_prompt_messages, extract_sql
from src.sql_eval import compare_queries

cfg = load_config("configs/lora_qwen05b.yaml", smoke=True)

print("loading...")
model, tokenizer = load_inference_model(cfg)
print("device:", next(model.parameters()).device, "dtype:", next(model.parameters()).dtype)
print("padding side:", tokenizer.padding_side)

rows = load_split(cfg, "test")[:3]
prompts = [build_prompt_messages(row["context"], row["question"]) for row in rows]

start = time.monotonic()
outputs = generate_texts(model, tokenizer, prompts, cfg.eval.max_new_tokens)
print(f"took {time.monotonic() - start:.1f}s")

for row, output in zip(rows, outputs, strict=True):
    pred = extract_sql(output)
    print("=" * 60)
    print("SCHEMA:  ", row["context"])
    print("QUESTION:", row["question"])
    print("GOLD:    ", row["answer"])
    print("RAW:     ", repr(output))
    print("PARSED:  ", pred)
    print("SCORE:   ", compare_queries(pred, row["answer"], row["context"]))
```

Run it with `python -m labs.lab_generate`. On a laptop it may take a minute or two.

**This is the entire exam, for 3 questions, done by hand.** A question goes to the model, its output to `extract_sql`, and the SQL to the judge. Read each result carefully. Is the raw output chatty? Did extraction find the right part? Does the score seem fair?

Run it a second time. The raw output should be **exactly the same**. If it differs, something's wrong with the greedy settings.

**Break it.** Each of these changes something real. Undo each one afterward.

1. In `_generate_once`, remove `**generation_kwargs(tokenizer, max_new_tokens)` and put `max_new_tokens=64` there instead. Run twice. The output now varies from run to run, which is sampling from Chapter 18. A fair exam can't work like this.
2. In `load_inference_model`, change `"left"` to `"right"`. Look at how the outputs change for shorter prompts. You'll also likely get a warning.

```bash
diff src/generate.py answer-key/src/generate.py
git add -A
git commit -m "Add model loading and generation"
git push
```

## You're done when

- [ ] You can explain why `configure_process_env()` comes before `import torch`.
- [ ] You can list the three kinds of model `load_inference_model` can load.
- [ ] You can explain what `use_cache` does.
- [ ] You can trace one question from prompt, to raw output, to parsed SQL, to score.
- [ ] Your lab gives identical output on a second run.

Next: [Chapter 25: `evaluate.py` and your baseline score](25-evaluate.md)
