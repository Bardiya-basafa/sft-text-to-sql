# Chapter 34: `ship.py`: merge, model card, push

**Runs on:** your laptop for writing, Colab for running.

The model exists. Now you have to package it so that others can use it, and describe it honestly. This chapter also gives you your final exam result.

## Merging

Right now you have a base model and an adapter. Using them needs PEFT and both pieces. Merging adds `B @ A` into each `W`, as you did by hand in Chapter 27, and gives you one plain model that anyone can load using only Transformers.

The test stays honest, too: the final exam runs on the merged model, so the score describes the file people will actually download.

## Markdown and model cards

A **model card** is the `README.md` at the top of a model repo. It's the model's instruction manual and its label of contents. A good one says what it does, how well, how it was trained, and when not to use it.

It's written in **Markdown**, a simple way of formatting plain text:

````markdown
# A big heading
## A smaller heading

Normal text, with **bold**, `code` and a [link](https://example.com).

- A bullet
- Another

| Column | Column |
|---|---|
| value | value |

```python
print("a code block")
```
````

You've been reading Markdown throughout this tutorial. Hugging Face adds one thing: a block of YAML at the very top, between `---` lines, called *front matter*. This is metadata, and the Hub reads it to fill in the page's tags and filters.

```yaml
---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
tags: [text-to-sql, lora]
---
```

## Build it: `src/ship.py`, the top

````python
"""Step 4: merge the adapter, write the model card, push the model, deploy the Space.

Actions:
  merge  merge the best adapter into the base model and save it locally
  card   write README.md into the release folder from real run metrics
  push   write the card, then upload the release folder to the Hub
  space  create the Gradio Space, set MODEL_ID and upload space/
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.config import ProjectConfig, load_config
from src.data import load_split
from src.hub import hub_enabled, repo_id, restore_artifacts
from src.prompts import build_prompt_messages
from src.runtime import REPO_ROOT, artifacts_dir, configure_process_env, file_sha256

_USAGE_MERGED = """\
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "__MODEL_ID__"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto")

messages = [
    {"role": "system", "content": "__SYSTEM_PROMPT__"},
    {"role": "user", "content": "Schema:\\nCREATE TABLE head (age INTEGER, name VARCHAR)\\n\\n"
                                "Question: How many heads are older than 56?"},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""

_USAGE_ADAPTER = """\
This repository holds a PEFT adapter trained against 4-bit weights, so load the base model
the same way.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_id = "__BASE_ID__"
adapter_id = "__MODEL_ID__"
tokenizer = AutoTokenizer.from_pretrained(adapter_id)
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
model = AutoModelForCausalLM.from_pretrained(
    base_id, quantization_config=quantization, device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter_id)

messages = [
    {"role": "system", "content": "__SYSTEM_PROMPT__"},
    {"role": "user", "content": "Schema:\\nCREATE TABLE head (age INTEGER, name VARCHAR)\\n\\n"
                                "Question: How many heads are older than 56?"},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.autocast("cuda", dtype=torch.float16):
    output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""
````

These are text templates for the card's usage section, one for each way of shipping.

- **`"""\`**: the backslash stops the string from beginning with a blank line.
- **`__MODEL_ID__`**: a placeholder that gets replaced later. Why not an f-string? This text is full of `{` and `}` from Python code, and an f-string would treat each as a slot. Plain `.replace` is simpler.
- **`\\n`**: inside this string, `\\` means one real backslash. So the *printed* code contains the two characters `\n`, which is what a reader needs to copy.

## Build it: merging

```python
def _run_dir(cfg: ProjectConfig) -> Path:
    return artifacts_dir() / cfg.run_subdir


def _require_adapter(cfg: ProjectConfig) -> Path:
    restore_artifacts(cfg.run_subdir)
    adapter_dir = _run_dir(cfg) / "best_adapter"
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"{adapter_dir} not found. Run the training step first.")
    return adapter_dir


def merge(cfg: ProjectConfig, *, force: bool = False) -> Path:
    if not cfg.ship.merge:
        raise ValueError(f"{cfg.run_name} ships as an adapter (ship.merge is false).")

    from src.generate import generate_texts, load_inference_model

    adapter_dir = _require_adapter(cfg)
    adapter_sha = file_sha256(adapter_dir / "adapter_model.safetensors")
    merged_dir = _run_dir(cfg) / "merged"
    info_path = merged_dir / "merge_info.json"
    if not force and info_path.exists() and (merged_dir / "config.json").exists():
        if json.loads(info_path.read_text(encoding="utf-8")).get("adapter_sha256") == adapter_sha:
            print(f"Merged model is current: {merged_dir}")
            return merged_dir

    prompts = [
        build_prompt_messages(row["context"], row["question"])
        for row in load_split(cfg, "test")[:8]
    ]
    model, tokenizer = load_inference_model(cfg, adapter_path=adapter_dir)
    before = generate_texts(model, tokenizer, prompts, cfg.eval.max_new_tokens)
    merged = model.merge_and_unload(safe_merge=True)
    after = generate_texts(merged, tokenizer, prompts, cfg.eval.max_new_tokens)
    agreement = sum(first == second for first, second in zip(before, after, strict=True))
    print(f"Merged and unmerged outputs agree on {agreement}/{len(prompts)} prompts.")

    merged.config.use_cache = True
    generation = merged.generation_config
    generation.do_sample = False
    generation.temperature = None
    generation.top_p = None
    generation.top_k = None
    generation.repetition_penalty = 1.0

    shutil.rmtree(merged_dir, ignore_errors=True)
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    info = {
        "adapter_sha256": adapter_sha,
        "base_model": cfg.model.name,
        "base_revision": cfg.model.revision,
        "merge_output_agreement": f"{agreement}/{len(prompts)}",
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Saved merged model to {merged_dir}")
    return merged_dir
```

Going through it:

1. **Skip if already done.** `merge_info.json` records a hash of the adapter it came from. Same hash, no need to redo it. If you retrain, the hash differs, and it merges again.
2. **A quick check.** It generates on 8 test prompts before and after merging, and compares. Near-total agreement means that merging worked. It prints the count rather than stopping, because tiny rounding differences can legitimately change a token.
3. **Fix the saved generation settings.** The base model's sampling defaults would otherwise ship with your model, and users would get random output by default. So you turn them off. `None` is needed for the settings that only apply to sampling, or Transformers refuses to save the config as invalid.
4. **Save**, then write `merge_info.json` last, as the "this is complete" marker. The same habit as before.

`use_cache = True` undoes the training setting from Chapter 28.

The merged folder is large, and it can be rebuilt from the adapter, so `RUN_SYNC_IGNORE` keeps it out of your artifacts repo. In a new Colab session it won't exist until you merge again. The pipeline always runs `merge` before the final exam, so this only matters when you run steps by hand.

## Build it: packaging

```python
def _prepare_release_dir(cfg: ProjectConfig) -> Path:
    if cfg.ship.merge:
        return merge(cfg)
    from transformers import AutoTokenizer

    adapter_dir = _require_adapter(cfg)
    release_dir = _run_dir(cfg) / "release"
    shutil.rmtree(release_dir, ignore_errors=True)
    shutil.copytree(adapter_dir, release_dir)
    # Load from the base repo so the release carries the official inference template.
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)
    tokenizer.padding_side = "left"
    tokenizer.save_pretrained(str(release_dir))
    return release_dir


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"
```

There are two ways to ship. The LoRA run merges. The QLoRA run copies its adapter and adds a tokenizer. (Chapter 40 explains why.)

## Build it: the model card

Here's a principle worth adopting: **every number in the card comes from a file written by the run.** Nobody types results by hand, so nobody can mistype or inflate them.

````python
def build_model_card(
    cfg: ProjectConfig,
    *,
    model_id: str,
    base: dict[str, Any],
    tuned: dict[str, Any],
    training: dict[str, Any],
    split_stats: dict[str, Any],
    length_stats: dict[str, Any],
) -> str:
    """Render the model card. Every number comes from the metric files of this run."""
    import yaml

    from src.prompts import SYSTEM_PROMPT

    metadata = {
        "language": ["en"],
        "license": "apache-2.0",
        "library_name": "transformers" if cfg.ship.merge else "peft",
        "pipeline_tag": "text-generation",
        "base_model": cfg.model.name,
        "datasets": [cfg.data.dataset],
        "tags": ["text-to-sql", "sql", "sqlite", "lora", "trl", "sft"]
        + ([] if cfg.ship.merge else ["qlora", "4-bit"]),
        "model-index": [
            {
                "name": cfg.ship.model_repo,
                "results": [
                    {
                        "task": {"type": "text-generation", "name": "Text-to-SQL"},
                        "dataset": {
                            "name": "sql-create-context (schema-disjoint test split)",
                            "type": cfg.data.dataset,
                        },
                        "metrics": [
                            {
                                "type": "accuracy",
                                "name": "Execution accuracy",
                                "value": round(tuned["exec_accuracy"], 4),
                            },
                            {
                                "type": "exact_match",
                                "name": "Exact match",
                                "value": round(tuned["exact_match"], 4),
                            },
                        ],
                    }
                ],
            }
        ],
    }
    usage = (_USAGE_MERGED if cfg.ship.merge else _USAGE_ADAPTER)
    usage = (
        usage.replace("__MODEL_ID__", model_id)
        .replace("__BASE_ID__", cfg.model.name)
        .replace("__SYSTEM_PROMPT__", SYSTEM_PROMPT)
    )
    packaging = (
        "The LoRA adapter is merged into the base weights, so this model loads without PEFT."
        if cfg.ship.merge
        else "This is a PEFT adapter, trained and evaluated on 4-bit NF4 base weights."
    )
    quantization = "4-bit NF4 (QLoRA)" if cfg.model.load_in_4bit else "none (float32 base weights)"
    splits = split_stats["splits"]
    front_matter = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True).strip()
    return f"""---
{front_matter}
---

# {cfg.ship.model_repo}

Fine-tuned [{cfg.model.name}](https://huggingface.co/{cfg.model.name}) that turns a natural-language
question plus a `CREATE TABLE` schema into one SQLite query. {packaging}

## Results

Measured on {tuned['n_scored']} held-out examples whose schemas never appear in training.

| Metric | Base model | This model |
|---|---|---|
| Execution accuracy | {_percent(base['exec_accuracy'])} | {_percent(tuned['exec_accuracy'])} |
| Exact match | {_percent(base['exact_match'])} | {_percent(tuned['exact_match'])} |
| Valid SQL rate | {_percent(base['valid_sql_rate'])} | {_percent(tuned['valid_sql_rate'])} |
| Peak VRAM at inference (allocated) | {base['peak_vram_allocated_gb']} GB | {tuned['peak_vram_allocated_gb']} GB |

**Execution accuracy** builds the schema in in-memory SQLite and fills it with seeded synthetic
rows derived from the literals in both queries. A prediction counts only if its result matches
the gold result on all {tuned['num_databases']} databases, as a multiset, or as an ordered list
when the gold query has a top-level `ORDER BY`. **Exact match** compares normalized text, ignoring
case, spacing, quote style and a trailing semicolon. Both models go through the same prompt and
SQL extraction, so markdown fences do not count against the base model.

## Usage

{usage}
Send the same system prompt and user format that training used, and turn sampling off.

## Intended use

Drafting SQLite `SELECT` queries for a schema supplied in the prompt, for demos and learning.

Out of scope: running generated SQL against production data without review, and any use that
treats its output as verified. The model has never seen real rows, so it infers value formats
from the question alone.

## Training data

[{cfg.data.dataset}](https://huggingface.co/datasets/{cfg.data.dataset}) (CC BY 4.0), pinned to
revision `{cfg.data.revision}`.

| Split | Examples |
|---|---|
| Train | {training['train_examples']} |
| Validation | {training['val_examples']} |
| Test | {splits['test']['selected']} |

Splits are assigned by a hash of the schema text, so no schema crosses splits. Rows whose gold SQL
does not execute on its own schema are removed. `max_length` is {length_stats['max_length']}, the
{length_stats['selected_from']}, which keeps {length_stats['train_kept_pct']}% of training examples.
Longer examples are dropped instead of truncated.

## Training procedure

TRL `SFTTrainer` with PEFT LoRA, with loss on assistant tokens only.

| Setting | Value |
|---|---|
| Base model | `{cfg.model.name}` at `{cfg.model.revision}` |
| Quantization | {quantization} |
| LoRA r / alpha / dropout | {cfg.lora.r} / {cfg.lora.alpha} / {cfg.lora.dropout} |
| Target modules | {', '.join(f'`{name}`' for name in cfg.lora.target_modules)} |
| Epochs | {cfg.train.num_train_epochs} |
| Batch size x accumulation | {cfg.train.per_device_train_batch_size} x {cfg.train.gradient_accumulation_steps} |
| Learning rate | {cfg.train.learning_rate} ({cfg.train.lr_scheduler_type}) |
| Precision | fp16 with gradient checkpointing |
| Optimizer steps | {training['global_step']} |
| Best step / eval loss | {training['best_step']} / {training['best_eval_loss']} |
| Training time | {training['train_seconds'] / 60:.1f} minutes on {training.get('gpu_name')} |
| Peak VRAM in training (allocated) | {training['peak_vram_allocated_gb']} GB |
| Trainable parameters | {training['trainable_parameters']:,} |

## Limitations

- Evaluated on {tuned['n_scored']} examples, so differences of a few points may be noise.
- Synthetic rows can miss differences that only real data would reveal, so execution accuracy
  is an upper bound on true semantic accuracy.
- The dataset is mostly short single-table questions and is SQLite-oriented, so long joins,
  nested queries and other SQL dialects are weak spots.
- Column types in the dataset are inferred, and many numeric-looking columns are `VARCHAR`.

## Licensing and attribution

Base model: Apache 2.0, by the Qwen team. Dataset: CC BY 4.0, by b-mc2, built from WikiSQL and
Spider. Please credit those sources when reusing this model.

## Framework versions

```json
{json.dumps(training.get('versions', {}), indent=2)}
```
"""
````

It's one long template, but every section has a job.

| Section | Why it's there |
|---|---|
| **Front matter** | So the Hub can index and link your model. `model-index` publishes your metrics. |
| **Results** | Compared with the base model, so the number has meaning. Explains how it was measured. |
| **Usage** | Copy-and-paste code that works. |
| **Intended use** | Says what *not* to do with it. Being honest here is part of responsible publishing. |
| **Training data** | Pinned revision, licence, how it was split. |
| **Training procedure** | Everything needed to reproduce it. |
| **Limitations** | Doesn't hide the weaknesses. |
| **Licensing** | Credits the sources, as CC BY requires. |

`{training['trainable_parameters']:,}` adds thousands separators, and `{training['train_seconds'] / 60:.1f}` converts to minutes.

## Build it: publishing

```python
def write_card(cfg: ProjectConfig, release_dir: Path) -> Path:
    from src.data import length_stats_path

    root = artifacts_dir()
    restore_artifacts(cfg.eval_subdir("base"), cfg.eval_subdir("finetuned"), cfg.data_subdir)
    card = build_model_card(
        cfg,
        model_id=repo_id(cfg.ship.model_repo)
        if hub_enabled()
        else f"<hf-username>/{cfg.ship.model_repo}",
        base=_load_json(root / cfg.eval_subdir("base") / "metrics.json"),
        tuned=_load_json(root / cfg.eval_subdir("finetuned") / "metrics.json"),
        training=_load_json(_run_dir(cfg) / "train_metrics.json"),
        split_stats=_load_json(root / cfg.data_subdir / "split_stats.json"),
        length_stats=_load_json(length_stats_path(cfg)),
    )
    path = release_dir / "README.md"
    path.write_text(card, encoding="utf-8")
    print(f"Wrote model card: {path}")
    return path


def push_model(cfg: ProjectConfig) -> str | None:
    """Publish the release folder. Without a Hub token it is only prepared on disk."""
    release_dir = _prepare_release_dir(cfg)
    write_card(cfg, release_dir)
    if not hub_enabled():
        print(f"Not signed in to Hugging Face, so the model was not published. It is ready in {release_dir}")
        return None
    from huggingface_hub import HfApi

    target = repo_id(cfg.ship.model_repo)
    api = HfApi()
    api.create_repo(repo_id=target, private=cfg.ship.private, exist_ok=True)
    api.upload_folder(
        repo_id=target,
        folder_path=str(release_dir),
        commit_message=f"Upload {cfg.run_name}",
    )
    url = f"https://huggingface.co/{target}"
    print(f"Model pushed: {url}")
    return url


def deploy_space(cfg: ProjectConfig) -> str | None:
    if not cfg.ship.space_repo:
        raise ValueError(f"{cfg.run_name} has no ship.space_repo configured.")
    if not hub_enabled():
        print("Not signed in to Hugging Face, so the Space was not deployed.")
        return None
    from huggingface_hub import HfApi

    target = repo_id(cfg.ship.space_repo)
    api = HfApi()
    api.create_repo(
        repo_id=target,
        repo_type="space",
        space_sdk="gradio",
        private=cfg.ship.private,
        exist_ok=True,
    )
    api.add_space_variable(repo_id=target, key="MODEL_ID", value=repo_id(cfg.ship.model_repo))
    api.upload_folder(
        repo_id=target,
        repo_type="space",
        folder_path=str(REPO_ROOT / "space"),
        commit_message="Deploy demo",
    )
    url = f"https://huggingface.co/spaces/{target}"
    print(f"Space deployed: {url}")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--action", choices=("merge", "card", "push", "space"), required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    configure_process_env()
    cfg = load_config(args.config, smoke=args.smoke)
    if args.action == "merge":
        merge(cfg, force=args.force)
    elif args.action == "card":
        write_card(cfg, _prepare_release_dir(cfg))
    elif args.action == "push":
        push_model(cfg)
    else:
        deploy_space(cfg)


if __name__ == "__main__":
    main()
```

You used all of these API calls in Chapter 21. `deploy_space` is explained in the next chapter. Note that `create_repo` uses `cfg.ship.private`. Your real run's value, `false`, **publishes publicly**.

## Check it

```bash
diff src/ship.py answer-key/src/ship.py
git add -A
git commit -m "Add merging, model card and publishing"
git push
```

## Run it: smoke first

Open Colab on a T4. Run the session recipe from Chapter 33 (cells 1 and 2).

```python
CONFIG = "configs/lora_qwen05b.yaml"
!python -m src.ship --config {CONFIG} --smoke --action merge
!python -m src.evaluate --config {CONFIG} --smoke --which base
!python -m src.evaluate --config {CONFIG} --smoke --which finetuned
!python -m src.ship --config {CONFIG} --smoke --action card
```

Colab fills in `{CONFIG}` from the Python variable.

You'll need your smoke training's results, from Chapter 33. If you cleared them, run the Chapter 33 smoke cells again first.

Read the card it wrote:

```python
!cat artifacts/runs/qwen2.5-0.5b-lora-text-to-sql-smoke/merged/README.md
```

Don't take these numbers seriously, because they're from 4 training steps and 8 questions. You're checking that the *template* fills in properly. Then try a private smoke push:

```python
!python -m src.ship --config {CONFIG} --smoke --action push
```

Look at the page it prints. It's private, so only you can see it. See how the Hub renders your card, and the tags from the front matter.

## Run it: for real

```python
!python -m src.ship --config {CONFIG} --action merge
```

You should see `Merged and unmerged outputs agree on 8/8 prompts`, or close to it. If it's much lower, tell Claude.

Now the moment of truth, your final exam:

```python
!python -m src.evaluate --config {CONFIG} --which finetuned
```

It prints the same metrics as your baseline. **Compare them to what you wrote down in Chapter 25.** Did execution accuracy go up? How about exact match, and the valid SQL rate?

Look at some of the answers:

```python
from src.data import read_jsonl

rows = read_jsonl("artifacts/evals/qwen2.5-0.5b-lora-text-to-sql__finetuned/scored.jsonl")
wrong = [row for row in rows if not row["exec_match"]]
print(len(wrong), "wrong out of", len(rows))
for row in wrong[:8]:
    print("Q:   ", row["question"])
    print("GOLD:", row["gold_sql"])
    print("PRED:", row["pred_sql"])
    print("WHY: ", row["error"] or "ran, but gave different rows")
    print("-" * 50)
```

What kinds of mistakes are there? Wrong column? Wrong value? Is the gold answer itself questionable? Reading failures teaches you more than any single number.

## Publishing is your decision

The next command makes your model **public, under your name**. Read your model card first. Are you happy with it?

- To keep it private for now, set `ship.private: true` in your YAML, and push that change first.
- To publish it, run:

```python
!python -m src.ship --config {CONFIG} --action push
```

Visit the page. That's a real model that anyone can download. Then test it the way a stranger would: open a brand new Colab notebook on a T4, run `!pip install -q transformers==5.22.1 accelerate==1.15.0`, and paste in the Usage code from your model card. It should print SQL. If it doesn't, your card's instructions are wrong, and that's worth fixing.

Disconnect your runtimes when you're done.

## You're done when

- [ ] You've got a final exam score, and you've compared it to your baseline.
- [ ] You've read at least 8 of the model's failures, and can describe what kinds of mistakes it makes.
- [ ] You can explain why merging comes before the final exam.
- [ ] You can explain why the generation settings get changed before saving.
- [ ] You can explain why every number on the card comes from a file.
- [ ] Your smoke card rendered properly on the Hub.
- [ ] `diff src/ship.py answer-key/src/ship.py` is silent.

Next: [Chapter 35: Gradio and Hugging Face Spaces](35-gradio-and-spaces.md)
