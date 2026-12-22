# Chapter 25: `evaluate.py` and your baseline score

**Runs on:** your laptop for the smoke test, then Colab for the real baseline.

Today you get your first real number: how good is the model before any training? This is called the *baseline*. Without it, a final score of 60% tells you nothing. Is that up from 55% or from 10%?

## What this file must do

1. Ask the model all 200 questions.
2. Save each batch of answers as soon as it's done, and mirror that to the Hub.
3. On a rerun, skip the questions that already have answers.
4. Throw saved answers away if anything that affects them changed.
5. Score everything, and write the results.

Separating *generating* from *scoring* is an important design choice. Generating takes GPU time and is expensive. Scoring takes seconds and needs no GPU. So if you improve the judge, you can rescore old predictions in moments.

## Build it: the top and the fingerprint

Create `src/evaluate.py`:

```python
"""Step 1 and 4: score the base or fine-tuned model on the held-out test split.

Predictions are appended per batch and mirrored to the Hub, so a disconnect loses at most
one sync interval. A fingerprint discards stale predictions if the prompt, the test set
or the model changes. Scoring always reruns from the saved predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from src.config import ProjectConfig, load_config
from src.data import load_split, read_jsonl, write_jsonl
from src.hub import restore_artifacts, sync_artifacts
from src.prompts import SYSTEM_PROMPT, build_prompt_messages, extract_sql
from src.runtime import (
    artifacts_dir,
    configure_process_env,
    file_sha256,
    package_versions,
)
from src.sql_eval import compare_queries, comparison_to_dict, summarize_scores

WHICH = ("base", "finetuned")


def _adapter_dir(cfg: ProjectConfig) -> Path:
    return artifacts_dir() / cfg.run_subdir / "best_adapter"


def _fingerprint(cfg: ProjectConfig, which: str, rows: list[dict[str, Any]]) -> str:
    parts = [
        SYSTEM_PROMPT,
        which,
        cfg.model.name,
        cfg.model.revision,
        str(cfg.eval.max_new_tokens),
        str(cfg.model.load_in_4bit),
        *sorted(row["id"] for row in rows),
    ]
    if which == "finetuned":
        weights = _adapter_dir(cfg) / "adapter_model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found. Run the training step first.")
        parts.append(file_sha256(weights))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
```

Notice `src.generate` isn't imported up here. It imports `torch`. Keeping it out means you can rescore on a machine without PyTorch.

**The fingerprint** is the protection against stale results.

**Think of it like this:** before reusing old exam answers, check the label: same exam paper? Same student? Same rules? If any of those changed, throw the old answers out.

It hashes together everything that affects the answers: the prompt, the model, the settings, the list of test questions, and for a fine-tuned model, a hash of the actual adapter file. If any of these changes, the hash changes, and the saved predictions are discarded.

So you can never accidentally report a score from an old adapter, even after retraining.

## Build it: choosing the model

```python
def _load_model(cfg: ProjectConfig, which: str) -> tuple[Any, Any]:
    from src.generate import load_inference_model

    if which == "base":
        return load_inference_model(cfg)
    if cfg.ship.merge:
        merged = artifacts_dir() / cfg.run_subdir / "merged"
        if not (merged / "config.json").exists():
            raise FileNotFoundError(f"{merged} not found. Run: python -m src.ship --action merge")
        return load_inference_model(cfg, model_path=merged)
    return load_inference_model(cfg, adapter_path=_adapter_dir(cfg))
```

A small and important detail. The final exam tests the **merged** model, because that's the file you ship. You test the exact thing users will get.

## Build it: generating with saves

```python
def _generate_pending(
    cfg: ProjectConfig,
    which: str,
    pending: list[dict[str, Any]],
    predictions_path: Path,
    meta: dict[str, Any],
    meta_path: Path,
) -> None:
    from src.generate import generate_texts
    from src.runtime import peak_vram_gb, require_gpu

    meta.update(require_gpu())
    subdir = cfg.eval_subdir(which)
    model, tokenizer = _load_model(cfg, which)
    since_sync = 0
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with open(predictions_path, "a", encoding="utf-8") as handle:
        for start in range(0, len(pending), cfg.eval.batch_size):
            batch = pending[start : start + cfg.eval.batch_size]
            prompts = [build_prompt_messages(row["context"], row["question"]) for row in batch]
            started = time.monotonic()
            outputs = generate_texts(model, tokenizer, prompts, cfg.eval.max_new_tokens)
            meta["generation_seconds"] += time.monotonic() - started
            for row, output in zip(batch, outputs, strict=True):
                record = {"id": row["id"], "raw_output": output, "pred_sql": extract_sql(output)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

            for key, value in peak_vram_gb().items():
                meta[key] = max(meta.get(key, 0.0), value)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            done = start + len(batch)
            since_sync += len(batch)
            print(f"[{which}] generated {done}/{len(pending)}", flush=True)
            if since_sync >= cfg.eval.sync_every:
                sync_artifacts(subdir)
                since_sync = 0
```

The heart of it:

- **`range(0, len(pending), batch_size)`** steps through in batches: 0, 16, 32, and so on.
- **`open(path, "a")`** appends to the file, rather than replacing it. JSONL suits this (Chapter 4).
- **`flush` and `fsync`** after every batch force answers onto the disk (Chapter 4).
- **`meta`** tracks how long generation took and the peak memory. It only counts generating time, so that your speed number isn't muddied by reloading.
- **`max(meta.get(key, 0.0), value)`** keeps the highest value across restarts.
- **Hub sync** happens only about every 50 examples, since uploading has a cost.

The raw output is saved with the parsed SQL. If you later find a bug in `extract_sql`, the raw output lets you see it.

## Build it: the main function

```python
def run_eval(cfg: ProjectConfig, which: str, *, force: bool = False) -> dict[str, Any]:
    subdir = cfg.eval_subdir(which)
    restore_artifacts(subdir)
    if which == "finetuned":
        restore_artifacts(cfg.run_subdir)

    out_dir = artifacts_dir() / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "meta.json"

    rows = load_split(cfg, "test")
    fingerprint = _fingerprint(cfg, which, rows)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    done: dict[str, dict[str, Any]] = {}
    if force or meta.get("fingerprint") != fingerprint:
        predictions_path.unlink(missing_ok=True)
        meta = {"fingerprint": fingerprint, "generation_seconds": 0.0}
    elif predictions_path.exists():
        done = {record["id"]: record for record in read_jsonl(predictions_path)}
        write_jsonl(predictions_path, done.values())

    pending = [row for row in rows if row["id"] not in done]
    if pending:
        print(f"[{which}] {len(done)} predictions restored, {len(pending)} to generate.")
        _generate_pending(cfg, which, pending, predictions_path, meta, meta_path)
        done = {record["id"]: record for record in read_jsonl(predictions_path)}
    else:
        print(f"[{which}] all {len(rows)} predictions already exist; rescoring.")
```

Step by step:

1. **Restore** whatever exists on the Hub.
2. **Compare fingerprints.** If they differ, delete the saved predictions, and start afresh. If they match, load them.
3. **`write_jsonl(predictions_path, done.values())` rewrites the file.** This line looks pointless, and it's actually important. If a crash left a half-written last line, then appending would stick new data onto the end of that broken line and corrupt it. Rewriting cleans it first.
4. **`pending`** is what's left to do. If a session died at question 96, only the rest get generated.

```python
    scored = []
    for row in rows:
        record = done[row["id"]]
        comparison = compare_queries(
            record["pred_sql"],
            row["answer"],
            row["context"],
            num_databases=cfg.eval.num_databases,
            rows_per_table=cfg.eval.rows_per_table,
            seed=cfg.seed,
        )
        scored.append(
            {
                "id": row["id"],
                "question": row["question"],
                "context": row["context"],
                "gold_sql": row["answer"],
                "pred_sql": record["pred_sql"],
                "raw_output": record["raw_output"],
                **comparison_to_dict(comparison),
            }
        )
    write_jsonl(out_dir / "scored.jsonl", scored)

    metrics = {
        "eval_name": cfg.eval_name(which),
        "which": which,
        "model": cfg.model.name,
        "quantization": "4-bit NF4" if cfg.model.load_in_4bit else "none",
        **summarize_scores(scored),
        "num_databases": cfg.eval.num_databases,
        "rows_per_table": cfg.eval.rows_per_table,
        "generation_seconds": round(meta.get("generation_seconds", 0.0), 1),
        "seconds_per_example": round(meta.get("generation_seconds", 0.0) / max(len(rows), 1), 3),
        "peak_vram_allocated_gb": meta.get("peak_vram_allocated_gb", 0.0),
        "peak_vram_reserved_gb": meta.get("peak_vram_reserved_gb", 0.0),
        "gpu_name": meta.get("gpu_name"),
        "versions": package_versions(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sync_artifacts(subdir)
    printable = {key: value for key, value in metrics.items() if key != "versions"}
    print(json.dumps(printable, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--which", choices=WHICH, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true", help="Discard saved predictions.")
    args = parser.parse_args()
    configure_process_env()
    run_eval(load_config(args.config, smoke=args.smoke), args.which, force=args.force)


if __name__ == "__main__":
    main()
```

Scoring always reruns, so it's always current with your latest judge. `scored.jsonl` keeps every detail for each question, so you can inspect failures later. `metrics.json` has the summary. Results include software versions and the GPU name, so anyone can see what produced them.

`seed=cfg.seed` means both models face identical fake databases. Same exam, same answer sheet.

## Check it

```bash
diff src/evaluate.py answer-key/src/evaluate.py
```

## Try it: a smoke test on your laptop

```bash
SFT_ALLOW_CPU=1 python -m src.evaluate --config configs/lora_qwen05b.yaml --which base --smoke
```

This asks 8 questions on your CPU. Expect it to take a few minutes. At the end, it prints the metrics.

Look at the output files:

```bash
ls artifacts/evals/qwen2.5-0.5b-lora-text-to-sql-smoke__base/
python -c "
from src.data import read_jsonl
rows = read_jsonl('artifacts/evals/qwen2.5-0.5b-lora-text-to-sql-smoke__base/scored.jsonl')
for row in rows:
    print(row['exec_match'], '|', row['question'])
    print('   gold:', row['gold_sql'])
    print('   pred:', row['pred_sql'])
"
```

Run it again. It should now say `all 8 predictions already exist; rescoring.` and finish immediately.

**Break it: test the resume.** Delete a few answers from the end, and rerun.

```bash
cd artifacts/evals/qwen2.5-0.5b-lora-text-to-sql-smoke__base/
head -n 3 predictions.jsonl > p.tmp && mv p.tmp predictions.jsonl
echo '{"id": "broken' >> predictions.jsonl
cd ~/text-to-sql-rebuild
```

You've left a half-written line and 5 missing answers, which is what a crash looks like. But careful: if `HF_TOKEN` is set, the rerun restores the complete file from the Hub, which overwrites your damage. To see the local recovery, unset it for this one command:

```bash
env -u HF_TOKEN SFT_ALLOW_CPU=1 python -m src.evaluate --config configs/lora_qwen05b.yaml --which base --smoke
```

You should see `Skipping a partial line` and `3 predictions restored, 5 to generate.`

**Break it: test the fingerprint.** In `src/prompts.py`, add a word to the system prompt, and run the same command. It discards everything, and generates all 8 again, because the prompt changed. Undo your edit, and run it again. It regenerates once more, since the fingerprint changed back.

```bash
diff src/prompts.py answer-key/src/prompts.py
```

## The real baseline, on Colab

Push your code first:

```bash
git add -A
git commit -m "Add evaluation"
git push
```

Open a new Colab notebook, on a T4. Use the session recipe from Chapter 16. Add `HF_TOKEN` to its secrets, if you haven't already.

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

**Cell 3:** check the pins and the GPU.

```python
!python -m src.runtime --preflight --config configs/lora_qwen05b.yaml
```

**Cell 4:** the baseline. This takes about 5 minutes on a T4, by estimate.

```python
!python -m src.evaluate --config configs/lora_qwen05b.yaml --which base
```

Because you built the data on your laptop with a token, it should be restored from the Hub rather than rebuilt. That's your first real benefit from the safe.

**Now try surviving a disconnect, for real.** Run cell 4 again with `--force` (which discards the saved predictions), and watch for `generated 64/200`. Wait until the next batch or two has printed, so the sync can finish. Then choose **Runtime > Disconnect and delete runtime**.

Reconnect and run all the cells, without `--force`. You should see something like:

```text
[base] 64 predictions restored, 136 to generate.
```

The computer vanished, and you lost almost nothing. That's the whole idea of this project.

### Read your baseline

The final print looks something like this:

```text
"exec_accuracy": ...,
"exact_match": ...,
"valid_sql_rate": ...,
"exec_accuracy_empty_tables": ...,
"discriminative_rate": ...
```

What each one means:

| Metric | Question it answers |
|---|---|
| `exec_accuracy` | **The main score.** Did the results match on all 3 databases? |
| `exact_match` | Was the query text the same? |
| `valid_sql_rate` | Did the SQL run at all? |
| `exec_accuracy_empty_tables` | The inflated score. Compare this to `exec_accuracy`. The gap is how much empty tables would have lied to you. |
| `discriminative_rate` | How often the gold query returned at least one row. If this were low, the test wouldn't mean much. |

Have a look at some individual failures:

```python
from src.data import read_jsonl
rows = read_jsonl("artifacts/evals/qwen2.5-0.5b-lora-text-to-sql__base/scored.jsonl")
for row in rows[:10]:
    print("CORRECT:" , row["exec_match"], "| VALID:", row["pred_valid"])
    print("Q:   ", row["question"])
    print("GOLD:", row["gold_sql"])
    print("RAW: ", row["raw_output"][:200])
    print("-" * 50)
```

Write down your baseline numbers. Also check the Hub's web page: `evals/` should be in your safe now. Then disconnect the runtime, to save your GPU quota.

## You're done when

- [ ] You've got a baseline `exec_accuracy` number written down.
- [ ] You can explain why generating and scoring are kept separate.
- [ ] You can explain what goes into the fingerprint, and why.
- [ ] You can explain why `write_jsonl(predictions_path, done.values())` isn't pointless.
- [ ] You've seen a run resume after you deleted the runtime.
- [ ] You can explain why the final exam uses the merged model, rather than the adapter.
- [ ] You can look at a failure, and say what the model got wrong.

Part 6 is finished. You have a judge, data, a fair exam and a baseline. Now for the training.

Next: [Chapter 26: How a model learns](26-how-models-learn.md)
