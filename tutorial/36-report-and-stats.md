# Chapter 36: `report.py` and the statistics

**Runs on:** your laptop.

Say your model scored 72%, up from 55%. Is that real improvement, or luck? You only asked 200 questions. A little statistics answers that honestly.

## Why one number isn't enough

Flip a fair coin 10 times, and you might get 7 heads. That doesn't make it a 70% coin. With few trials, results wobble. The same goes for exams: with a different 200 questions, your model might score 69% or 75%.

So a good report doesn't say "72%". It says "72%, and the true value is probably between 65% and 78%". That's a *confidence interval*.

## The Wilson interval

There's a simple formula you may have seen for this, and it behaves badly near 0% and 100%. The **Wilson interval** is the standard, better-behaved one. You don't need to derive it. Just know what goes in and what comes out.

**Build it.** Create `src/report.py`:

```python
"""Results tables, example outputs, README filling and a copy-paste run summary."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from src.config import ProjectConfig, load_config
from src.hub import restore_artifacts, sync_artifacts
from src.runtime import REPO_ROOT, artifacts_dir, configure_process_env

RESULTS_SUBDIR = "results"


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    rate = successes / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (rate + z_squared / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z_squared / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)
```

`z = 1.96` corresponds to 95% confidence. In plain terms: if you repeated the exam many times with fresh questions, about 95% of these intervals would contain the true value.

**Try it.** In `python`:

```python
>>> from src.report import wilson_interval
>>> wilson_interval(50, 100)
(0.4038..., 0.5961...)
>>> wilson_interval(150, 200)
(0.685..., 0.804...)
>>> wilson_interval(1500, 2000)
(0.730..., 0.768...)
>>> wilson_interval(0, 10)
(0.0, 0.2775...)
```

Look at the second and third lines. Both are 75%, but **more questions give a narrower interval.** With 200 questions, you can only say "about 69% to 80%". That's a real limit of this project. And look at `0/10`: even a perfect zero can't rule out the true rate being as high as 28%.

## Comparing two models: McNemar's test

Two intervals can overlap, and the improvement can still be real. Both models took the *same* exam, which gives you a sharper way to compare them.

Look at each question, and sort it into a group:

| | Tuned model right | Tuned model wrong |
|---|---|---|
| **Base model right** | Both right | **Only base right** |
| **Base model wrong** | **Only tuned right** | Both wrong |

The questions they both got right, or both got wrong, tell you nothing about which is better. Only the disagreements matter. **McNemar's test** asks: *if the two models were equally good, how likely is a split at least this lopsided?*

**Think of it like this:** the disagreements are coin flips. If the models were equal, each disagreement would be a 50/50 chance of favouring either one. Say they disagree on 40 questions, and the tuned model wins 35. Getting 35 heads in 40 fair flips would be astonishing. So they probably aren't equal.

That probability is the *p-value*. A small p-value, conventionally under 0.05, means "this is unlikely to be luck". It doesn't say how *big* the improvement is. That's what the accuracy numbers are for.

```python
def mcnemar_exact(only_first_correct: int, only_second_correct: int) -> float:
    """Two-sided exact McNemar p-value for paired correct/incorrect outcomes."""
    discordant = only_first_correct + only_second_correct
    if discordant == 0:
        return 1.0
    smaller = min(only_first_correct, only_second_correct)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return min(1.0, 2 * tail)
```

This calculates the coin flips exactly. `math.comb(n, k)` is how many ways to get `k` heads in `n` flips. Dividing by `2**n` gives a probability. Summing up from 0 to `smaller` gives the chance of a result this lopsided or more, in one direction. Doubling covers both directions.

**Try it.**

```python
>>> from src.report import mcnemar_exact
>>> mcnemar_exact(5, 5)      # perfectly even
1.0
>>> mcnemar_exact(0, 10)     # 10 out of 10 favour one side: 2/1024
0.001953125
>>> mcnemar_exact(1, 9)
0.021484375
>>> mcnemar_exact(3, 7)      # looks better, but with few disagreements
0.34375
>>> mcnemar_exact(5, 35)     # the example above
```

Note `mcnemar_exact(3, 7)`. The tuned model won more than twice as often, but with only 10 disagreements, that could easily be luck.

## Build it: tables

```python
def _percent(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _rate_with_ci(rate: float, total: int) -> str:
    low, high = wilson_interval(round(rate * total), total)
    return f"{_percent(rate)} (95% CI {low * 100:.1f}-{high * 100:.1f})"


def _gb(value: Any) -> str:
    return f"{value:.2f} GB" if isinstance(value, (int, float)) else "n/a"


def base_vs_finetuned_table(
    base: dict[str, Any], tuned: dict[str, Any], pairs: tuple[int, int] | None = None
) -> str:
    total = tuned["n_scored"]
    lines = [
        "| Metric | Base | Fine-tuned |",
        "|---|---|---|",
        "| Execution accuracy | "
        f"{_rate_with_ci(base['exec_accuracy'], base['n_scored'])} | "
        f"{_rate_with_ci(tuned['exec_accuracy'], total)} |",
        f"| Exact match | {_percent(base['exact_match'])} | {_percent(tuned['exact_match'])} |",
        f"| Valid SQL rate | {_percent(base['valid_sql_rate'])} | "
        f"{_percent(tuned['valid_sql_rate'])} |",
        "| Execution accuracy on empty tables (inflated, reference only) | "
        f"{_percent(base['exec_accuracy_empty_tables'])} | "
        f"{_percent(tuned['exec_accuracy_empty_tables'])} |",
        f"| Peak VRAM at inference (allocated) | {_gb(base['peak_vram_allocated_gb'])} | "
        f"{_gb(tuned['peak_vram_allocated_gb'])} |",
        f"| Seconds per example | {base['seconds_per_example']} | "
        f"{tuned['seconds_per_example']} |",
    ]
    note = f"\n\nScored on {total} schema-disjoint test examples."
    if pairs is not None:
        p_value = mcnemar_exact(*pairs)
        note += (
            f" Paired exact McNemar on execution accuracy: p = {p_value:.4g} "
            f"(base only correct: {pairs[0]}, fine-tuned only correct: {pairs[1]})."
        )
    return "\n".join(lines) + note


def run_row(result: dict[str, Any]) -> str:
    tuned = result["tuned"]
    training = result["training"]
    minutes = training["train_seconds"] / 60
    return (
        f"| {result['model']} | {result['quantization']} | "
        f"{_rate_with_ci(tuned['exec_accuracy'], tuned['n_scored'])} | "
        f"{_percent(tuned['exact_match'])} | "
        f"{_gb(training['peak_vram_allocated_gb'])} | {_gb(training['peak_vram_reserved_gb'])} | "
        f"{_gb(tuned['peak_vram_allocated_gb'])} | {minutes:.0f} min | "
        f"{training['trainable_parameters']:,} |"
    )


def comparison_table(results: list[dict[str, Any]]) -> str:
    header = [
        "| Model | Quantization | Execution accuracy | Exact match | Train peak VRAM "
        "(allocated) | Train peak VRAM (reserved) | Eval peak VRAM | Train time | "
        "Trainable params |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    return "\n".join(header + [run_row(result) for result in results])
```

These just format the numbers into Markdown tables. Notice what gets reported: the empty-table score is labelled "inflated, reference only", so it can't mislead anyone. `:.4g` shows a number with 4 significant digits.

## Build it: counting disagreements, and choosing examples

```python
def discordant_pairs(
    base_scored: list[dict[str, Any]], tuned_scored: list[dict[str, Any]]
) -> tuple[int, int]:
    base_by_id = {row["id"]: row for row in base_scored}
    only_base = only_tuned = 0
    for tuned in tuned_scored:
        base = base_by_id.get(tuned["id"])
        if base is None or not tuned["gold_valid"]:
            continue
        if base["exec_match"] and not tuned["exec_match"]:
            only_base += 1
        elif tuned["exec_match"] and not base["exec_match"]:
            only_tuned += 1
    return only_base, only_tuned


def pick_examples(
    base_scored: list[dict[str, Any]], tuned_scored: list[dict[str, Any]], *, limit: int = 4
) -> list[dict[str, Any]]:
    """Choose real outputs: fixes first, then one remaining failure so the sample stays honest."""
    base_by_id = {row["id"]: row for row in base_scored}
    usable = [row for row in tuned_scored if row["gold_valid"] and row["id"] in base_by_id]
    improved = [
        row for row in usable if row["exec_match"] and not base_by_id[row["id"]]["exec_match"]
    ]
    failures = [row for row in usable if not row["exec_match"]]
    chosen = improved[: limit - 1] + failures[:1]
    return [
        {**row, "base_pred_sql": base_by_id[row["id"]]["pred_sql"],
         "base_correct": base_by_id[row["id"]]["exec_match"]}
        for row in chosen
    ]  # fmt: skip


def examples_markdown(examples: list[dict[str, Any]]) -> str:
    blocks = []
    for number, example in enumerate(examples, start=1):
        verdict = "correct" if example["exec_match"] else "wrong"
        base_verdict = "correct" if example["base_correct"] else "wrong"
        blocks.append(
            f"**Example {number}: {example['question']}**\n\n"
            f"```sql\n"
            f"-- Schema\n{example['context']}\n\n"
            f"-- Gold\n{example['gold_sql']}\n\n"
            f"-- Base model ({base_verdict})\n{example['base_pred_sql'] or '(no SQL)'}\n\n"
            f"-- Fine-tuned ({verdict})\n{example['pred_sql'] or '(no SQL)'}\n"
            f"```"
        )
    return "\n\n".join(blocks)
```

`discordant_pairs` counts the two disagreement boxes from the table above.

`pick_examples` deliberately includes **one failure**. Showing only successes would be misleading. And they're always real outputs, read from files, and never written by hand.

## Build it: filling in the README

The results in your README shouldn't be typed by hand, for the same reason as the model card. Special comments in the README mark where the results go. They're invisible on the rendered page:

```markdown
<!-- RESULTS:base_vs_finetuned:START -->
| Metric | Base | Fine-tuned |
...
<!-- RESULTS:base_vs_finetuned:END -->
```

```python
def update_readme(text: str, section: str, content: str) -> str:
    """Replace the block between the RESULTS markers for one section."""
    pattern = re.compile(
        rf"(<!-- RESULTS:{re.escape(section)}:START -->\n).*?(\n<!-- RESULTS:{re.escape(section)}:END -->)",
        re.S,
    )
    if not pattern.search(text):
        raise ValueError(f"README has no markers for section '{section}'")
    return pattern.sub(lambda match: match.group(1) + content + match.group(2), text)
```

You know this regex (Chapter 8). It captures the two marker lines, and replaces whatever is between them, using lazy `.*?` and `re.S`.

- `rf"..."` is a raw f-string: both at once.
- `re.escape(section)` makes sure any special characters in the name are treated literally.
- **Why a lambda in `.sub`?** A plain replacement string treats backslashes as special. If your content contains `\1`, it would be read as "insert group 1". With a function, the text is used exactly as it is. A test covers this.

## Build it: the command

```python
def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _read_scored(path: Path) -> list[dict[str, Any]]:
    from src.data import read_jsonl

    return read_jsonl(path) if path.exists() else []


def load_run(cfg: ProjectConfig, *, restore: bool = True) -> dict[str, Any] | None:
    if restore:
        restore_artifacts(cfg.eval_subdir("base"), cfg.eval_subdir("finetuned"), cfg.run_subdir)
    root = artifacts_dir()
    base = _read_json(root / cfg.eval_subdir("base") / "metrics.json")
    tuned = _read_json(root / cfg.eval_subdir("finetuned") / "metrics.json")
    training = _read_json(root / cfg.run_subdir / "train_metrics.json")
    if base is None or tuned is None or training is None:
        missing = [
            name
            for name, value in (("base eval", base), ("finetuned eval", tuned), ("training", training))
            if value is None
        ]
        print(f"{cfg.run_name}: not ready, missing {', '.join(missing)}.")
        return None
    return {
        "run_name": cfg.run_name,
        "model": cfg.model.name,
        "quantization": "4-bit NF4" if cfg.model.load_in_4bit else "none",
        "base": base,
        "tuned": tuned,
        "training": training,
        "base_scored": _read_scored(root / cfg.eval_subdir("base") / "scored.jsonl"),
        "tuned_scored": _read_scored(root / cfg.eval_subdir("finetuned") / "scored.jsonl"),
    }


def _environment_line(result: dict[str, Any]) -> str:
    versions = result["training"].get("versions", {})
    packages = " ".join(f"{name}={version}" for name, version in sorted(versions.items()))
    return f"GPU: {result['training'].get('gpu_name')} | {packages}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--compare", help="A second config for the LoRA vs QLoRA table.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--summary", action="store_true", help="Print a block to send back.")
    args = parser.parse_args()

    configure_process_env()
    cfg = load_config(args.config, smoke=args.smoke)
    result = load_run(cfg)
    if result is None:
        raise SystemExit(1)

    results_dir = artifacts_dir() / RESULTS_SUBDIR
    results_dir.mkdir(parents=True, exist_ok=True)

    pairs = discordant_pairs(result["base_scored"], result["tuned_scored"])
    main_table = base_vs_finetuned_table(result["base"], result["tuned"], pairs)
    examples = examples_markdown(pick_examples(result["base_scored"], result["tuned_scored"]))
    (results_dir / f"{cfg.run_name}.md").write_text(main_table + "\n", encoding="utf-8")
    (results_dir / f"{cfg.run_name}_examples.md").write_text(examples + "\n", encoding="utf-8")

    sections = {"base_vs_finetuned": main_table, "examples": examples}
    compare_table = None
    if args.compare:
        other = load_run(load_config(args.compare, smoke=args.smoke))
        if other is not None:
            compare_table = comparison_table([other, result])
            (results_dir / "lora_vs_qlora.md").write_text(compare_table + "\n", encoding="utf-8")
            # The base-vs-fine-tuned table and the examples describe the LoRA run.
            other_pairs = discordant_pairs(other["base_scored"], other["tuned_scored"])
            sections = {
                "base_vs_finetuned": base_vs_finetuned_table(
                    other["base"], other["tuned"], other_pairs
                ),
                "examples": examples_markdown(
                    pick_examples(other["base_scored"], other["tuned_scored"])
                ),
                "lora_vs_qlora": compare_table,
            }
    sync_artifacts(RESULTS_SUBDIR)

    print(f"\n## {cfg.run_name}: base vs fine-tuned\n\n{main_table}")
    if compare_table:
        print(f"\n## LoRA vs QLoRA\n\n{compare_table}")

    if args.update_readme:
        readme_path = REPO_ROOT / "README.md"
        text = readme_path.read_text(encoding="utf-8")
        for section, content in sections.items():
            text = update_readme(text, section, content)
        readme_path.write_text(text, encoding="utf-8")
        print(f"Updated README sections: {', '.join(sections)}")

    if args.summary:
        training = result["training"]
        print("\n===== SEND THIS BACK =====")
        print(f"Run: {cfg.run_name} | smoke: {cfg.smoke}")
        print(_environment_line(result))
        print(
            f"Train: {training['train_seconds'] / 60:.1f} min, step {training['global_step']}, "
            f"resumed from step {training['resumed_from_step']}, "
            f"best eval loss {training['best_eval_loss']} at step {training['best_step']}, "
            f"peak VRAM {_gb(training['peak_vram_allocated_gb'])} allocated, "
            f"{_gb(training['peak_vram_reserved_gb'])} reserved"
        )
        print(f"Examples: train {training['train_examples']}, max_length {training['max_length']}")
        print(f"Gold queries excluded from scoring: {result['tuned']['n_gold_invalid']}")
        print(f"Discriminative rate: {_percent(result['tuned']['discriminative_rate'])}")
        print(f"\n{main_table}")
        if compare_table:
            print(f"\n{compare_table}")
        print("\n" + examples)
        print("===== END =====")


if __name__ == "__main__":
    main()
```

`load_run` gathers all of one run's result files, and says exactly what's missing if they aren't ready.

`main` builds the tables, saves them, uploads them, and optionally updates the README or prints a summary. `raise SystemExit(1)` ends the program with a failure code, so the pipeline notices.

`--summary` prints the block you'd send to someone for help: enough to understand the whole run, in one copy-paste.

## Check it

```bash
diff src/report.py answer-key/src/report.py
cp answer-key/tests/test_report.py tests/test_report.py
python -m pytest tests/test_report.py
```

Read `tests/test_report.py`. `test_wilson_known_value` and `test_mcnemar_known_value` check the maths against values worked out by hand. `test_content_with_backslashes_is_literal` is the lambda reason in action.

**Break it.** In `update_readme`, change the lambda line to the simple version:

```python
    return pattern.sub(r"\1" + content + r"\2", text)
```

`test_content_with_backslashes_is_literal` should now fail. Undo it.

## Try it on your real results

Add the project's README, with your names filled in:

```bash
cp answer-key/README.md README.md
sed -i 's#Bardiya-basafa/sft-text-to-sql#YOUR-USERNAME/text-to-sql-rebuild#g' README.md
```

Replace `YOUR-USERNAME` with your GitHub name. With `HF_TOKEN` set, this works on your laptop, because it restores the results from the Hub. No GPU needed.

```bash
python -m src.report --config configs/lora_qwen05b.yaml --update-readme --summary
```

Read your table. **Look at the numbers carefully.**

- Does the confidence interval for the base model overlap the fine-tuned one?
- What's the McNemar p-value? How many did each model alone get right?
- How much did empty tables inflate the score?

Then:

```bash
git diff README.md
```

You should see your real results replacing `_fill in_`. The `lora_vs_qlora` table stays empty until Chapter 40.

```bash
git add -A
git commit -m "Add results reporting and the README"
git push
```

Check your GitHub page. Your results now appear in the README.

## You're done when

- [ ] You can explain what a 95% confidence interval means, in plain words.
- [ ] You can explain why more test questions make the interval narrower.
- [ ] You can explain McNemar's test using coin flips, and why only disagreements count.
- [ ] You can explain the difference between "statistically significant" and "a big improvement".
- [ ] Your README has real results, generated by code.
- [ ] You can explain why `pick_examples` includes a failure.

Next: [Chapter 37: `pipeline.py` and the Makefile](37-pipeline-and-make.md)
