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


def mcnemar_exact(only_first_correct: int, only_second_correct: int) -> float:
    """Two-sided exact McNemar p-value for paired correct/incorrect outcomes."""
    discordant = only_first_correct + only_second_correct
    if discordant == 0:
        return 1.0
    smaller = min(only_first_correct, only_second_correct)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return min(1.0, 2 * tail)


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


def update_readme(text: str, section: str, content: str) -> str:
    """Replace the block between the RESULTS markers for one section."""
    pattern = re.compile(
        rf"(<!-- RESULTS:{re.escape(section)}:START -->\n).*?(\n<!-- RESULTS:{re.escape(section)}:END -->)",
        re.S,
    )
    if not pattern.search(text):
        raise ValueError(f"README has no markers for section '{section}'")
    return pattern.sub(lambda match: match.group(1) + content + match.group(2), text)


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
