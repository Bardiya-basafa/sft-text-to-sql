"""Step 1-2 data: deterministic schema-disjoint splits, chat records, max_length selection.

Splits come from content hashes, not library shuffles, so every run on every machine
produces the same held-out test set. Schemas never cross splits, so test queries run
against tables the model has not seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from src.config import DataConfig, ProjectConfig, load_config
from src.hub import restore_artifacts, sync_artifacts
from src.prompts import build_chat_messages
from src.runtime import artifacts_dir, configure_process_env
from src.sql_eval import gold_is_usable

SPLIT_NAMES = ("train", "val", "test")

# Single-series chart colours from the shared reference palette (light mode).
_CHART_SURFACE = "#fcfcfb"
_CHART_SERIES = "#2a78d6"
_CHART_TEXT = "#0b0b0b"
_CHART_TEXT_MUTED = "#52514e"
_CHART_GRID = "#e8e7e3"


def normalize_text(text: str) -> str:
    return " ".join(text.split()).lower()


def stable_hash(*parts: str) -> int:
    return int(hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest(), 16)


def example_id(context: str, question: str) -> str:
    return f"{stable_hash('id', normalize_text(context), normalize_text(question)):064x}"[:16]


def assign_pool(context: str, *, test_fraction: float, val_fraction: float, seed: int) -> str:
    """Assign by schema hash, so every row sharing a schema lands in the same split."""
    bucket = stable_hash("pool", str(seed), normalize_text(context)) % 1_000_000 / 1_000_000
    if bucket < test_fraction:
        return "test"
    if bucket < test_fraction + val_fraction:
        return "val"
    return "train"


def clean_rows(raw_rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, str]], dict[str, int]]:
    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    raw_count = blank = duplicate = 0
    for row in raw_rows:
        raw_count += 1
        question = (row.get("question") or "").strip()
        context = (row.get("context") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not (question and context and answer):
            blank += 1
            continue
        key = (normalize_text(question), normalize_text(context))
        if key in seen:
            duplicate += 1
            continue
        seen.add(key)
        cleaned.append({"question": question, "context": context, "answer": answer})
    return cleaned, {"raw": raw_count, "blank": blank, "duplicate": duplicate}


def to_record(row: dict[str, str]) -> dict[str, Any]:
    return {
        "id": example_id(row["context"], row["question"]),
        "question": row["question"],
        "context": row["context"],
        "answer": row["answer"],
        "messages": build_chat_messages(row["context"], row["question"], row["answer"]),
    }


def assert_no_schema_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    schemas = {
        name: {normalize_text(row["context"]) for row in rows} for name, rows in splits.items()
    }
    names = list(schemas)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            shared = schemas[first] & schemas[second]
            if shared:
                raise ValueError(f"{len(shared)} schemas leak between {first} and {second}")


def build_splits(
    rows: list[dict[str, str]],
    *,
    sizes: dict[str, int],
    test_fraction: float,
    val_fraction: float,
    seed: int,
    is_usable: Callable[[str, str], bool] = gold_is_usable,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Take a stable sample from each pool, keeping only rows whose gold SQL executes."""
    pools: dict[str, list[dict[str, str]]] = {name: [] for name in SPLIT_NAMES}
    for row in rows:
        pool = assign_pool(
            row["context"], test_fraction=test_fraction, val_fraction=val_fraction, seed=seed
        )
        pools[pool].append(row)

    splits: dict[str, list[dict[str, Any]]] = {}
    stats: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        ordered = sorted(
            pools[name],
            key=lambda row: stable_hash("order", str(seed), row["context"], row["question"]),
        )
        selected: list[dict[str, Any]] = []
        rejected = 0
        for row in ordered:
            if len(selected) == sizes[name]:
                break
            if is_usable(row["context"], row["answer"]):
                selected.append(to_record(row))
            else:
                rejected += 1
        if len(selected) < sizes[name]:
            raise ValueError(
                f"Split '{name}' wanted {sizes[name]} rows but its pool only yielded "
                f"{len(selected)}. Raise test_fraction or val_fraction."
            )
        splits[name] = selected
        stats[name] = {
            "pool_rows": len(pools[name]),
            "selected": len(selected),
            "rejected_gold_not_usable": rejected,
        }
    assert_no_schema_leakage(splits)
    train_questions = {normalize_text(row["question"]) for row in splits["train"]}
    stats["test_questions_also_in_train"] = sum(
        normalize_text(row["question"]) in train_questions for row in splits["test"]
    )
    return splits, stats


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL, skipping a final line left partial by a killed session."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Skipping a partial line in {path}.")
    return rows


def _split_settings(cfg: ProjectConfig) -> dict[str, Any]:
    data: DataConfig = cfg.data
    return {
        "dataset": data.dataset,
        "revision": data.revision,
        "sizes": {"train": data.train_size, "val": data.val_size, "test": data.test_size},
        "test_fraction": data.test_fraction,
        "val_fraction": data.val_fraction,
        "seed": cfg.seed,
    }


def _splits_current(data_dir: Path, settings: dict[str, Any]) -> bool:
    stats_path = data_dir / "split_stats.json"
    if not stats_path.exists() or not all(
        (data_dir / f"{name}.jsonl").exists() for name in SPLIT_NAMES
    ):
        return False
    return json.loads(stats_path.read_text(encoding="utf-8")).get("settings") == settings


def ensure_splits(cfg: ProjectConfig) -> Path:
    """Create the splits once, or restore them. Safe to call from any step."""
    data_dir = artifacts_dir() / cfg.data_subdir
    settings = _split_settings(cfg)
    if _splits_current(data_dir, settings):
        return data_dir
    restore_artifacts(cfg.data_subdir)
    if _splits_current(data_dir, settings):
        print("Restored data splits from the Hub.")
        return data_dir

    from datasets import load_dataset

    print(f"Building splits from {cfg.data.dataset}...")
    dataset = load_dataset(cfg.data.dataset, revision=cfg.data.revision, split="train")
    rows, clean_stats = clean_rows(dataset)
    splits, split_stats = build_splits(
        rows,
        sizes=settings["sizes"],
        test_fraction=cfg.data.test_fraction,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.seed,
    )
    for name, records in splits.items():
        write_jsonl(data_dir / f"{name}.jsonl", records)
    stats = {"settings": settings, "cleaning": clean_stats, "splits": split_stats}
    (data_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    sync_artifacts(cfg.data_subdir)
    print(json.dumps(stats, indent=2))
    return data_dir


def load_split(cfg: ProjectConfig, name: str) -> list[dict[str, Any]]:
    return read_jsonl(ensure_splits(cfg) / f"{name}.jsonl")


def percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def choose_max_length(lengths: list[int], *, q: float, round_to: int) -> int:
    return math.ceil(percentile(lengths, q) / round_to) * round_to


def summarize_lengths(lengths: list[int]) -> dict[str, float]:
    summary: dict[str, float] = {
        f"p{q:g}": percentile(lengths, q) for q in (50, 90, 95, 99, 99.5, 99.9)
    }
    summary.update(mean=round(sum(lengths) / len(lengths), 2), min=min(lengths), max=max(lengths))
    return summary


def count_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    # Transformers 5 returns a BatchEncoding from apply_chat_template(tokenize=True),
    # so render to text first and tokenize separately.
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def plot_token_lengths(lengths: list[int], max_length: int, kept_pct: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.2), facecolor=_CHART_SURFACE)
    axis.set_facecolor(_CHART_SURFACE)
    bins = list(range(0, max(lengths) + 8, 8))
    axis.hist(lengths, bins=bins, color=_CHART_SERIES, edgecolor=_CHART_SURFACE, linewidth=2)
    axis.axvline(max_length, color=_CHART_TEXT, linewidth=2)
    axis.text(
        max_length,
        axis.get_ylim()[1] * 0.96,
        f"  max_length = {max_length}",
        color=_CHART_TEXT,
        va="top",
    )
    axis.set_title(
        f"max_length {max_length} keeps {kept_pct:.1f}% of training examples",
        loc="left",
        color=_CHART_TEXT,
    )
    axis.set_xlabel("Tokens per example (full chat template)", color=_CHART_TEXT_MUTED)
    axis.set_ylabel("Training examples", color=_CHART_TEXT_MUTED)
    axis.tick_params(colors=_CHART_TEXT_MUTED, length=0)
    axis.grid(axis="y", color=_CHART_GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(_CHART_GRID)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor=_CHART_SURFACE)
    plt.close(figure)


def length_stats_path(cfg: ProjectConfig) -> Path:
    return artifacts_dir() / cfg.data_subdir / "lengths" / f"{cfg.run_name}.json"


def ensure_length_stats(cfg: ProjectConfig, tokenizer: Any = None) -> dict[str, Any]:
    """Pick max_length from the training distribution and list rows that exceed it.

    Long rows are dropped from train and val rather than truncated, because truncation
    would cut the end-of-turn token from the answer. Test rows are never dropped.
    """
    ensure_splits(cfg)
    train_rows = load_split(cfg, "train")
    val_rows = load_split(cfg, "val")
    ids = "".join(row["id"] for row in train_rows + val_rows)
    fingerprint = hashlib.sha256(ids.encode("utf-8")).hexdigest()

    path = length_stats_path(cfg)
    if path.exists():
        stats = json.loads(path.read_text(encoding="utf-8"))
        if stats.get("fingerprint") == fingerprint:
            return stats

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)

    train_lengths = [count_tokens(tokenizer, row["messages"]) for row in train_rows]
    val_lengths = [count_tokens(tokenizer, row["messages"]) for row in val_rows]
    max_length = choose_max_length(
        train_lengths, q=cfg.data.max_length_percentile, round_to=cfg.data.max_length_round_to
    )
    dropped_ids = [
        row["id"]
        for row, length in zip(train_rows + val_rows, train_lengths + val_lengths, strict=True)
        if length > max_length
    ]
    kept_train = sum(length <= max_length for length in train_lengths)
    kept_pct = 100 * kept_train / len(train_lengths)
    stats = {
        "fingerprint": fingerprint,
        "tokenizer": cfg.model.name,
        "max_length": max_length,
        "selected_from": f"p{cfg.data.max_length_percentile:g} of train token lengths",
        "train_lengths": summarize_lengths(train_lengths),
        "val_lengths": summarize_lengths(val_lengths),
        "train_kept": kept_train,
        "train_kept_pct": round(kept_pct, 2),
        "val_kept": sum(length <= max_length for length in val_lengths),
        "dropped_ids": dropped_ids,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    plot_token_lengths(train_lengths, max_length, kept_pct, path.with_suffix(".png"))
    sync_artifacts(cfg.data_subdir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure_process_env()
    cfg = load_config(args.config, smoke=args.smoke)
    data_dir = ensure_splits(cfg)
    stats = ensure_length_stats(cfg)
    printable = {key: value for key, value in stats.items() if key != "dropped_ids"}
    printable["dropped_rows"] = len(stats["dropped_ids"])
    print(f"Data ready in {data_dir}")
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
