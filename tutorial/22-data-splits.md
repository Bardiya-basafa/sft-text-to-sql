# Chapter 22: `datasets` and `data.py` part 1: fair splits

**Runs on:** your laptop.

## Train, validation, test

You need three separate piles of examples.

**Think of it like school:**

| Pile | School version | What it's for |
|---|---|---|
| **Train** | Homework, with answers | The model learns from this |
| **Validation** (val) | Practice tests | Checked during training to see how it's going, and to pick the best version |
| **Test** | The final exam | Used only at the very end, for the score you report |

Why not just test on the homework? A student who memorized the homework would score 100% and still couldn't solve a new problem. You want to measure whether it *learned the skill*, and that takes questions it hasn't seen.

## Data leakage: the sneaky failure

**Leakage** means information from the exam slipped into the homework, making the score look better than it really is.

The obvious kind is the same question appearing in both piles. This dataset has a sneakier one. Look at these two rows:

```text
Question: How many heads are older than 56?
Schema:   CREATE TABLE head (age INTEGER)

Question: What is the average age of heads?
Schema:   CREATE TABLE head (age INTEGER)
```

These are different questions about the *same table*. If one is in train and one's in test, the model has already learned this table's column names, and the test is easier than it looks.

The fix: **split by schema, not by row.** All rows that share a schema go in the same pile. Then the exam only uses tables the model has never seen.

## The `datasets` library

**Try it.** Make `labs/lab_datasets.py`:

```python
from collections import Counter

from datasets import load_dataset

data = load_dataset(
    "b-mc2/sql-create-context",
    revision="9d80a6a118b838d9defc3798d659a54a2ac2ff37",
    split="train",
)

print(data)
print("rows:", len(data))
print("columns:", data.column_names)
print("features:", data.features)

print("--- the first row")
print(data[0])

print("--- rows 100 to 102")
for row in data.select(range(100, 103)):
    print(row["question"])
    print("  ", row["context"])
    print("  ", row["answer"])

print("--- how much do schemas repeat?")
schemas = Counter(row["context"] for row in data)
print("distinct schemas:", len(schemas))
for schema, count in schemas.most_common(3):
    print(count, schema)

print("--- filter")
joins = data.filter(lambda row: " JOIN " in row["answer"].upper())
print("rows with a JOIN:", len(joins))
print(joins[0]["answer"])
```

Run it with `python -m labs.lab_datasets`.

The first run downloads the data and caches it in `~/.cache/huggingface/`.

Things to notice:

- `load_dataset` returns an object that behaves like a list of dictionaries. `data[0]` is one row.
- `split="train"` is simply what this dataset's only pile is called. It has nothing to do with *your* train split. You'll make your own.
- `select` takes a range of rows, and `filter` keeps the rows where a function says true.
- **Some schemas repeat many times.** That's the leakage risk, and now you've seen it in the numbers.
- JOINs are a small share of the rows. So this model won't get much practice at them. Keep that in mind when you read your results.

## Hashing for a split that never changes

The usual way to split is to shuffle randomly and cut. This project avoids that, because a library's shuffle can change between versions, and you want the same exam forever.

So it uses the trick from Chapter 4. Hash each schema to get a fraction between 0 and 1:

```text
CREATE TABLE head (age INTEGER)  -->  hash  -->  0.0192...   under 0.03          -->  test
CREATE TABLE city (name TEXT)    -->  hash  -->  0.0417...   under 0.03 + 0.03   -->  val
CREATE TABLE film (year INT)     -->  hash  -->  0.7310...   anything else       -->  train
```

The same schema always hashes to the same number. So all its rows go in the same pile, on any computer, forever.

## Build it: the helpers

Create `src/data.py`:

```python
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
```

- **`normalize_text`** collapses whitespace and case, so `CREATE  TABLE t` and `create table t` count as the same schema.
- **`stable_hash`** joins the parts with `\x1f`, an invisible separator character, hashes them, and turns the result into a number. The separator keeps `("ab", "c")` from hashing the same as `("a", "bc")`.
- **`example_id`** makes a short, permanent id for each example: the first 16 hex characters of a hash. `:064x` formats the number as hex, padded to 64 characters.
- **`assign_pool`** is the picture above. The word `"pool"` in the hash means this usage won't correlate with other uses of the hash. `% 1_000_000 / 1_000_000` turns the huge number into a fraction.

Note the seed goes into the hash. A different seed gives a completely different split.

```python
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
```

Real datasets are messy. This removes rows with an empty field, and near-duplicates. It also counts what it removed, so you can report it. `raw_count = blank = duplicate = 0` sets all three to zero. `(row.get("question") or "")` handles both a missing key and a `None` value.

```python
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
```

**`to_record`** builds the final form of one example, including the `messages` list that training needs.

**`assert_no_schema_leakage`** is a guard. The hashing should already guarantee no overlap, but you check anyway. It makes a set of schemas for each split, and for each pair of splits it looks for an intersection (`&`, from Chapter 3). Any overlap stops everything.

It might look redundant, and that's the idea. If someone later changes the splitting code and makes a mistake, this catches it, rather than letting it silently inflate your results.

## Build it: making the splits

```python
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
```

Step by step:

1. **Sort each row into a pool** by schema hash.
2. **For each pool, order the rows by another hash.** This acts like a shuffle, but it never changes. Because the order depends on the content, it doesn't matter what order the rows came in.
3. **Walk down that list,** taking rows until the split has enough. Each row has to pass `is_usable`, meaning its gold SQL really runs. Broken rows are counted and skipped. (This is `gold_is_usable` from Chapter 11.)
4. **If a pool runs out,** stop with an error that says how to fix it.
5. **Check for leakage,** one last time.
6. **Count test questions that also appear in train.** Different tables can share question wording, such as "How many rows?" It's allowed, since the schemas differ, but it's worth reporting honestly.

`is_usable` is a function passed as an argument, and its default is the real check. Tests pass a fake that always says yes, so they run with no SQL at all. This is a neat pattern for testing.

## Build it: saving and loading

```python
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
```

You met both of these ideas in Chapter 4. Writing goes to a temporary file first, and is swapped in using `os.replace`. Reading skips a broken final line. A session can die at any moment, and these two functions make sure that never corrupts your data.

## Build it: only build the splits once

```python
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
```

`ensure_splits` shows a pattern used throughout the project. It's called *idempotent*: running it twice has the same effect as running it once.

1. **Are good splits on disk already?** Then done.
2. **If not, try the Hub,** and check again.
3. **If not, build them,** save them, and upload them.

How does it know that the splits on disk are "good"? `split_stats.json` records the settings used to make them. If you later change `train_size`, the settings no longer match, and they get rebuilt. Stale data can't sneak through.

The files get written first and the stats file last. So if a crash happens partway through, the stats file is missing, and the next run rebuilds it all. Writing the "this is finished" marker last is a good habit.

`load_split` is the one-liner everyone else calls. Baseline eval can call it before the data step ever ran, and it'll just build what it needs. That's why step 1 can come before step 2.

## Check it

The rest of the file comes in the next chapter, so compare only this part:

```bash
diff <(head -n 227 src/data.py) <(head -n 227 answer-key/src/data.py)
```

**Try it.** Make `labs/lab_splits.py`:

```python
import json
from collections import Counter

from src.config import load_config
from src.data import assign_pool, load_split, normalize_text, stable_hash
from src.runtime import artifacts_dir

print(normalize_text("CREATE   TABLE t\n (a INT)"))
print(stable_hash("hello") == stable_hash("hello"))

print("--- pools by schema, for 1000 made-up schemas")
pools = Counter(
    assign_pool(f"CREATE TABLE t{i} (a INT)", test_fraction=0.03, val_fraction=0.03, seed=42)
    for i in range(1000)
)
print(pools)

print("--- the real thing, smoke sized")
cfg = load_config("configs/lora_qwen05b.yaml", smoke=True)
test_rows = load_split(cfg, "test")
print(len(test_rows))
print(json.dumps(test_rows[0], indent=2))

stats = json.loads((artifacts_dir() / cfg.data_subdir / "split_stats.json").read_text())
print(json.dumps(stats["cleaning"], indent=2))
print(json.dumps(stats["splits"], indent=2))
```

Run it with `python -m labs.lab_splits`.

- The pools should come out around 3% test, 3% val and 94% train. Your exact numbers depend on the hash, not on luck, so anyone gets the same counts.
- Then it builds the smoke splits and prints one complete record, with its `messages`. **Read this record.** It's what the whole pipeline passes around.
- The stats show how many rows were cleaned and rejected.

Run it again. The second time it's instant, because the splits already exist. Delete the folder, and run again:

```bash
rm -rf artifacts/data-smoke
python -m labs.lab_splits
```

If `HF_TOKEN` is set, you'll see `Restored data splits from the Hub.`, because the first run uploaded them. Now look in the Hub's web page, at your `sft-text-to-sql-artifacts` repo, and find `data-smoke`.

**Break it.** Prove the split doesn't depend on input order. In the Python prompt:

```python
>>> from src.data import build_splits
>>> rows = [{"question": f"Q{i}", "context": f"CREATE TABLE t{i} (a INT)", "answer": "SELECT 1"} for i in range(1000)]
>>> options = dict(sizes={"train": 40, "val": 10, "test": 10}, test_fraction=0.2, val_fraction=0.2, seed=42, is_usable=lambda c, a: True)
>>> a, _ = build_splits(rows, **options)
>>> b, _ = build_splits(list(reversed(rows)), **options)
>>> a == b
True
>>> options["seed"] = 7
>>> c, _ = build_splits(rows, **options)
>>> a == c
False
```

```bash
git add -A
git commit -m "Add schema-disjoint data splits"
git push
```

## You're done when

- [ ] You can explain train, validation and test using the school analogy.
- [ ] You can explain why this project splits by schema rather than by row.
- [ ] You can explain how hashing gives a split that never changes.
- [ ] You can explain why `assert_no_schema_leakage` exists, even though the hashing should be enough.
- [ ] You can explain what "idempotent" means, and how `ensure_splits` achieves it.
- [ ] You've read one full record from `test.jsonl`.

Next: [Chapter 23: `data.py` part 2](23-data-lengths.md)
