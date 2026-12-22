# Chapter 23: `data.py` part 2: token lengths and charts

**Runs on:** your laptop.

## Why length matters

When a GPU trains on a batch, every row in it gets padded to the length of the longest row. Memory use grows with that length. One enormous example in a batch makes the whole batch expensive, and it can crash the run.

So you set a limit, `max_length`. But how big?

- **Too big:** you waste memory, and it could run out.
- **Too small:** you lose examples.

The right answer comes from looking at the data. You'd want to keep nearly all the examples and ignore the rare giants.

## Percentiles

A *percentile* tells you where a value stands in a sorted list. The 90th percentile is the value that 90% of the items are at or below.

**Think of it like this:** line up 100 kids by height. The 90th percentile is the height of kid number 90.

Why not the average, or the maximum? Lengths are lopsided. Most are short, with a few very long ones. The maximum is set by one single oddball, and the average ignores the long end entirely. A high percentile says what you need: "99.5% of examples fit under this."

The config sets `max_length_percentile: 99.5` and `max_length_round_to: 8`.

## Truncate or drop?

If an example is too long, you could cut off its end. That's called *truncating*, and it's how most tutorials handle this. Here it would be a mistake. The end of an example is the answer, and it includes `<|im_end|>`, the "stop" signal. A truncated example teaches the model to write half a query and never stop.

So the project **drops** long examples from training rather than cutting them. Test examples are never dropped, because that would be quietly making the exam easier.

## Build it: the maths

Add to `src/data.py`:

```python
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
```

**`percentile`** is the line-of-kids idea. Sort them, work out the position with `q / 100 * count`, round up, and subtract 1, because lists count from 0. `max(1, ...)` protects a very small `q`.

**`choose_max_length`** rounds up to a multiple of 8. `ceil(x / 8) * 8` is the classic round-up trick: 25 becomes 32. GPUs tend to run slightly better on multiples of 8, and it's tidier.

**`summarize_lengths`** records a full picture for your reports. `f"p{q:g}"` formats the number without extra zeros: `p50`, `p99.5`. `.update(mean=..., ...)` adds more keys.

**`count_tokens`** counts the *full* chat format, including the system prompt and special tokens. Counting only the question would underestimate it. This is what training actually sees.

**Try it.** In `python`:

```python
>>> from src.data import percentile, choose_max_length, summarize_lengths
>>> values = list(range(1, 101))
>>> percentile(values, 50), percentile(values, 90), percentile(values, 99.5)
(50, 90, 100)
>>> choose_max_length([10] * 99 + [100], q=99, round_to=8)
16
>>> choose_max_length([10] * 99 + [100], q=100, round_to=8)
104
>>> summarize_lengths([1, 2, 3, 4])
{'p50': 2, 'p90': 4, 'p95': 4, 'p99': 4, 'p99.5': 4, 'p99.9': 4, 'mean': 2.5, 'min': 1, 'max': 4}
```

Look at the middle two lines. One long example out of a hundred, and `q=100` jumps from 16 to 104. That's the argument against using the maximum: it would make every batch cost several times more, to fit one row.

## Matplotlib: drawing a chart

**Matplotlib** is Python's standard chart library. You'll use it for one chart: a histogram of lengths.

A *histogram* shows how values are spread out. It groups values into ranges, called *bins*, and draws a bar for how many fall into each bin.

**Try it.** Make `labs/lab_plot.py`:

```python
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = random.Random(0)
lengths = [int(rng.gauss(90, 18)) for _ in range(5000)] + [rng.randint(150, 300) for _ in range(30)]

figure, axis = plt.subplots(figsize=(8, 4))
axis.hist(lengths, bins=range(0, 320, 8))
axis.axvline(160, color="black")
axis.set_title("Made-up lengths")
axis.set_xlabel("Tokens per example")
axis.set_ylabel("Examples")
figure.tight_layout()
figure.savefig("labs/plot.png", dpi=150)
plt.close(figure)
print("saved labs/plot.png")
```

Run it, and open `labs/plot.png`:

```bash
python -m labs.lab_plot
xdg-open labs/plot.png
```

`xdg-open` opens a file with your default program.

| Code | Meaning |
|---|---|
| `matplotlib.use("Agg")` | Draw to a file, not a window. It's required on a server with no screen, and it has to come before importing `pyplot`. |
| `plt.subplots(figsize=(8, 4))` | Make a chart: `figure` is the whole picture and `axis` is the plot area. The size is in inches. |
| `axis.hist(values, bins=...)` | Draw a histogram |
| `axis.axvline(x)` | Draw a vertical line at `x` |
| `figure.savefig(path, dpi=150)` | Save it. `dpi` sets the resolution. |
| `plt.close(figure)` | Free the memory |

The long tail on the right is the point. Most values are in a hump, and a few stragglers go far beyond it.

## Build it: the chart and the stats

```python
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
```

Mostly the same calls as your lab, with some design choices:

- **The title states the conclusion:** "max_length 160 keeps 99.5% of training examples". A reader gets the message without studying the chart.
- **The line is labelled directly,** using `axis.text`, so there's no need for a legend. `axis.get_ylim()[1]` is the top of the chart.
- **Clutter is removed:** `spines` are the chart's border lines, and most get hidden. The tick marks have zero length. Light horizontal gridlines stay, behind the bars, thanks to `set_axisbelow(True)`.
- **`edgecolor` matching the background** puts a small gap between bars.

```python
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
```

The same "only do it once" pattern as before.

- **Fingerprint:** a hash of all the example ids. If the data changes, the fingerprint changes and the stats get rebuilt. A *fingerprint* is the project's general tool for detecting stale results. You'll see it again in `evaluate.py`.
- **`max_length` comes from train only.** Choosing a setting from the test data would be a small form of leakage.
- **`dropped_ids`** is a list of rows over the limit, kept for `train.py` to remove.
- **The stats file is named after the run** (`{cfg.run_name}.json`). The two models could tokenize differently, so each run gets its own stats.

## Build it: the command

```python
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
```

Standard for all the project's modules. It parses the options, sets up the environment, does the job and prints a summary. `dropped_ids` could be long, so only its count gets printed.

## Check it

```bash
diff src/data.py answer-key/src/data.py
```

## Run the real thing

**Try it.** First the smoke version:

```bash
python -m src.data --config configs/lora_qwen05b.yaml --smoke
```

Then the real one, with no `--smoke`. This takes a little while, since it runs the gold SQL of about 10,700 rows in the sandbox, and tokenizes 10,500. It's still CPU work, and you don't need a GPU.

```bash
python -m src.data --config configs/lora_qwen05b.yaml
```

Read what it prints:

- **`cleaning`**: how many rows were blank or duplicates.
- **`splits`**: for each split, how many rows its pool had, how many were selected, and how many were rejected because the gold SQL didn't run.
- **`test_questions_also_in_train`**: reused question wording across different schemas.
- **`max_length`**: your project's maximum, chosen by data.
- **`train_kept_pct`**: should be about 99.5.
- **`dropped_rows`**: how many got dropped.

Then look at your data:

```bash
ls -la artifacts/data artifacts/data/lengths
wc -l artifacts/data/*.jsonl
head -n 1 artifacts/data/train.jsonl | python -m json.tool
xdg-open artifacts/data/lengths/qwen2.5-0.5b-lora-text-to-sql.png
```

`python -m json.tool` pretty-prints JSON, and it comes with Python. `wc -l` should show 10000, 500 and 200 lines.

**Look at the chart.** Does the title match `train_kept_pct`? Where's the hump? How long is the tail?

If `HF_TOKEN` is set, this is all now in your private Hub repo too. A Colab session can restore it in seconds, without any of this work.

**Try this:** run the same command again. It should finish almost instantly, because nothing is stale.

**Break it.** In `configs/lora_qwen05b.yaml`, change `test_size` to `201` and rerun with `python -m src.data --config configs/lora_qwen05b.yaml`. It rebuilds everything, because the settings don't match. Change it back to `200` and rerun, to restore your splits.

## Build it: the tests

```bash
cp answer-key/tests/test_data.py tests/test_data.py
python -m pytest tests/test_data.py
```

Open and read the file. Notice:

- **`make_rows`** generates fake data, and `split(...)` passes `is_usable=lambda context, answer: True`. So most tests don't touch SQL at all, and they run fast.
- **`test_input_order_does_not_matter`** and **`test_is_deterministic`** are the guarantees you just tried by hand.
- **`test_shared_schema_stays_in_one_pool`** checks two spellings of the same schema go to the same pool.
- **`test_leakage_check_detects_a_shared_schema`** confirms the guard actually works, by feeding it bad data on purpose. A guard that's never been seen to fire might not work at all.
- **`test_skips_a_partial_final_line`** covers the killed-session case. `tmp_path` keeps it away from your real files.

If a test fails and `diff` is silent, send Claude the output.

```bash
python -m pytest -k "not TestSpaceDrift"
git add -A
git commit -m "Add token length analysis and data tests"
git push
```

Note that `artifacts/` isn't committed. Check with `git status`, and it should never be listed.

## You're done when

- [ ] You can explain percentiles using the line of kids.
- [ ] You can explain why using the maximum as `max_length` is a bad idea.
- [ ] You can explain why long examples are dropped, not truncated.
- [ ] You've seen your histogram, and you know your `max_length`.
- [ ] `wc -l` shows 10000, 500 and 200.
- [ ] `diff src/data.py answer-key/src/data.py` is silent and the tests pass.

Next: [Chapter 24: `generate.py`](24-generate.md)
