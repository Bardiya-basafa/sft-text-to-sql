# Chapter 37: `pipeline.py` and the Makefile

**Runs on:** Laptop.

So far you've run each step by hand: data, then the baseline, then training, and so on. That's nine commands to remember, in the right order, with the right flags. People get that wrong, especially at midnight.

This chapter adds two layers of automation:

- **`src/pipeline.py`** runs all the steps, in order, with one command.
- **The Makefile** gives those long commands short names, like `make test`.

**Think of it like this:** you've been cooking a meal by reading each step out loud to yourself. `pipeline.py` is the written recipe that runs the steps in order. `make` is the sticky note on the fridge that says "for dinner, follow recipe 3".

## Part 1: `pipeline.py`

### The idea

The pipeline does no real work of its own. All it does is run the modules you already built, one after the other. Each one runs in its own process.

You built the tool for this in Chapter 20: `run_module`. Here's why a separate process per step matters:

- **GPU memory is released.** When a process ends, the operating system takes back everything it held. So the eval step can't be squeezed by memory left over from training.
- **A failure stops everything.** `run_module` raises an error if the step fails, so later steps don't run on bad results.
- **Every step can be rerun on its own.** The steps are already idempotent (you learned that word in Chapter 22): finished work gets skipped.

That last point is what makes the whole thing simple. After a disconnect, you run the same command again. Finished steps notice and return quickly, and the unfinished one picks up where it stopped.

### Build it: the top of the file

Make `src/pipeline.py`:

```python
"""Run the whole pipeline with one command. Rerun after a disconnect to continue.

Every step is idempotent and each runs in its own process, so GPU memory is fully released
between steps and finished work is skipped. --smoke runs everything on a tiny subset and
tests a real Hub resume: it stops training partway, deletes local checkpoints, then requires
training to continue from the Hub.

    python -m src.pipeline --config configs/lora_qwen05b.yaml --smoke
    python -m src.pipeline --config configs/lora_qwen05b.yaml
    python -m src.pipeline --config configs/qlora_qwen15b.yaml --compare configs/lora_qwen05b.yaml
"""

from __future__ import annotations

import argparse

from src.config import ProjectConfig, load_config
from src.hub import hub_enabled
from src.runtime import configure_process_env, run_module

STEPS = (
    "preflight", "data", "baseline", "train", "merge", "eval", "report", "ship", "space",
)  # fmt: skip
```

`STEPS` is the official order. It's a tuple, because the order should never change while the program runs.

The `# fmt: skip` comment tells code formatters (tools that tidy your code's layout) to leave this one on a single line.

Notice what's **not** imported: no `torch`, no `transformers`. This file only ever starts other programs, so it stays small and fast.

### Build it: the plan

```python
def build_plan(
    cfg: ProjectConfig, config_path: str, *, compare: str | None = None, use_hub: bool = True
) -> dict[str, list[tuple[str, list[str]]]]:
    """Map each step to the modules it runs. Steps that do not apply get an empty list."""
    flags = ["--config", config_path] + (["--smoke"] if cfg.smoke else [])
    compare_flags = ["--compare", compare] if compare else []
    if cfg.smoke:
        # Without the Hub, the local checkpoint is the only one there is to resume from.
        wipe = ["--wipe-local-checkpoints"] if use_hub else []
        train_commands = [
            ("src.train", [*flags, "--stop-after-steps", "2"]),
            ("src.train", [*flags, *wipe, "--require-resume"]),
        ]
    else:
        train_commands = [("src.train", flags)]
    return {
        "preflight": [("src.runtime", ["--preflight", *flags])],
        "data": [("src.data", flags)],
        "baseline": [("src.evaluate", ["--which", "base", *flags])],
        "train": train_commands,
        "merge": [("src.ship", ["--action", "merge", *flags])] if cfg.ship.merge else [],
        "eval": [("src.evaluate", ["--which", "finetuned", *flags])],
        "report": [("src.report", [*flags, *compare_flags, "--summary"])],
        "ship": [("src.ship", ["--action", "push", *flags])],
        "space": [("src.ship", ["--action", "space", *flags])] if cfg.ship.space_repo else [],
    }
```

This is the most important design choice in the file, so let's go slowly.

**`build_plan` doesn't run anything.** It returns plain data: a dictionary saying "for this step, run these modules with these arguments".

Why not simply call the modules right here? Because then you couldn't test it without a GPU, a Hub account and an hour of your time. Plain data can be inspected in a millisecond. In the tests later in this chapter, you'll check the plan's whole logic without running a single step.

**Think of it like this:** writing a shopping list is separate from going shopping. You can check the list for mistakes before you've left the house.

Let's read the return type, since it looks scary: `dict[str, list[tuple[str, list[str]]]]`.

| Piece | Meaning | Example |
|---|---|---|
| `dict[str, ...]` | Step names map to something | `"data": ...` |
| `list[...]` | Each step has a list of commands | `[...]` |
| `tuple[str, list[str]]` | Each command is a module and its arguments | `("src.data", ["--config", "x.yaml"])` |

**Why does each step hold a list?** Because some steps need more than one command, and some need none:

| Number of commands | When | Example |
|---|---|---|
| Two | Smoke training | Stop early, then resume from the Hub |
| One | Most steps | `data`, `eval` |
| None (an empty list) | The step doesn't apply | QLoRA has no `merge` and no `space` |

**The smoke test's two training commands** are the same disaster test you ran by hand in Chapter 33. The first stops partway, as if Colab had killed it. The second deletes local checkpoints and fails if it can't resume from the Hub. Now the pipeline does it for you.

**`[*flags, "--stop-after-steps", "2"]`:** the `*` unpacks a list into a new list. If `flags` is `["--config", "x.yaml"]`, this gives `["--config", "x.yaml", "--stop-after-steps", "2"]`.

**`if cfg.ship.merge else []`:** the config decides. There's no `if model_is_qlora` anywhere in this code. The config says what to do, and the code obeys it.

### Build it: choosing steps

```python
def select_steps(requested: str | None) -> list[str]:
    if not requested:
        return list(STEPS)
    steps = [step.strip() for step in requested.split(",") if step.strip()]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise ValueError(f"Unknown steps {unknown}. Choose from {list(STEPS)}.")
    return [step for step in STEPS if step in steps]
```

This handles `--steps eval,report`. Line by line:

| Code | What it does |
|---|---|
| `if not requested` | No `--steps` given, so run all of them |
| `requested.split(",")` | `"train,data"` becomes `["train", "data"]` |
| `step.strip()` and `if step.strip()` | Cleans spaces, and drops blanks. So `"train, data,"` still works. |
| `set(steps) - set(STEPS)` | Set subtraction: anything you asked for that isn't a real step |
| `raise ValueError` | A typo stops the program right away |
| `[step for step in STEPS if step in steps]` | **Loops over `STEPS`, not over your request** |

The last line is subtle. If you ask for `train,data`, you get `["data", "train"]`. You can't accidentally run them in the wrong order, because the loop follows the official order.

**Why reject typos?** Imagine `--steps data,trian` didn't fail. The pipeline would run `data`, skip the misspelled step without saying anything, and report success. You'd walk away thinking training had finished.

### Build it: retries

```python
def run_with_retries(module: str, args: list[str], retries: int) -> None:
    for attempt in range(retries + 1):
        try:
            run_module(module, *args)
            return
        except RuntimeError as exc:
            if attempt == retries:
                raise
            print(f"Retrying {module} after failure ({attempt + 1}/{retries}): {exc}")
```

Networks fail for a second and then recover. The Hub might return a temporary error partway through hours of work, and it would be a shame to stop for that.

With `retries=1`, `range(2)` gives attempts 0 and 1:

| Attempt | Result | What happens |
|---|---|---|
| 0 | Success | `return`, and we're done |
| 0 | Failure | `0 == 1` is false, so it prints a message and loops again |
| 1 | Success | `return` |
| 1 | Failure | `1 == 1` is true, so `raise` passes the error up |

A plain `raise` with nothing after it means "throw the same error again". It's how the error escapes, once you're out of tries.

A retry is cheap here because the steps are idempotent. The second attempt doesn't start over. It carries on from the last save.

### Build it: `main`

```python
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", help=f"Comma-separated subset of: {','.join(STEPS)}")
    parser.add_argument("--compare", help="LoRA config to compare against in the report step.")
    parser.add_argument("--retries", type=int, default=1, help="Retries per command.")
    parser.add_argument(
        "--clean-smoke", action="store_true", help="Delete smoke state and -smoke repos, then exit."
    )
    args = parser.parse_args()

    configure_process_env()
    cfg = load_config(args.config, smoke=args.smoke or args.clean_smoke)

    if cfg.smoke:
        from src.hub import clean_smoke_state

        print("Clearing earlier smoke state (only paths and repos named *-smoke*).")
        clean_smoke_state(cfg)
        if args.clean_smoke:
            return

    plan = build_plan(cfg, args.config, compare=args.compare, use_hub=hub_enabled())
    for step in select_steps(args.steps):
        commands = plan[step]
        if not commands:
            print(f"\n=== {step}: not applicable to this config, skipping ===")
            continue
        print(f"\n=== {step} ===", flush=True)
        for module, module_args in commands:
            # A retry after the simulated disconnect would hide a resume failure.
            retries = 0 if cfg.smoke else args.retries
            run_with_retries(module, module_args, retries)
    print(f"\nPipeline finished: {cfg.run_name}")


if __name__ == "__main__":
    main()
```

Some details worth stopping for:

- **`description=__doc__`:** `__doc__` is the text at the top of the file. So `--help` shows the usage examples you wrote.
- **`RawDescriptionHelpFormatter`:** without it, `argparse` squashes your text into one paragraph, and the examples become unreadable. This keeps your line breaks.
- **`clean_smoke_state`:** a smoke run starts by clearing the last smoke run. That's why you never get "Training already finished" from a repeated pipeline smoke. Chapter 21 showed why this deletion is safe: it refuses to run on anything but a smoke config.
- **`flush=True`:** prints can wait in a buffer. Flushing makes the step's title appear before that step's output, not after it.
- **`retries = 0 if cfg.smoke else args.retries`:** the most interesting line. See below.

**Why does a smoke run never retry?** The smoke test exists to catch failures. Say the resume is broken, and the second training command crashes after doing a little work and saving something to the Hub. A retry would start from that new state and might well succeed. The pipeline would finish with a green result, and you'd believe that recovery works when it doesn't. A retry would have covered up the very bug the test exists to find.

So for a real run, retries are helpful. For a test, they hide information.

### Check it

```bash
diff src/pipeline.py answer-key/src/pipeline.py
```

### Try it: read the plan

You can read every plan the pipeline could make, without running any of it.

Make `labs/lab_plan.py`:

```python
from src.config import load_config
from src.pipeline import build_plan, select_steps

LORA = "configs/lora_qwen05b.yaml"
QLORA = "configs/qlora_qwen15b.yaml"


def show(title, plan):
    print(f"\n=== {title} ===")
    for step, commands in plan.items():
        if not commands:
            print(f"{step:10} (skipped)")
        for module, args in commands:
            print(f"{step:10} python -m {module} {' '.join(args)}")


show("REAL LoRA", build_plan(load_config(LORA), LORA))
show("SMOKE", build_plan(load_config(LORA, smoke=True), LORA))
show("QLoRA", build_plan(load_config(QLORA), QLORA, compare=LORA))

print()
print(select_steps("train,data"))
try:
    select_steps("data,trian")
except ValueError as exc:
    print("Refused:", exc)
```

Run it with `python -m labs.lab_plan`. Here's the first section:

```text
=== REAL LoRA ===
preflight  python -m src.runtime --preflight --config configs/lora_qwen05b.yaml
data       python -m src.data --config configs/lora_qwen05b.yaml
baseline   python -m src.evaluate --which base --config configs/lora_qwen05b.yaml
train      python -m src.train --config configs/lora_qwen05b.yaml
merge      python -m src.ship --action merge --config configs/lora_qwen05b.yaml
eval       python -m src.evaluate --which finetuned --config configs/lora_qwen05b.yaml
report     python -m src.report --config configs/lora_qwen05b.yaml --summary
ship       python -m src.ship --action push --config configs/lora_qwen05b.yaml
space      python -m src.ship --action space --config configs/lora_qwen05b.yaml
```

Those are the same commands you've been typing since Chapter 23. You could copy any line and run it.

Now find these three things in your output:

1. **SMOKE** has two `train` lines, and every line has `--smoke`.
2. **SMOKE** still has `merge`, but `space` says `(skipped)`. You can't make a demo from a tiny test.
3. **QLoRA** skips `merge` and `space`, and its `report` line has `--compare`.

And the end of the output:

```text
['data', 'train']
Refused: Unknown steps ['trian']. Choose from ['preflight', 'data', 'baseline', 'train', 'merge', 'eval', 'report', 'ship', 'space'].
```

### Try it: watch a retry

Make `labs/flaky.py`. It fails the first time and works the second:

```python
import sys
from pathlib import Path

marker = Path("labs/flaky_marker.txt")
if not marker.exists():
    marker.write_text("I failed once")
    print("First try: failing on purpose.")
    sys.exit(1)
marker.unlink()
print("Second try: it worked.")
```

And `labs/lab_retry.py`:

```python
from pathlib import Path

from src.pipeline import run_with_retries

marker = Path("labs/flaky_marker.txt")

print("--- With one retry ---")
marker.unlink(missing_ok=True)
run_with_retries("labs.flaky", [], retries=1)
print("The pipeline carries on, and never knew anything went wrong.")

print("\n--- With no retries (what smoke does) ---")
marker.unlink(missing_ok=True)
try:
    run_with_retries("labs.flaky", [], retries=0)
except RuntimeError as exc:
    print("The failure is visible:", str(exc).splitlines()[0])
marker.unlink(missing_ok=True)
```

Run `python -m labs.lab_retry`. The first section recovers, and the second shows the failure.

The same broken program gives two different outcomes. That's the difference between a real run (keep going) and a test (tell me everything).

### Try it: run one real step

```bash
python -m src.pipeline --help
```

Check that your usage examples show up with their line breaks intact.

Now run a real step. Your data was built back in Chapter 23, so this should be fast:

```bash
python -m src.pipeline --config configs/lora_qwen05b.yaml --steps data
```

You should see `=== data ===`, the output of `src.data`, and then `Pipeline finished: qwen2.5-0.5b-lora-text-to-sql` (with your `-v2` if you added one).

### Build it: the tests

Copy the test file:

```bash
cp answer-key/tests/test_config_and_pipeline.py tests/test_config_and_pipeline.py
python -m pytest tests/test_config_and_pipeline.py
```

Read through it. It has three classes. Here's what the most interesting tests protect:

| Test | What goes wrong without it |
|---|---|
| `test_rejects_an_unknown_key` | A typo in the YAML (`learning_rat`) gets ignored, and you train with the wrong settings |
| `test_runs_share_data_and_hyperparameters_for_a_fair_comparison` | Someone changes the learning rate in only one config, and LoRA vs QLoRA stops being a fair comparison |
| `test_only_qlora_quantizes_and_only_lora_merges` | Someone tries to ship a merged 4-bit model (Chapter 40 explains why that's bad) |
| `test_is_isolated_from_real_runs` | A smoke run writes over your real results. It checks the run name, data folder, run folder, checkpoint repo, model repo and eval folder. |
| `test_every_repo_it_can_delete_is_marked_smoke` | The cleanup deletes a real repo. This is the most frightening failure in the project. |
| `test_is_private_and_skips_the_space` | A tiny test model goes public under your name |
| `test_is_small` | "Smoke" quietly grows until it takes an hour |
| `test_lora_covers_every_step_in_order` | A step is left out of the plan |
| `test_merge_runs_before_the_final_eval` | You test one model and ship another. The final eval has to be on the merged model. |
| `test_qlora_skips_merge_and_space` | QLoRA tries to do something its config forbids |
| `test_compare_flag_reaches_the_report` | `--compare` is accepted, but goes nowhere |
| `test_smoke_interrupts_training_then_requires_a_resume` | The disaster test gets removed by accident, and smoke keeps passing without proving anything |
| `test_select_steps_keeps_pipeline_order` | `--steps train,data` runs training first |

Notice how much is tested with so little. Those plan tests finish in a fraction of a second, because `build_plan` returns plain data. That design choice paid off here.

**Break it.** In `configs/qlora_qwen15b.yaml`, change `learning_rate: 0.0002` to `learning_rate: 0.0003`. Run:

```bash
python -m pytest tests/test_config_and_pipeline.py
```

The fairness test fails, and its output shows the two `train` sections with different values. Without the test, your comparison would have silently measured two things at once. Put it back.

**Break it.** In `src/pipeline.py`, change `for step in STEPS if step in steps` to `for step in steps if step in STEPS`. The order test fails, with `['train', 'data']` where it wanted `['data', 'train']`. Put it back.

**Break it.** In `src/pipeline.py`, delete `"--require-resume"` from the smoke commands, and run the tests. That's the guard that makes the disaster test mean something, and `test_smoke_interrupts_training_then_requires_a_resume` catches its removal. Put it back.

Now commit:

```bash
git add src/pipeline.py tests/test_config_and_pipeline.py
git commit -m "Add the one-command pipeline"
```

## Part 2: Make

### What Make is

`make` is an old tool, from 1976, that runs commands by name. It was built for compiling programs, where it works out what needs rebuilding. This project uses a small part of it: giving short names to long commands.

| Instead of typing | You type |
|---|---|
| `python -m pytest` | `make test` |
| `python -m src.pipeline --config configs/lora_qwen05b.yaml --smoke` | `make smoke` |
| `python -m src.pipeline --config configs/qlora_qwen15b.yaml --compare configs/lora_qwen05b.yaml` | `make qlora` |

It has another benefit too. Anyone who opens the project can read the Makefile and see, in one place, what can be done with this project.

The commands go in a file with the exact name `Makefile`.

### Try it: Make from zero

Check you have it:

```bash
make --version
```

If it's missing, install it with `sudo apt install make`.

Go to your playground, away from the project:

```bash
mkdir -p ~/playground/make-lab
cd ~/playground/make-lab
```

Make a file named `Makefile`, and put this in it:

```make
NAME ?= world

.PHONY: hello goodbye all

hello:
	@echo "Hello, $(NAME)!"

goodbye:
	@echo "Goodbye, $(NAME)!"

all: hello goodbye
```

**Those indented lines must start with a real Tab, not spaces.** That's the single most famous gotcha in Make. VS Code knows this and uses tabs in a Makefile.

Now run these one at a time:

```bash
make hello
make goodbye
make all
make
make hello NAME=friend
```

Expected:

```text
Hello, world!
Goodbye, world!
Hello, world!
Goodbye, world!
Hello, world!
Hello, friend!
```

The fourth one, plain `make`, ran `hello`. With no name given, Make runs the first target in the file.

Here's what each part means:

| Syntax | Meaning |
|---|---|
| `hello:` | A **target**: a name you can ask for |
| Tab + a command | A **recipe** line: what to run for that target |
| `@echo ...` | The `@` means "don't print this command before running it". Remove it and you see the command twice over: once as the command, once as its output. |
| `NAME ?= world` | A variable. `?=` means "use this value, unless one was already given". |
| `$(NAME)` | Use the variable. The round brackets are required. |
| `all: hello goodbye` | `all` **depends on** `hello` and `goodbye`, so they run first |
| `.PHONY: ...` | "These are command names, not files" |

**Three ways to set a variable:**

```bash
make hello                 # uses the default from the file
make hello NAME=friend     # on the command line
NAME=pal make hello        # from the environment, which ?= also respects
```

### Try it: a dry run

The `-n` flag means "show me what you would run, but don't run it".

```bash
make -n hello
```

It prints the `echo` command, and doesn't say hello. You'll use this in a minute to safely inspect commands that upload things or spend GPU time.

### Break it: three classic mistakes

**Mistake 1: spaces instead of a tab.** Replace the Tab before `@echo "Hello...` with four spaces, and run `make hello`:

```text
Makefile:6: *** missing separator.  Stop.
```

Newer versions of Make may add a helpful hint about a Tab. Now you'll recognize this error for life. Put the Tab back.

**Mistake 2: why `.PHONY` matters.** Make was designed around files. A target's name is normally the name of a file it builds, and if that file exists, Make assumes the job's done.

Delete the `.PHONY` line, then:

```bash
touch hello
make hello
```

```text
make: 'hello' is up to date.
```

The file `hello` exists, so Make thinks there's nothing to do. Your command never ran. Put the `.PHONY` line back and run `make hello`, and it works, even with the file there. Then clean up with `rm hello`.

**This isn't a made-up risk.** This project has a target called `test` and a folder called `tests`. One small slip in naming, and without `.PHONY`, `make test` could print "up to date" and run no tests at all, and you'd believe they passed.

**Mistake 3: an unknown target.** Run `make goodnight`:

```text
make: *** No rule to make target 'goodnight'.  Stop.
```

### Build it: the real Makefile

Go back to your project:

```bash
cd ~/text-to-sql-rebuild
```

Make a file called `Makefile`:

```make
CONFIG ?= configs/lora_qwen05b.yaml
QLORA_CONFIG ?= configs/qlora_qwen15b.yaml
PYTHON ?= python

.PHONY: help publish test smoke lora qlora clean-smoke readme readme-lora

help:
	@echo "publish      Create the GitHub repo and push (first-time setup)"
	@echo "test         Run the CPU tests"
	@echo "smoke        Tiny end-to-end run, including a resume from the Hub"
	@echo "lora         Steps 1-4: baseline, data, train, merge, eval, report, push, Space"
	@echo "qlora        Step 5: QLoRA run compared with the LoRA run"
	@echo "clean-smoke  Delete smoke state and the private *-smoke Hub repos"
	@echo "readme       Fill the README results from the Hub (both runs)"
	@echo "readme-lora  Fill the README results from the Hub (LoRA run only)"

publish:
	bash scripts/publish_github.sh

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) -m src.pipeline --config $(CONFIG) --smoke

lora:
	$(PYTHON) -m src.pipeline --config $(CONFIG)

qlora:
	$(PYTHON) -m src.pipeline --config $(QLORA_CONFIG) --compare $(CONFIG)

clean-smoke:
	$(PYTHON) -m src.pipeline --config $(CONFIG) --clean-smoke

readme:
	$(PYTHON) -m src.report --config $(QLORA_CONFIG) --compare $(CONFIG) --update-readme

readme-lora:
	$(PYTHON) -m src.report --config $(CONFIG) --update-readme
```

### Understanding it

- **`help` comes first** on purpose. Because Make runs the first target by default, plain `make` prints this list rather than launching something expensive. A beginner typing `make` to see what happens gets a menu, not a training run.
- **`CONFIG ?=`** can be overridden. `make smoke CONFIG=configs/qlora_qwen15b.yaml` runs a QLoRA smoke test, with no edits to any file.
- **`PYTHON ?= python`** uses whichever `python` is first on your PATH. In an active venv, that's the venv's Python. This is why a Makefile command can fail with a missing module if you forgot `source .venv/bin/activate`.
- **`$(PYTHON) -m pytest`** runs the tests. The rest of its settings are in `pyproject.toml`, from Chapter 5.

### Check it

```bash
diff Makefile answer-key/Makefile
```

If `diff` reports a difference on nearly every recipe line, your editor probably turned the tabs into spaces. To see what's really in your file:

```bash
cat -A Makefile | head -n 9
```

`cat -A` shows invisible characters. A Tab shows as `^I`, and the end of a line shows as `$`. So you want lines starting with `^I@echo`.

### Try it: use it for real

Print the menu:

```bash
make
```

Run the tests:

```bash
make test
```

Everything should pass. The last test file, `tests/test_notebooks.py`, arrives in the next chapter.

Now use the dry run to see what the other commands would do, safely:

```bash
make -n smoke
make -n lora
make -n qlora
make -n clean-smoke
make -n smoke CONFIG=configs/qlora_qwen15b.yaml
```

Compare with the `SMOKE` and `QLoRA` plans from your lab. They're all the same commands, with short names.

Finally, one that runs for real and needs no GPU. Set your token first (`read -s HF_TOKEN`, then `export HF_TOKEN`, from Chapter 13):

```bash
make readme-lora
git diff README.md
```

It gets your LoRA results from the Hub and refreshes the README. If nothing changed since Chapter 36, then `git diff` prints nothing, which is exactly what idempotent means.

Don't run `make smoke`, `make lora` or `make qlora` on your laptop. They need a GPU, so the preflight step would stop them. On Colab, you can run them in a cell, like `!make smoke`.

Commit:

```bash
git add Makefile
git commit -m "Add a Makefile with named commands"
git push
```

## You're done when

- [ ] `diff` is silent for `src/pipeline.py` and `Makefile`.
- [ ] You can explain why `build_plan` returns data rather than running things.
- [ ] You can explain why each step runs in its own process.
- [ ] You can explain why smoke runs never retry.
- [ ] You've seen the fairness test catch a mismatched learning rate.
- [ ] You can write a small Makefile from memory, and you've met `missing separator`.
- [ ] You can explain what `.PHONY` is for, and what `make -n` does.
- [ ] `make test` passes.

Next: [Chapter 38: Building the notebooks](38-notebooks.md)
