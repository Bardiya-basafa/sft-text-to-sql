# Chapter 38: Building the notebooks

**Runs on:** Laptop, then Colab with a T4.

In Chapter 33, you started a Colab session by typing cells by hand: clone, install, secrets, check. That's fine for learning, but tiresome when you have to do it after every disconnect.

The project's notebooks do all of that for you. You open one, choose **Run all**, and walk away.

**Think of it like this:** all the real machinery is in `src/`. A notebook is just a remote control for it. It has big, labelled buttons and no engine of its own.

That's a deliberate design choice:

- The code in `src/` has tests. Code pasted into notebook cells usually doesn't.
- `src/` shows up cleanly in `git diff`. Notebooks, as you're about to see, don't.
- Notebooks can't import each other, so any logic you put in one tends to get copied into all the others.

So the rule is: **a notebook has settings and calls. All the logic is in `src/`.**

There's one consequence you need to remember. **Notebooks download your code from GitHub.** If you change something on your laptop and don't push it, Colab runs the old version.

## What a notebook file really is

You've used notebooks since Chapter 16, but you've never looked inside one. A `.ipynb` file is just a JSON text file.

### Build it: get the files

There are six notebooks, and a Kaggle version of each in `notebooks/kaggle/`. Typing JSON by hand would teach you nothing except patience, so this is one of the times you copy:

```bash
mkdir -p notebooks
cp -r answer-key/notebooks/. notebooks/
```

They still point at the original project's GitHub repo. Change that to yours:

```bash
sed -i 's#Bardiya-basafa/sft-text-to-sql#YOUR-USERNAME/text-to-sql-rebuild#gI' notebooks/*.ipynb notebooks/kaggle/*.ipynb
```

Replace `YOUR-USERNAME` with your GitHub name. Then check it worked:

```bash
grep -h "REPO_URL =" notebooks/*.ipynb notebooks/kaggle/*.ipynb
```

The `I` in `#gI` makes the match ignore capital letters. You should see twelve lines, each with your name:

```text
"REPO_URL = 'https://github.com/YOUR-USERNAME/text-to-sql-rebuild.git'\n",
```

That `sed` also fixed the **Open In Colab** or **Open in Kaggle** link at the top of each notebook, because the link contains the same text.

### Try it: look inside

Open `notebooks/03_train_lora.ipynb` in VS Code's text view, or run `less notebooks/03_train_lora.ipynb` (press `q` to leave). You'll see plain JSON.

Now let Python read it. Make `labs/lab_notebook.py`:

```python
import json
from pathlib import Path

notebook = json.loads(Path("notebooks/03_train_lora.ipynb").read_text(encoding="utf-8"))

print("Top-level keys:", list(notebook))
print("Format version:", notebook["nbformat"])
print("Metadata:", json.dumps(notebook["metadata"], indent=2))
print()

for number, cell in enumerate(notebook["cells"]):
    text = "".join(cell["source"])
    first_line = text.splitlines()[0]
    print(f"Cell {number}: {cell['cell_type']:8} {len(text):5} characters | {first_line}")
    if cell["cell_type"] == "code":
        print(f"        outputs: {cell['outputs']}, execution_count: {cell['execution_count']}")
```

Run it with `python -m labs.lab_notebook`. Expected, with the character counts left out here:

```text
Top-level keys: ['cells', 'metadata', 'nbformat', 'nbformat_minor']
Format version: 4
Metadata: {
  "accelerator": "GPU",
  "colab": {
    "gpuType": "T4",
    "provenance": []
  },
  "kernelspec": {
    "display_name": "Python 3",
    "name": "python3"
  },
  "language_info": {
    "name": "python"
  }
}

Cell 0: markdown ... | # Step 3: Train LoRA
Cell 1: code     ... | # Settings
        outputs: [], execution_count: None
Cell 2: code     ... | # Restores the data from the Hub, or builds it if step 2 has not run
        outputs: [], execution_count: None
Cell 3: code     ... | # Live training charts. They fill in once training starts; use the refresh button to update
        outputs: [], execution_count: None
Cell 4: code     ... | # Training. Stops early if labels, the chat template or adapter weights fail their checks
        outputs: [], execution_count: None
Cell 5: code     ... | # Training and validation loss for the whole run, including any part before a disconnect
        outputs: [], execution_count: None
```

Here's what those fields mean:

| Field | Meaning |
|---|---|
| `cells` | The list of cells, in order |
| `cell_type` | `markdown` for text, `code` for Python |
| `source` | The cell's text, stored as a list of lines |
| `outputs` | Whatever the cell printed last time it ran. Here it's empty. |
| `execution_count` | The number you see in `[3]` beside a cell. `None` means it hasn't run. |
| `metadata.accelerator`, `metadata.colab.gpuType` | **These ask Colab for a T4** when you open the notebook. It saves you a step. |
| `kernelspec` | Which language runs this notebook |
| `nbformat` | The version of the file format |

### Why the outputs are empty

When you run a notebook and save it, its printed output and charts are stored **inside the file**. There are three good reasons to keep that out of your repo:

1. **Safety.** Output can include private details, like your username, file paths, or a token that something printed. Once pushed to a public repo, assume someone has seen it.
2. **Noise.** A single run can change thousands of lines in `git diff`, and hide the two lines you really changed.
3. **Size.** Charts are stored as huge blocks of text.

A test checks this, as you'll see shortly.

**If you ever edit a notebook in Colab and want to save it back:** choose **Edit > Clear all outputs** first. Then **File > Download > Download .ipynb**, put the file in your `notebooks/` folder, and commit it.

## The bootstrap cell, line by line

Every notebook's first code cell does the same setup. It's the most important code in this chapter. Here it is from `03_train_lora.ipynb`:

```python
# Settings
REPO_URL = 'https://github.com/YOUR-USERNAME/text-to-sql-rebuild.git'
CONFIG = 'configs/lora_qwen05b.yaml'
SMOKE = False      # True: 4 training steps that write only to *-smoke repos
USE_HF = True      # Uses the HF_TOKEN secret, or browser sign-in without one. False: no account, nothing published
USE_DRIVE = False  # True: also keep artifacts on Google Drive
```

**Settings come first,** in capital letters, so they're easy to find and change. These five lines are the whole interface. You should never need to edit below them.

```python
# Bootstrap: clone the repo, install pinned packages, sign in, check the GPU
import os, subprocess, sys
from pathlib import Path

work_root = next(p for p in (Path('/kaggle/working'), Path('/content'), Path.cwd()) if p.exists())
```

**`work_root` finds a place to work.** Kaggle's working folder is `/kaggle/working`, and Colab's is `/content`. The `next(...)` returns the first one that exists, and falls back to the current folder. So the same cell works on Kaggle, Colab or your laptop.

`next(p for p in ... if ...)` is a compact way to say "give me the first item that passes this test".

```python
repo = work_root / 'sft-text-to-sql'
if (repo / '.git').exists():
    subprocess.run(['git', '-C', str(repo), 'pull', '--ff-only'], check=True)
else:
    subprocess.run(['git', 'clone', '--depth', '1', REPO_URL, str(repo)], check=True)
```

**Clone it the first time, and update it every time after.**

| Piece | Meaning |
|---|---|
| `work_root / 'sft-text-to-sql'` | Where the code goes on that machine. This is only a local folder name, so it doesn't matter that it doesn't match your repo's name. |
| `(repo / '.git').exists()` | Has it been cloned already? |
| `git -C <folder>` | Run git as if you were in that folder |
| `pull --ff-only` | Download new commits, but only if it's a simple move forward. If your history and GitHub's have split apart, it stops with an error instead of creating a surprise merge. |
| `clone --depth 1` | Download only the latest version, not the full history. It's faster. |
| `check=True` | If git fails, raise an error. Without this, the notebook would carry on with old code or none. |

The `pull` is what gives you the fix-and-rerun routine: change code on your laptop, `git push`, then **Run all** in Colab. Your fix arrives by itself.

```python
os.chdir(repo)
sys.path.insert(0, str(repo))
```

**Move into the project, and tell Python to look for imports there.** The first line is like `cd`. The second is what lets the next line find `src`.

```python
from src.runtime import configure_process_env, load_secrets, mount_drive_artifacts, run, run_module
```

**This line comes before the install.** Look at it carefully, because it explains something from Chapter 20.

The pinned packages aren't installed yet at this point. If `runtime.py` imported `torch` or `huggingface_hub` at the top, this line might crash, or might load the wrong version. That's why `runtime.py` uses only the standard library at import time, with heavy imports inside functions.

```python
configure_process_env()
if USE_DRIVE:
    mount_drive_artifacts()
```

- **`configure_process_env`** sets environment variables, like `CUDA_VISIBLE_DEVICES=0`, before anything has imported `torch`.
- **`mount_drive_artifacts`** optionally keeps a copy on Google Drive.

```python
run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])
load_secrets(use_hub=USE_HF)
FLAGS = ['--config', CONFIG] + (['--smoke'] if SMOKE else [])
run_module('src.runtime', '--preflight', *FLAGS)
```

- **`sys.executable`** is the exact Python running this notebook, so the packages go to the right place.
- **`load_secrets`** connects to Hugging Face, with your `HF_TOKEN` secret, or a browser sign-in if there isn't one. It has to run here, inside the notebook, because Colab's secret-reading function only works in the notebook's own process. The subprocesses that run later inherit the result.
- **`FLAGS`** holds the arguments that every step shares.
- **Preflight** checks the pins, the GPU and your token, so problems show up now and not an hour from now.

### Why there's no "restart the kernel" step

You might see this message elsewhere: after a `pip install`, a notebook tells you to restart, because Python already loaded the old version. That's a classic Colab annoyance.

These notebooks avoid it. All the real work happens in **new processes**, through `run_module`. Each new process starts fresh and sees the newly installed packages.

There's one exception to know about. If you change `src/runtime.py` itself and push, the notebook's process still holds the old copy, since it imported that file earlier. In that one case, choose **Runtime > Restart session** before **Run all**.

### Why there are no `!` commands

In Chapter 33, you used lines like `!pip install`. Those aren't Python. They're a notebook feature. These notebooks use only plain Python, for one reason: **you can test plain Python on your laptop**, without running a notebook at all. You'll see how next.

## The six notebooks

Every notebook starts with the bootstrap. Here's what comes after it:

| Notebook | `SMOKE` default | Cells after the bootstrap |
|---|---|---|
| `00_run_all` | **`True`** | Runs tests; opens TensorBoard; runs the whole pipeline; optionally the QLoRA run; shows the loss curve |
| `01_baseline_eval` | `False` | Runs tests; evaluates the base model; prints 5 examples |
| `02_data_prep` | `False` | Builds the data; shows the chart and one record |
| `03_train_lora` | `False` | Restores the data; opens TensorBoard; trains; shows the loss curve |
| `04_final_eval_and_ship` | `False` | Merges; evaluates; reports; pushes the model; deploys the Space |
| `05_qlora_bonus` | `False` | Baseline for 1.5B; opens TensorBoard; trains; shows the loss curve; evaluates; compares; pushes the adapter |

**The Kaggle versions** in `notebooks/kaggle/` run the same steps. They differ in three ways: they work only in `/kaggle/working`, their metadata asks Kaggle for a T4 and internet, and they skip the live TensorBoard cell, because Kaggle doesn't reliably show it. The loss curve image after training works on both.

Read each one now, in VS Code or by adding its name to your lab. Pay attention to these details:

- **`00_run_all` defaults to `SMOKE = True`.** If someone opens it and clicks **Run all** without reading anything, the worst that happens is a few minutes of test runs that write to private repos. A notebook's default should be the safe choice.
- **`00_run_all` has a `RUN_QLORA` setting,** which is `False` by default, because it adds hours.
- **`04` warns you in its first cell** that it publishes publicly. It has a `DEPLOY_SPACE` setting, and it also refuses to deploy during a smoke run.
- **`01` and `02` run a small cell in the notebook itself,** to display results. Those imports are light, because `src.data` keeps its heavy imports inside functions.
- **`05` says to run steps 1-4 first,** so there's a LoRA result to compare against.

**So why have both `00` and `01` to `05`?**

| Use | When |
|---|---|
| `00_run_all` | You trust the code and want it all done. Good for a long run. |
| `01` to `05` | You want to see one step, or redo one step |

Both call the same code, so they can't drift apart in how they work.

## Build it: the tests

```bash
cp answer-key/tests/test_notebooks.py tests/test_notebooks.py
python -m pytest tests/test_notebooks.py
```

There should be 79 passing tests: 5 tests on each of the 12 notebooks, 1 more on each Colab notebook, 2 more on each Kaggle one, and 1 that checks they all exist.

Read the file. There are some new tricks in it:

```python
@pytest.mark.parametrize("path", COLAB + KAGGLE, ids=notebook_id)
class TestNotebook:
```

Putting `parametrize` on a **class** runs every test in the class once for each notebook. `ids=` takes a small function that gives each run a readable name, like `test_code_cells_compile[03_train_lora.ipynb]`, instead of a long path.

```python
compile(source, str(path), "exec")
```

`compile` is built into Python. It checks that some code is valid and prepares it to run, but **doesn't run it**. So this test finds typos in the notebook code without a GPU, or even the packages.

This is why the notebooks have no `!` lines. `compile("!pip install x", ...)` would fail with a `SyntaxError`.

Here's what each test catches:

| Test | What it catches |
|---|---|
| `test_all_expected_notebooks_exist` | A renamed or deleted notebook |
| `test_requests_a_t4_on_colab` | Someone saved a notebook from a CPU session, so it stops asking for a T4 |
| `test_requests_a_t4_and_internet` | The same, for Kaggle, where internet is also off unless you ask |
| `test_runs_the_same_steps_as_colab` | A step changed in one version and forgotten in the other |
| `test_uses_notebook_format_4` | A file saved in a different notebook format |
| `test_code_cells_compile` | A typo that you'd otherwise find only after Colab had started |
| `test_first_code_cell_bootstraps_the_session` | A notebook that's missing part of the setup, so it fails later in a confusing way |
| `test_code_cells_have_no_outputs` | Saved output, with all the problems from earlier |
| `test_uses_a_config_that_exists` | A typo in a config path, or a renamed config |

The last test reads the code as text:

```python
for line in code_cells(path)[0].splitlines():
    if line.startswith("CONFIG ="):
        relative = line.split("=", 1)[1].split("#")[0].strip().strip("'\"")
        assert (ROOT / relative).exists(), relative
```

For `CONFIG = 'configs/x.yaml'  # a comment`, the steps are:

| Step | Result |
|---|---|
| `split("=", 1)[1]` | ` 'configs/x.yaml'  # a comment` |
| `.split("#")[0]` | ` 'configs/x.yaml'  ` |
| `.strip()` | `'configs/x.yaml'` |
| `.strip("'\"")` | `configs/x.yaml` |

### Commit first

Commit your work, so that you have something clean to come back to:

```bash
git add notebooks tests/test_notebooks.py
git commit -m "Add the notebooks and their tests"
```

### Break it

Each of these is undone with `git restore`, from Chapter 6.

**Break it: a typo in a path.**

```bash
sed -i 's#configs/lora_qwen05b.yaml#configs/nope.yaml#' notebooks/03_train_lora.ipynb
python -m pytest tests/test_notebooks.py
```

One test fails, `test_uses_a_config_that_exists[03_train_lora.ipynb]`, and it tells you the missing path. Without the test, you'd find this in Colab.

```bash
git restore notebooks/03_train_lora.ipynb
```

**Break it: a typo in code.** This removes a closing bracket:

```bash
sed -i "s/run_module('src.train', \*FLAGS)/run_module('src.train', *FLAGS/" notebooks/03_train_lora.ipynb
python -m pytest tests/test_notebooks.py
```

`test_code_cells_compile` fails with a `SyntaxError`. Notice that the JSON file itself is still valid. Only the Python inside it broke.

```bash
git restore notebooks/03_train_lora.ipynb
```

**Break it: save an output.** This pretends you ran the notebook and saved it. Make `labs/lab_dirty_notebook.py`:

```python
import json
from pathlib import Path

path = Path("notebooks/03_train_lora.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))
notebook["cells"][1]["outputs"] = [
    {"output_type": "stream", "name": "stdout", "text": ["Secrets loaded\n"]}
]
path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
```

```bash
python -m labs.lab_dirty_notebook
git diff --stat
python -m pytest tests/test_notebooks.py
git restore notebooks/03_train_lora.ipynb
```

`test_code_cells_have_no_outputs` fails. It's good to catch this now, before a token ends up in your public repo.

### Run the whole test suite

This is now the complete set of tests in the project:

```bash
make test
```

Everything should pass. Push it, since Colab can only see what's on GitHub:

```bash
git push
```

## Run it: `00_run_all`

Everything you built now runs together for the first time, from a single notebook.

**1. Open it.** Colab can open a notebook directly from a public GitHub repo. Your README has the link, or you can use this address with your username in it:

```text
https://colab.research.google.com/github/YOUR-USERNAME/text-to-sql-rebuild/blob/main/notebooks/00_run_all.ipynb
```

**2. Check the T4.** Choose **Runtime > Change runtime type**. It should already say T4, because of the metadata you read earlier.

**3. Turn on your secrets.** Open the key icon in the left sidebar. `HF_TOKEN` should be listed, since secrets belong to your Google account. Turn on **Notebook access** for it, because this is a new notebook.

**4. Check the settings.** The first code cell should say `SMOKE = True` and `RUN_QLORA = False`. Check that `REPO_URL` has your name.

**5. Choose Runtime > Run all.**

Colab shows a warning that the notebook wasn't written by Google. You've read every line of this one, so you can choose **Run anyway**. It's a good warning, though: **Run all** on a stranger's notebook runs their code with access to whatever you've given it. Read a notebook before you grant it your secrets.

### What you should see

**Cell 1:** the clone, the install, `Secrets loaded: HF_TOKEN`, then the preflight ending in `Preflight passed.`

**Cell 2:** your test suite, running on Colab's machine, ending in a passing line.

**Cell 3:** TensorBoard, empty until training starts.

**Cell 4:** the pipeline, with these titles in order:

```text
Clearing earlier smoke state (only paths and repos named *-smoke*).

=== preflight ===
=== data ===
=== baseline ===
=== train ===
=== merge ===
=== eval ===
=== report ===
=== ship ===

=== space: not applicable to this config, skipping ===

Pipeline finished: qwen2.5-0.5b-lora-text-to-sql-smoke
```

Inside `=== train ===`, you'll see the disaster test. First `Stopped on request at step 2.`, and then `Resuming from .../hub_resume/last-checkpoint (step 2)`.

**Cell 5:** `RUN_QLORA is off, skipping.`

**Cell 6:** the loss curve.

### The `SEND THIS BACK` block

The report step prints a summary between these two lines:

```text
===== SEND THIS BACK =====
...
===== END =====
```

It has all you need to describe a run: GPU, package versions, training time and step, the step it resumed from, VRAM peaks, example counts, and the results table. It's all in one place because it's what you'd copy into a message when asking for help.

**A smoke run's accuracy means nothing.** It's 8 test questions on a model that trained for 4 steps. The purpose was to prove that every step runs, not to measure quality.

Check the line that says `resumed from step 2`. That's the proof you wanted.

### Run it a second time

Choose **Runtime > Run all** again, on the same session. This time:

- `git pull --ff-only` runs rather than `git clone`.
- The smoke state gets cleared at the start, so the same test really does run again from zero, and it doesn't just say "finished".

Then disconnect the runtime, so you don't use up your GPU quota.

### If something fails

**Run all** stops at the first error, by design. Look for `RuntimeError: Command failed with exit code`, and read the section below `--- last output ---`. Compare with the table in Chapter 33. Fix what you can, `git push`, and **Run all** again. You'll get a full error handbook in Chapter 41.

## You're done when

- [ ] You've looked inside a `.ipynb` file, and can name its main fields.
- [ ] You can explain why outputs are kept out of the repo.
- [ ] You can explain why notebooks hold settings and calls, and no logic.
- [ ] You can explain each part of the bootstrap cell, and why `runtime.py` must import before the install.
- [ ] You can explain why no kernel restart is needed.
- [ ] You've seen `test_notebooks.py` catch a bad path, a typo and a saved output.
- [ ] `00_run_all` ran to the end in smoke mode, with `resumed from step 2`.

Next: [Chapter 39: GitHub Actions and the publish script](39-ci-and-publish.md)
