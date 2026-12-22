# Chapter 5: Virtual environments and packages

**Runs on:** your laptop.

Today you create your project folder and write its first real files.

## The problem

*Packages* are code other people wrote, which you install and use. PyTorch, Transformers and pytest
are all packages.

Say project A needs version 4 of a package, and project B needs version 5. A computer with one shared
set of packages can't satisfy both.

**Think of it like this:** each project gets its own lunchbox. Whatever you put in one lunchbox
doesn't touch the others, and if one gets messy you throw it away and pack a new one.

That lunchbox is a **virtual environment**, usually called a *venv*. It's a folder containing a
private copy of Python's package area.

## Create your project

**Build it.**

```bash
bash
mkdir ~/text-to-sql-rebuild
cd ~/text-to-sql-rebuild
python3 -m venv .venv
ls -a
```

You now have a hidden folder, `.venv`. Next you *activate* it:

```bash
source .venv/bin/activate
```

Your prompt now begins with `(.venv)`. While it's active, `python` and `pip` mean the versions
inside the lunchbox.

```bash
which python
python --version
```

`which` tells you which program would run. It should print a path inside `text-to-sql-rebuild/.venv`.

**You must activate the venv every time you open a new terminal.** So from now on, your opening
routine is these three lines:

```bash
bash
cd ~/text-to-sql-rebuild
source .venv/bin/activate
```

If you ever skip `bash` and stay in fish, the command is `source .venv/bin/activate.fish`.

To leave the venv, type `deactivate`.

### If your Python is too old

You need 3.11 or newer. If `python3 --version` shows something older, a tool called `uv` can fetch a
newer Python for you without touching your system:

```bash
uv --version
uv venv --python 3.13 --seed .venv
```

If `uv` isn't installed, see <https://docs.astral.sh/uv/getting-started/installation/>. The `--seed`
flag puts `pip` inside the new venv, which the rest of this tutorial expects.

## pip: the package installer

`pip` downloads packages from a public library called PyPI (the Python Package Index) and installs
them into the active venv.

**Try it.**

```bash
pip --version
pip list
pip install pytest==9.2.0 PyYAML==6.0.3
pip list
pip show pytest
python -c "import yaml; print(yaml.__version__)"
```

Notes:

- `==9.2.0` asks for that exact version. This is called *pinning*.
- The name you install isn't always the name you import. You install `PyYAML` and import `yaml`.
- `pip list` shows extra packages you didn't ask for. Those are *dependencies*: packages that your
  packages need. pip works those out automatically.

**Break it.** Ask for a version that doesn't exist, and read the reply.

```bash
pip install pytest==0.0.0
```

## Why pin versions?

Software changes. If your code says `pip install transformers`, you get whatever is newest today.
Six months from now, that could be a version where your code breaks. If you write
`transformers==5.22.1`, anyone can get the same versions, on any day.

Version numbers usually have three parts, `MAJOR.MINOR.PATCH`. A major bump, say from 4 to 5, usually
breaks things. A patch bump is usually just bug fixes.

## requirements.txt: the shopping list

**Build it.** In your project folder, create a file called `requirements.txt` with exactly this
content. Use your editor.

```text
# Target runtime: free Colab / Kaggle T4 image (Python 3.13, torch 2.11.0+cu130).
# torch is deliberately not pinned: the notebooks use the CUDA build that ships
# with the image, because reinstalling it costs minutes and gigabytes.
# tensorboard is not pinned either, so it keeps matching the image's TensorFlow.
transformers==5.22.1
trl==1.17.1
peft==0.21.2
datasets==5.1.0
accelerate==1.15.0
bitsandbytes==0.50.2
tensorboard
gradio==6.31.0
huggingface_hub==2.4.0
PyYAML==6.0.3
matplotlib==3.10.0
pytest==9.2.0
```

Each line is one package. `pip install -r requirements.txt` installs them all. **Don't run that
yet.** Chapter 13 does, in a way that avoids a huge GPU download you don't need on a laptop.

Why isn't `torch` in the list? Colab already comes with a GPU build of PyTorch, and it's very large.
Reinstalling would waste minutes and gigabytes. Pinning the rest and using Colab's own `torch` is the
deliberate trade-off.

## The other starter files

**Build it.**

### `.gitignore`

This lists files Git should never save. You'll meet Git in the next chapter.

```text
artifacts/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.venv/
venv/
.env
.DS_Store
```

| Line | Why it's ignored |
|---|---|
| `artifacts/` | Generated data and models, which are large and can be rebuilt |
| `__pycache__/`, `*.py[cod]` | Compiled Python, which Python regenerates by itself |
| `.pytest_cache/` | pytest's scratch files |
| `.ipynb_checkpoints/` | Notebook auto-saves |
| `.venv/`, `venv/` | Your lunchbox: gigabytes, and specific to your computer |
| `.env` | A common name for a file of secrets. Never save secrets. |
| `.DS_Store` | Junk files from macOS |

### `pyproject.toml`

Tools read their settings from this file. Ours only configures pytest.

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
addopts = "-q"
```

- `pythonpath = ["."]` lets tests do `from src.sql_eval import ...`, by searching from the project
  folder.
- `testpaths = ["tests"]` says where the tests live.
- `addopts = "-q"` always adds the "quieter output" flag.

### `src/__init__.py`

The presence of this file makes `src` a proper Python package.

```bash
mkdir -p src tests configs labs
touch src/__init__.py
```

`touch` creates an empty file. The original has a one-line description in it. It doesn't matter.

`labs/` is your scratch folder, for experiments. It won't be part of the final project.

## Connect the answer key

You will constantly compare your files against the finished project. A *symbolic link* (symlink) is a
shortcut to another location, so let's make a short name for it.

**Build it.**

```bash
ln -s ~/Claude/projects/sft-text-to-sql answer-key
ls answer-key
```

You should see the finished project's files. Now compare your work:

```bash
diff requirements.txt answer-key/requirements.txt
diff .gitignore answer-key/.gitignore
diff pyproject.toml answer-key/pyproject.toml
```

`diff` prints nothing when two files are identical. If it prints lines, `<` is your file and `>` is
the answer key. This is your main check for the whole tutorial.

## Check it

```bash
ls -a
```

You should see `.gitignore .venv answer-key configs labs pyproject.toml requirements.txt src tests`.

**Break it.** See a venv doing its job. Deactivate, and try to import yaml.

```bash
deactivate
python3 -c "import yaml; print('found it')"
source .venv/bin/activate
python -c "import yaml; print('found it')"
```

Your system Python may or may not have yaml. If it fails with `ModuleNotFoundError`, you've seen
exactly what the venv protects you from. The second command must succeed.

## You're done when

- [ ] You can create a venv and activate it from memory.
- [ ] You can explain why versions are pinned.
- [ ] You can explain why `torch` isn't in `requirements.txt`.
- [ ] `diff` shows no differences for your three starter files.

Next: [Chapter 6: Git and GitHub](06-git-and-github.md)
