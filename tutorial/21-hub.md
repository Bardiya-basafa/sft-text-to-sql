# Chapter 21: `huggingface_hub` and `hub.py`

**Runs on:** your laptop. You need `HF_TOKEN` set (Chapter 13).

Colab can erase everything at any time. So the Hugging Face Hub is your project's safe. In this chapter you learn the library, and then build the small file that keeps your work safe.

## The library

`huggingface_hub` is the Python library for talking to the Hub. Two things do most of the work:

- `HfApi()`: an object with a method for each thing you can do on the website.
- `snapshot_download()`: download many files from a repo.

**Try it.** Make `labs/lab_hub_write.py`. It creates a private repo, puts files in it, gets them back, and deletes it.

```python
import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

api = HfApi()
username = api.whoami()["name"]
repo = f"{username}/hub-playground"
print("Using repo:", repo)

# 1. Create a private dataset repo. exist_ok means no error if it's already there.
api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)

# 2. Make a local folder, and upload it.
local = Path("labs/hub_demo")
(local / "keep").mkdir(parents=True, exist_ok=True)
(local / "keep" / "a.txt").write_text("hello\n", encoding="utf-8")
(local / "skip").mkdir(exist_ok=True)
(local / "skip" / "huge.bin").write_text("pretend this is huge\n", encoding="utf-8")
(local / "other").mkdir(exist_ok=True)
(local / "other" / "b.txt").write_text("other file\n", encoding="utf-8")

api.upload_folder(
    repo_id=repo,
    repo_type="dataset",
    folder_path=str(local),
    path_in_repo="stuff",
    ignore_patterns=["skip/*"],
    commit_message="My first upload",
)
print("Uploaded. Look at https://huggingface.co/datasets/" + repo)
print("Files now:", api.list_repo_files(repo_id=repo, repo_type="dataset"))

# 3. Delete the local copy, and restore just part of it from the Hub.
shutil.rmtree(local)
snapshot_download(
    repo_id=repo,
    repo_type="dataset",
    local_dir="labs/hub_restored",
    allow_patterns=["stuff/keep/*"],
)
print("Restored:", sorted(p.as_posix() for p in Path("labs/hub_restored").rglob("*.txt")))
print(Path("labs/hub_restored/stuff/keep/a.txt").read_text(encoding="utf-8"))

# 4. Remove one folder, then the whole repo.
api.delete_folder(path_in_repo="stuff/other", repo_id=repo, repo_type="dataset")
print("After delete_folder:", api.list_repo_files(repo_id=repo, repo_type="dataset"))

input("Press Enter to delete the repo...")
api.delete_repo(repo_id=repo, repo_type="dataset", missing_ok=True)
shutil.rmtree("labs/hub_restored")
print("All clean.")
```

Run it:

```bash
python -m labs.lab_hub_write
```

When it pauses, open the link in a browser, and look at your repo. Click into a file, and look at the commit history. Only you can see this repo, because it's private. Then press Enter.

What each call does:

| Call | What it does |
|---|---|
| `whoami()` | Asks who owns this token |
| `create_repo` | Makes a repo. `repo_type` is `model` by default, or `dataset`, or `space`. |
| `upload_folder` | Uploads a folder as one commit. `path_in_repo` is where it goes. `ignore_patterns` skips files. |
| `list_repo_files` | Lists what's there |
| `snapshot_download` | Downloads files. `allow_patterns` limits what's fetched. `local_dir` sets where they land. |
| `delete_folder`, `delete_repo` | Remove things |

A pattern like `stuff/keep/*` is called a *glob*. `*` means "anything".

Why a *dataset* repo for storing progress? A Hub repo is just files with history, and the type mostly decides how the page looks. Your splits, predictions and metrics are data, so it's a sensible home.

## The design

Here's the plan for `hub.py`:

```text
Your Hub account
 |
 +-- sft-text-to-sql-artifacts   (private dataset repo: the safe)
 |     +-- data/                 splits and length stats
 |     +-- evals/<run>__base/    predictions and metrics
 |     +-- runs/<run>/           best adapter, run state
 |     +-- results/              tables
 |
 +-- <run_name>-checkpoints      (private model repo: for the Trainer's checkpoints)
```

On your machine or on Colab, those folders appear under `artifacts/`. The two sides mirror each other:

- **`restore_artifacts`** at the start of each step: copy Hub to local.
- **`sync_artifacts`** when something's finished: copy local to Hub.

A step doesn't care whether it's the first run or a rerun after a disaster. It restores whatever exists, and then does only what's missing.

## Build it: `src/hub.py`

```python
"""Hub namespace resolution and durable artifact storage.

Sessions on free GPUs can vanish, so local artifacts are mirrored to a private dataset
repo and restored at the start of every step. The namespace always comes from the token
via whoami: Hub repo ids need a username, and an email address is not a valid namespace.
"""

from __future__ import annotations

import os
import re
import shutil

from src.config import ProjectConfig
from src.runtime import HUB_LOGIN_VAR, artifacts_dir

ARTIFACTS_REPO_NAME = "sft-text-to-sql-artifacts"
RUN_SYNC_IGNORE = ["checkpoints/*", "hub_resume/*", "merged/*", "release/*"]
_USERNAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def hub_enabled() -> bool:
    return bool(os.environ.get("HF_TOKEN") or os.environ.get(HUB_LOGIN_VAR))
```

- **`RUN_SYNC_IGNORE`** lists big folders that shouldn't go in the safe. Checkpoints go to their own repo, and the merged model gets its own published repo.
- **`hub_enabled`**: with no token, the Hub features quietly switch off. Everything still works locally. That's how you can try it on a laptop without any accounts.

```python
def hf_username() -> str:
    override = os.environ.get("HF_USERNAME", "").strip()
    if override:
        if not _USERNAME_RE.fullmatch(override):
            raise ValueError(
                f"HF_USERNAME={override!r} is not a valid Hub namespace. "
                "Unset it to use the account that owns HF_TOKEN."
            )
        return override
    from huggingface_hub import HfApi

    name = HfApi().whoami()["name"]
    os.environ["HF_USERNAME"] = name
    return name


def repo_id(name: str) -> str:
    return f"{hf_username()}/{name}"


def artifacts_repo_id() -> str:
    return repo_id(ARTIFACTS_REPO_NAME)
```

**`hf_username`** finds your username by asking the Hub who owns the token. A repo id needs a *username*, and an email address won't work. So asking the token means you never have to type it.

It saves the answer in the environment, to avoid asking again, and child processes inherit it.

The check at the top catches a mistake such as `HF_USERNAME=me@example.com`. `@` isn't in the allowed pattern, so `fullmatch` fails and you get a clear error.

```python
def restore_artifacts(*subdirs: str) -> None:
    """Pull subdirectories from the Hub. A missing repo or network failure means a fresh start."""
    if not hub_enabled():
        return
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(
            repo_id=artifacts_repo_id(),
            repo_type="dataset",
            local_dir=str(artifacts_dir()),
            allow_patterns=[f"{subdir.rstrip('/')}/*" for subdir in subdirs],
        )
    except Exception as exc:
        print(f"Nothing restored for {subdirs} ({type(exc).__name__}).")


def sync_artifacts(subdir: str, *, ignore_patterns: list[str] | None = None) -> bool:
    """Push one subdirectory to the Hub. Failures warn and never interrupt training."""
    folder = artifacts_dir() / subdir
    if not hub_enabled() or not folder.exists():
        return False
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        api.create_repo(
            repo_id=artifacts_repo_id(), repo_type="dataset", private=True, exist_ok=True
        )
        api.upload_folder(
            repo_id=artifacts_repo_id(),
            repo_type="dataset",
            folder_path=str(folder),
            path_in_repo=subdir,
            ignore_patterns=ignore_patterns,
            commit_message=f"Sync {subdir}",
        )
        return True
    except Exception as exc:
        print(f"WARNING: could not sync {subdir} to the Hub ({type(exc).__name__}: {exc}).")
        return False
```

Look at how each handles failure:

- **`restore_artifacts`**: if anything fails, such as the repo not existing yet, just carry on. A fresh start is a valid state.
- **`sync_artifacts`**: if an upload fails, *warn and continue*. A temporary network problem must never kill a training run that's 40 minutes in. It will try again at the next sync.

`*subdirs` lets you pass any number of folder names. `rstrip('/')` removes a trailing slash, if there is one.

Those imports inside the functions mean this file can be imported, and tested, without `huggingface_hub` installed. The tests rely on this: `data.py` imports `hub.py`, and CI installs only pytest and PyYAML (Chapter 39).

```python
def clean_smoke_state(cfg: ProjectConfig) -> None:
    """Remove state from earlier smoke runs, locally and on the Hub. Smoke configs only."""
    if not cfg.smoke or "smoke" not in cfg.run_name:
        raise ValueError("clean_smoke_state only runs on smoke configs.")
    root = artifacts_dir()
    subdirs = [
        cfg.data_subdir,
        cfg.run_subdir,
        cfg.eval_subdir("base"),
        cfg.eval_subdir("finetuned"),
    ]
    for subdir in subdirs:
        shutil.rmtree(root / subdir, ignore_errors=True)
    if not hub_enabled():
        return
    from huggingface_hub import HfApi

    api = HfApi()
    for subdir in subdirs:
        try:
            api.delete_folder(
                path_in_repo=subdir,
                repo_id=artifacts_repo_id(),
                repo_type="dataset",
                commit_message=f"Remove smoke state {subdir}",
            )
        except Exception:
            pass
    for name in (cfg.checkpoint_repo, cfg.ship.model_repo):
        if "smoke" not in name:
            continue
        try:
            api.delete_repo(repo_id=repo_id(name), missing_ok=True)
        except Exception as exc:
            print(
                f"WARNING: could not delete {name} ({type(exc).__name__}). A rerun may resume "
                "from its old checkpoint. Give the token delete access or delete it by hand."
            )
```

A smoke test should start from nothing, so it deletes earlier smoke state first.

Deleting is dangerous, so look at how carefully this is written. **It's the one function here that deletes real things on your account.**

- It refuses to run unless the config is a smoke config.
- It checks twice: `cfg.smoke` and `"smoke" in cfg.run_name`.
- Before deleting each repo, it checks that its name contains `smoke`.

A test in Chapter 37 (`test_every_repo_it_can_delete_is_marked_smoke`) also guards this. When code can destroy things, make it hard to point at the wrong target.

## Check it

```bash
diff src/hub.py answer-key/src/hub.py
```

**Try it.** Make `labs/lab_hub_sync.py`:

```python
import shutil

from huggingface_hub import HfApi

from src.hub import (
    artifacts_repo_id,
    hf_username,
    hub_enabled,
    repo_id,
    restore_artifacts,
    sync_artifacts,
)
from src.runtime import artifacts_dir

print("enabled:", hub_enabled())
print("username:", hf_username())
print("repo id:", repo_id("my-model"))
print("the safe:", artifacts_repo_id())

folder = artifacts_dir() / "demo"
folder.mkdir(parents=True, exist_ok=True)
(folder / "progress.txt").write_text("step 125 done\n", encoding="utf-8")
print("synced:", sync_artifacts("demo"))

shutil.rmtree(folder)
print("deleted locally. Exists?", folder.exists())

restore_artifacts("demo")
print("restored:", (folder / "progress.txt").read_text(encoding="utf-8"))

HfApi().delete_folder(path_in_repo="demo", repo_id=artifacts_repo_id(), repo_type="dataset")
shutil.rmtree(folder)
print("cleaned up")
```

Run it with `python -m labs.lab_hub_sync`. This creates your real, private `sft-text-to-sql-artifacts` repo, simulates a lost session, and recovers from it. **That's the entire durability trick, in about ten lines.**

**Try this:** run with no token, to see it switch off gracefully.

```bash
env -u HF_TOKEN python -c "
from src.hub import hub_enabled, sync_artifacts, restore_artifacts
print(hub_enabled())
print(sync_artifacts('demo'))
restore_artifacts('demo')
print('no crash')
"
```

`env -u NAME` runs a command with that variable removed. It should print `False`, `False`, and `no crash`.

**Break it.** A bad override:

```bash
HF_USERNAME=me@example.com python -c "from src.hub import hf_username; hf_username()"
```

It raises the helpful error, rather than creating a mess later on.

## Now run preflight

Everything `preflight` needs now exists. On a laptop, with no GPU:

```bash
SFT_ALLOW_CPU=1 python -m src.runtime --preflight --config configs/lora_qwen05b.yaml --smoke
```

You should see your package versions, `GPU: {'gpu_name': 'cpu', ...}`, your username and token role, the run name with `-smoke`, and finally `Preflight passed.`

If you see `Package pins not satisfied`, your install differs from `requirements.txt`. Read which package it names.

## If you already ran the answer key

The artifact repo's name is fixed. If you've **already run the answer key's real pipeline** on this Hugging Face account, your rebuild would find those results, believe the work is done, and skip it. To keep them apart in that one case, add a suffix to `run_name` and `ship.model_repo` in your YAML files, for example `-v2`. Your `diff` will then show that one change, which is fine. The shared `data/` folder is harmless, because the splits are deterministic.

If you've only ever run smoke tests, you don't need to do anything. Smoke state cleans itself up.

```bash
git add -A
git commit -m "Add Hub storage"
git push
```

## You're done when

- [ ] You can create a repo, upload a folder, download part of it, and delete it, using the API.
- [ ] You can explain why `sync_artifacts` warns rather than crashes.
- [ ] You can explain how `hf_username` works without being told your username.
- [ ] You can list the safeguards in `clean_smoke_state`.
- [ ] Your preflight passed on your laptop.
- [ ] Your repo `sft-text-to-sql-artifacts` exists on the Hub and is private.

Next: [Chapter 22: `datasets` and `data.py` part 1](22-data-splits.md)
