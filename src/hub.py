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
