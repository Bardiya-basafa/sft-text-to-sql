"""Process setup, secrets, GPU preflight and subprocess helpers.

Standard library only at import time: notebook kernels import this module before the
pinned packages are installed, so heavy imports stay inside functions.
"""

from __future__ import annotations

import argparse
import codecs
import collections
import hashlib
import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WANDB_PROJECT = "sft-text-to-sql"
REPORTED_PACKAGES = (
    "torch", "transformers", "trl", "peft", "datasets", "accelerate",
    "bitsandbytes", "wandb", "gradio", "huggingface_hub",
)  # fmt: skip


def configure_process_env() -> None:
    """Call before importing torch. Pins one GPU, since Kaggle's T4 x2 would trigger DataParallel."""
    defaults = {
        "CUDA_VISIBLE_DEVICES": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "WANDB_PROJECT": WANDB_PROJECT,
        "WANDB_WATCH": "false",
        "WANDB_LOG_MODEL": "false",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def artifacts_dir() -> Path:
    path = Path(os.environ.get("SFT_ARTIFACTS", REPO_ROOT / "artifacts"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "colab"
    return "local"


def _read_platform_secret(name: str) -> str | None:
    platform = detect_platform()
    try:
        if platform == "colab":
            from google.colab import userdata

            return userdata.get(name)
        if platform == "kaggle":
            from kaggle_secrets import UserSecretsClient

            return UserSecretsClient().get_secret(name)
    except Exception as exc:
        print(f"Could not read secret {name} from {platform}: {type(exc).__name__}")
    return None


def load_secrets(*, require_wandb: bool = True) -> None:
    """Copy secrets into the environment so `run_module` subprocesses inherit them.

    Colab's userdata API only works inside the notebook kernel, so this must run there.
    """
    for name in ("HF_TOKEN", "WANDB_API_KEY"):
        if not os.environ.get(name):
            value = _read_platform_secret(name)
            if value:
                os.environ[name] = value
    required = ["HF_TOKEN"] + (["WANDB_API_KEY"] if require_wandb else [])
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(
            f"Missing secrets: {missing}. Colab: key icon in the left sidebar, add them and "
            "grant notebook access. Kaggle: Add-ons > Secrets, add them and tick the "
            "checkbox for this notebook. HF_TOKEN needs write access: "
            "https://huggingface.co/settings/tokens"
        )
    print("Secrets loaded:", ", ".join(required))


def mount_drive_artifacts(subdir: str = "sft-text-to-sql/artifacts") -> None:
    """Colab only: keep artifacts and local checkpoints on Google Drive too."""
    if detect_platform() != "colab":
        print("USE_DRIVE only applies on Colab; using local storage plus the Hub.")
        return
    from google.colab import drive

    drive.mount("/content/drive")
    path = Path("/content/drive/MyDrive") / subdir
    path.mkdir(parents=True, exist_ok=True)
    os.environ["SFT_ARTIFACTS"] = str(path)
    print(f"Artifacts directory: {path}")


def run(command: list[str], *, tail_chars: int = 6000) -> None:
    """Stream a subprocess and raise on failure, so Run All stops at the first error."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env
    )
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    tail: collections.deque[str] = collections.deque()
    tail_size = 0
    while True:
        chunk = os.read(process.stdout.fileno(), 4096)
        if not chunk:
            break
        text = decoder.decode(chunk)
        sys.stdout.write(text)
        sys.stdout.flush()
        tail.append(text)
        tail_size += len(text)
        while tail_size > tail_chars and len(tail) > 1:
            tail_size -= len(tail.popleft())
    code = process.wait()
    if code != 0:
        raise RuntimeError(
            f"Command failed with exit code {code}: {' '.join(command)}\n"
            f"--- last output ---\n{''.join(tail)[-tail_chars:]}"
        )


def run_module(module: str, *args: str) -> None:
    run([sys.executable, "-m", module, *args])


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    versions = {}
    for name in REPORTED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    versions["python"] = sys.version.split()[0]
    return versions


def require_gpu() -> dict[str, object]:
    """Fail fast on a missing or unusable GPU. Set SFT_ALLOW_CPU=1 for local debugging."""
    import torch

    if not torch.cuda.is_available():
        if os.environ.get("SFT_ALLOW_CPU") == "1":
            return {"gpu_name": "cpu", "gpu_total_gb": 0.0}
        raise RuntimeError(
            "No GPU found. Colab: Runtime > Change runtime type > T4 GPU. "
            "Kaggle: Settings > Accelerator > GPU T4 x2, with Internet on."
        )
    name = torch.cuda.get_device_name(0)
    if "P100" in name:
        raise RuntimeError(
            "Kaggle assigned a P100, which current PyTorch does not support. "
            "Settings > Accelerator > GPU T4 x2."
        )
    torch.zeros(1, device="cuda")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return {"gpu_name": name, "gpu_total_gb": round(total_gb, 2)}


def peak_vram_gb() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {"peak_vram_allocated_gb": 0.0, "peak_vram_reserved_gb": 0.0}
    return {
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
    }


def _check_pins() -> None:
    mismatched = []
    pin_re = re.compile(r"^([A-Za-z0-9_.-]+)==(\S+)$")
    for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = pin_re.match(line.strip())
        if not match:
            continue
        name, wanted = match.groups()
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = "not installed"
        if installed != wanted:
            mismatched.append(f"{name}: wanted {wanted}, found {installed}")
    if mismatched:
        raise RuntimeError("Package pins not satisfied:\n  " + "\n  ".join(mismatched))


def preflight(config_path: str | None, *, smoke: bool = False) -> None:
    """Check everything that would otherwise fail deep inside a long run."""
    configure_process_env()
    _check_pins()
    print("Packages:", package_versions())

    gpu = require_gpu()
    print("GPU:", gpu)

    from huggingface_hub import HfApi

    from src.hub import hf_username

    info = HfApi().whoami()
    role = ((info.get("auth") or {}).get("accessToken") or {}).get("role")
    if role == "read":
        raise RuntimeError("HF_TOKEN is read-only; create one with write access.")
    print(f"Hugging Face namespace: {hf_username()} (token role: {role})")

    if os.environ.get("WANDB_API_KEY"):
        import wandb

        wandb.login(key=os.environ["WANDB_API_KEY"], relogin=True, verify=True)
        print("Weights & Biases login OK")
    else:
        print("WANDB_API_KEY not set: training will not log to Weights & Biases.")

    if config_path:
        from src.config import load_config

        cfg = load_config(config_path, smoke=smoke)
        if cfg.model.load_in_4bit:
            import bitsandbytes  # noqa: F401

            print("bitsandbytes import OK")
        print(f"Run: {cfg.run_name} | model: {cfg.model.name} | smoke: {cfg.smoke}")
    print("Preflight passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight(args.config, smoke=args.smoke)


if __name__ == "__main__":
    main()
