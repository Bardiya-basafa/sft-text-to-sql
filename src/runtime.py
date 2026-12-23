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
REPORTED_PACKAGES = (
    "torch", "transformers", "trl", "peft", "datasets", "accelerate",
    "bitsandbytes", "tensorboard", "gradio", "huggingface_hub",
)  # fmt: skip

# Tells subprocesses that a browser login is saved on this machine.
HUB_LOGIN_VAR = "SFT_HUB_LOGIN"

# Set only in a Kaggle notebook kernel that turned USE_DRIVE on.
_drive_mirror = None


def configure_process_env() -> None:
    """Call before importing torch. Pins one GPU, since Kaggle's T4 x2 would trigger DataParallel."""
    defaults = {
        "CUDA_VISIBLE_DEVICES": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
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


def _sign_in_to_hub() -> None:
    """Sign in through the browser. The login is saved on this machine and renews itself."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch":
        raise RuntimeError(
            "Save & Run All has nobody to approve a browser sign-in. Add the secret HF_TOKEN "
            "(Add-ons > Secrets, ticked for this notebook, write access: "
            "https://huggingface.co/settings/tokens), or set USE_HF = False."
        )
    print("No HF_TOKEN secret found, so sign in with your browser.")
    # A new process, because this kernel may have loaded an older huggingface_hub.
    run([sys.executable, "-c", "from huggingface_hub import login; login()"])
    os.environ[HUB_LOGIN_VAR] = "1"


def load_secrets(*, use_hub: bool = True) -> None:
    """Connect to the Hub so `run_module` subprocesses can use it. Run after installing packages.

    Uses the HF_TOKEN secret if there is one, otherwise a browser sign-in. Colab's userdata
    API only works inside the notebook kernel, so this must run there.
    With use_hub=False nothing is saved to or published on the Hub, and no account is needed.
    """
    os.environ.pop(HUB_LOGIN_VAR, None)
    if not use_hub:
        os.environ.pop("HF_TOKEN", None)
        # Ignore any login saved on this machine, so downloads are anonymous.
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        print("Running without Hugging Face: only USE_DRIVE can save progress off this machine.")
        return
    os.environ.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
    if not os.environ.get("HF_TOKEN"):
        value = _read_platform_secret("HF_TOKEN")
        if not value:
            _sign_in_to_hub()
            print("Signed in to Hugging Face.")
            return
        os.environ["HF_TOKEN"] = value
    print("Secrets loaded: HF_TOKEN")


def mount_drive_artifacts(subdir: str = "sft-text-to-sql/artifacts") -> None:
    """Keep artifacts and checkpoints in the same Google Drive folder on Colab and Kaggle.

    Colab mounts Drive. Kaggle cannot, so src.drive restores the folder and mirrors it back.
    """
    global _drive_mirror
    platform = detect_platform()
    if platform == "colab":
        from google.colab import drive

        drive.mount("/content/drive")
        path = Path("/content/drive/MyDrive") / subdir
        path.mkdir(parents=True, exist_ok=True)
        os.environ["SFT_ARTIFACTS"] = str(path)
        print(f"Artifacts directory: {path}")
    elif platform == "kaggle":
        if _drive_mirror is None:
            from src.drive import DRIVE_SECRET, connect_drive

            secret = os.environ.get(DRIVE_SECRET) or _read_platform_secret(DRIVE_SECRET)
            _drive_mirror = connect_drive(secret, artifacts_dir(), subdir)
        print(f"Artifacts directory: {artifacts_dir()} (mirrored to MyDrive/{subdir})")
    else:
        print("USE_DRIVE only applies on Colab and Kaggle; using local storage plus the Hub.")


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
    try:
        run([sys.executable, "-m", module, *args])
    finally:
        if _drive_mirror is not None:
            _drive_mirror.push()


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


def _remove_torchao() -> None:
    """Colab ships an old torchao, and PEFT refuses to add LoRA layers next to it. We never use it."""
    if detect_platform() == "local":
        return
    try:
        version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return
    print(f"Removing the preinstalled torchao {version}: unused here, and it can break PEFT.")
    run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])


def preflight(config_path: str | None, *, smoke: bool = False) -> None:
    """Check everything that would otherwise fail deep inside a long run."""
    configure_process_env()
    _remove_torchao()
    _check_pins()
    print("Packages:", package_versions())

    gpu = require_gpu()
    print("GPU:", gpu)

    from src.hub import hf_username, hub_enabled

    if hub_enabled():
        from huggingface_hub import HfApi

        info = HfApi().whoami()
        role = ((info.get("auth") or {}).get("accessToken") or {}).get("role")
        if role == "read":
            raise RuntimeError("HF_TOKEN is read-only; create one with write access.")
        print(f"Hugging Face namespace: {hf_username()} (token role: {role})")
    else:
        print("Not signed in to Hugging Face: nothing will be saved to or published on the Hub.")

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
