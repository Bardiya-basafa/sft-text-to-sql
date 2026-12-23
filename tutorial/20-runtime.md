# Chapter 20: `runtime.py`: setup, secrets and subprocesses

**Runs on:** your laptop.

This is the "getting ready" file. It answers these questions: which computer are we on? Where are the secrets? Is the GPU usable? And how do you run a step so that its failure stops everything?

An important constraint runs through this file: **standard library only at import time.** A notebook imports this file *before* it has installed the pinned packages, because this file is what helps it install them. So anything heavy, like `torch`, gets imported inside a function.

## Build it: the top

Create `src/runtime.py`:

```python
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
```

`REPO_ROOT` is the project folder, found from this file's own location (Chapter 4). `REPORTED_PACKAGES` lists the versions to record in results, so you know exactly what produced them.

## Build it: environment settings

```python
def configure_process_env() -> None:
    """Call before importing torch. Pins one GPU, since Kaggle's T4 x2 would trigger DataParallel."""
    defaults = {
        "CUDA_VISIBLE_DEVICES": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
```

Libraries read these environment variables when they start. So this has to run **before** `import torch`.

| Variable | What it does |
|---|---|
| `CUDA_VISIBLE_DEVICES=0` | Show only the first GPU. Handles Kaggle's two GPUs. |
| `TOKENIZERS_PARALLELISM=false` | Stops the tokenizer library's own threads from clashing with the data-loading workers, and silences its warning about that. |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | Tells PyTorch to manage GPU memory in a way that wastes less of it to fragmentation. |

`setdefault` only sets a variable that isn't already set, so you can always override one by hand.

## Build it: where artifacts go, and which platform this is

```python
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
```

*Artifacts* are everything the project generates: data splits, predictions, checkpoints, metrics. They go in `artifacts/`, which is in `.gitignore`, unless the variable `SFT_ARTIFACTS` says otherwise. That's how Google Drive gets swapped in on Colab.

`detect_platform` looks for telltale signs of each platform.

## Build it: secrets

```python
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
```

`_read_platform_secret` uses the right method for the platform, as you practised in Chapter 16. Notice what its `except` prints: the error's *type*, never its message or the value. A careless log line is how secrets leak.

`load_secrets` copies your Hub token to the environment, so child processes inherit it. It prints the secret's *name* only.

If there's no secret, `_sign_in_to_hub` lets you sign in through the browser. `huggingface_hub` prints a link and a short code. You open the link, approve it, and the login is saved on that machine. Three things to notice:

- It doesn't put this login in `HF_TOKEN`. A saved login can renew itself when it expires, and a copy in the environment can't. So it only sets a small marker, `SFT_HUB_LOGIN`.
- It runs after the packages are installed, because it needs the pinned `huggingface_hub`.
- Kaggle's Save & Run All has nobody watching to approve a login. There, it stops at once, with an error that says how to fix it. It's worth imitating: **a good error message contains the fix.**

`use_hub=False` is for running with no Hugging Face account. The models and data are public, so downloads still work. What you lose is the backup and the publishing.

## Build it: Google Drive

```python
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
```

**On Colab,** this points `artifacts_dir()` at the mounted Drive by setting the variable.

**On Kaggle,** Drive can't be mounted, so `src/drive.py` copies instead. It restores the folder from Drive at the start. A background thread then copies changes back every two minutes, and `run_module` (below) copies once more after each step. Both platforms use the same Drive folder, so you can start on one and finish on the other. Don't run both at the same time, or they'll overwrite each other.

Copy that file from the original:

```bash
cp answer-key/src/drive.py src/drive.py
mkdir -p scripts
cp answer-key/scripts/setup_kaggle_drive.sh scripts/
cp answer-key/tests/test_drive.py tests/test_drive.py
```

Read it through. It drives a separate program called **rclone**, which copies files to cloud storage. Three details are worth noticing:

- It checks the download's SHA-256 before running it, so a tampered file is refused.
- It writes your Drive login outside `/kaggle/working`, because files in there become the notebook's saved output.
- If the first restore fails, it stops. Otherwise a half-empty local folder could replace the good copy on Drive.

You only need the setup script if you want Drive on Kaggle. The project README has the steps.

## Build it: running a step as a subprocess

This one needs a story.

Why run each step as a separate process? When a process ends, the operating system reclaims *all* of its memory, including the GPU's. There's no chance of a leak from one step to the next.

What must it do?

1. **Show live output,** including progress bars.
2. **Keep the end of the output** for the error message.
3. **Raise an error on failure,** so that "Run all" stops at once rather than pressing on with broken results.

```python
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
```

Line by line:

- **`PYTHONUNBUFFERED=1`**: normally a child holds its printed text in a buffer. This makes it send text right away.
- **`subprocess.Popen(...)`**: starts the program and doesn't wait for it. `stdout=PIPE` lets you read its output. `stderr=STDOUT` merges errors into the same stream, so everything stays in order. `cwd=REPO_ROOT` runs it from the project folder, so `python -m src.x` works.
- **`os.read(fileno, 4096)`**: reads up to 4 KB, as soon as *anything* is available. It doesn't wait for a full line, and this matters. Progress bars redraw by printing `\r` and no newline, so line-by-line reading would show nothing until the bar finished.
- **`codecs.getincrementaldecoder`**: non-English characters take several bytes, and a read might split one in half. This decoder remembers a partial character until the rest arrives. `"replace"` puts in a placeholder for invalid bytes rather than crashing.
- **`tail`**: a rolling store of recent text. Old chunks drop off the left once there's more than `tail_chars`.
- **`process.wait()`**: waits for the process to finish, and returns the exit code (Chapter 2).
- **`raise RuntimeError`**: if it failed, raise, with the last part of the output. In a notebook, that stops "Run all".

**`run_module`** is a shortcut for `python -m module args`, using the same Python as the caller. On Kaggle with Drive on, `finally` copies the results to Drive whether the step worked or failed.

## Build it: small helpers

```python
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
```

You've seen `file_sha256` in Chapter 4. `package_versions` records what's installed, so that every result says what produced it.

## Build it: GPU checks

```python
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
```

`require_gpu` is about *failing fast*. Better to learn there's no GPU now than after a long download. `torch.zeros(1, device="cuda")` is a real test: it actually uses the GPU, because a GPU can be visible and still not work.

`SFT_ALLOW_CPU=1` is a way out, so that you can try things on a laptop.

## Build it: preflight

"Preflight" comes from the checks a pilot runs before takeoff.

```python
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
```

**`_check_pins`** reads `requirements.txt`, and for each `name==version` line it compares against what's really installed. This catches a failed install before it causes a confusing error later on. Comment lines don't match the pattern, so they get skipped. `match.groups()` returns what the two capture groups found.

**`_remove_torchao`** fixes a problem found on the first real Colab run. Colab comes with an old copy of a package called `torchao`. We don't use it, but PEFT notices it and stops with an error. So on Colab and Kaggle, we uninstall it. On your own laptop, the function does nothing.

**`preflight`** checks, in order: package versions, the GPU, the Hub token (if there is one) and whether it can write, and the config file. Each failure is a clear message within seconds, rather than a crash an hour later.

The `role` line looks odd: `((info.get("auth") or {}).get("accessToken") or {}).get("role")`. It's digging through nested dictionaries where any level could be missing. Each `or {}` means "if that's missing, pretend it's an empty dict", so the next `.get` still works. The final result might be `None`, and that's fine.

`# noqa: F401` tells the style checker "yes, I import this without using it". The import itself is the test.

## Check it

```bash
diff src/runtime.py answer-key/src/runtime.py
```

**Try it.** Make `labs/lab_runtime.py`:

```python
import sys

from src.runtime import (
    artifacts_dir,
    detect_platform,
    file_sha256,
    package_versions,
    peak_vram_gb,
    require_gpu,
    run,
    run_module,
)

print("platform:", detect_platform())
print("artifacts:", artifacts_dir())
print("versions:", package_versions())
print("sha256 of requirements:", file_sha256("requirements.txt")[:16])

print("--- GPU check")
try:
    print(require_gpu())
except RuntimeError as exc:
    print("refused:", exc)
print(peak_vram_gb())

print("--- a child that succeeds")
run([sys.executable, "-c", "print('hello from the child')"])

print("--- a child showing live output")
run([sys.executable, "-c", """
import time
for i in range(4):
    print(f"step {i}", flush=True)
    time.sleep(0.5)
"""])

print("--- a child that fails")
try:
    run([sys.executable, "-c", "print('about to fail'); raise SystemExit(3)"])
except RuntimeError as exc:
    print("caught:", exc)
```

Run it with `python -m labs.lab_runtime`.

You should see `platform: local`, your package versions, and the GPU check refusing. Then see it again, with the escape hatch:

```bash
SFT_ALLOW_CPU=1 python -m labs.lab_runtime
```

This time the check returns `{'gpu_name': 'cpu', 'gpu_total_gb': 0.0}`. The "live output" child prints its lines half a second apart, not all at once. The failing child's output appears, followed by `caught:`, naming exit code 3.

**Break it.** Change a pin in your `requirements.txt` to something else, such as `pytest==1.0.0`, then run:

```bash
python -c "from src.runtime import _check_pins; _check_pins()"
```

It reports `pytest: wanted 1.0.0, found 9.2.0`. Change it back, and check with `diff requirements.txt answer-key/requirements.txt`.

You can't run `--preflight` yet, because it imports `src/hub.py`. That's the next chapter.

```bash
git add -A
git commit -m "Add runtime helpers"
git push
```

## You're done when

- [ ] You can explain why this file avoids heavy imports at the top.
- [ ] You can explain why each step runs in its own process.
- [ ] You can explain why `run` uses `os.read` rather than reading line by line.
- [ ] You can explain what makes `load_secrets`' error message a good one.
- [ ] You can say what `CUDA_VISIBLE_DEVICES=0` does and why it's there.
- [ ] `diff` is silent, and your lab showed a child failing and being caught.

Next: [Chapter 21: `huggingface_hub` and `hub.py`](21-hub.md)
