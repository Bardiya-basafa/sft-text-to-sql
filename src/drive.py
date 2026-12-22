"""Google Drive on Kaggle, where Colab's drive.mount does not exist.

Uses the same Drive folder as Colab. Artifacts are restored from it at the start, then a
background thread mirrors the local folder to it, so an abrupt shutdown loses little work.
Like a mount, the mirror passes on deletions; Drive keeps deleted files in its trash.

Standard library only: the notebook kernel imports this before packages are installed.
"""

from __future__ import annotations

import base64
import binascii
import configparser
import hashlib
import io
import json
import os
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

DRIVE_SECRET = "GDRIVE_RCLONE_CONF"
RCLONE_VERSION = "v1.76.1"
RCLONE_SHA256 = "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31"
SYNC_INTERVAL_SECONDS = 120
_REMOTE = "gdrive"
_SETUP_HINT = (
    "Run `bash scripts/setup_kaggle_drive.sh` on your own computer and save its output as "
    f"the Kaggle secret {DRIVE_SECRET} (Add-ons > Secrets, ticked for this notebook)."
)


def parse_rclone_secret(secret: str | None) -> dict[str, str]:
    """Return the Drive remote's settings from a base64 or plain-text rclone config."""
    if not secret or not secret.strip():
        raise RuntimeError(f"USE_DRIVE is on but {DRIVE_SECRET} is missing. {_SETUP_HINT}")
    text = secret.strip()
    if not text.startswith("["):
        try:
            text = base64.b64decode("".join(text.split()), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            raise RuntimeError(f"{DRIVE_SECRET} is not readable. {_SETUP_HINT}") from None
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(text)
        remote = next(
            dict(parser[name]) for name in parser.sections() if parser[name].get("type") == "drive"
        )
        has_refresh_token = bool(json.loads(remote["token"]).get("refresh_token"))
    except (configparser.Error, StopIteration, KeyError, ValueError, AttributeError):
        # `from None` keeps the secret's contents out of the traceback.
        raise RuntimeError(
            f"{DRIVE_SECRET} holds no usable Google Drive login. {_SETUP_HINT}"
        ) from None
    if not has_refresh_token:
        raise RuntimeError(f"{DRIVE_SECRET} has no refresh token. {_SETUP_HINT}")
    return remote


def _write_config(remote: dict[str, str]) -> Path:
    # Outside /kaggle/working, because files there become the notebook's saved output.
    path = Path.home() / ".config" / "sft-text-to-sql" / "rclone.conf"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"[{_REMOTE}]", *(f"{key} = {value}" for key, value in remote.items())]
    path.unlink(missing_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def _install_rclone() -> Path:
    binary = Path(tempfile.gettempdir()) / f"rclone-{RCLONE_VERSION}" / "rclone"
    if binary.exists():
        return binary
    name = f"rclone-{RCLONE_VERSION}-linux-amd64"
    url = f"https://downloads.rclone.org/{RCLONE_VERSION}/{name}.zip"
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != RCLONE_SHA256:
        raise RuntimeError(f"Checksum mismatch for {url}; not running it.")
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        content = bundle.read(f"{name}/rclone")
    binary.parent.mkdir(parents=True, exist_ok=True)
    partial = binary.with_suffix(".partial")
    partial.write_bytes(content)
    partial.chmod(0o700)
    partial.replace(binary)
    return binary


class DriveMirror:
    """Keeps one local folder and one Drive folder the same."""

    def __init__(self, rclone: Path, config: Path, local: Path, subdir: str) -> None:
        self._command = [str(rclone), "--config", str(config)]
        self.local = local
        self.remote = f"{_REMOTE}:{subdir}"
        self._lock = threading.Lock()

    def _rclone(self, *args: str) -> None:
        result = subprocess.run([*self._command, *args], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"rclone {args[0]} failed (exit {result.returncode}): {result.stderr[-1500:]}"
            )

    def restore(self) -> None:
        """Copy Drive to local, keeping any local file that is newer."""
        self._rclone("mkdir", self.remote)
        self._rclone("copy", self.remote, str(self.local), "--update")

    def push(self) -> bool:
        """Make Drive match local. Failures warn and never interrupt a run."""
        with self._lock:
            # Syncing an empty folder would clear Drive.
            if not any(path.is_file() for path in self.local.rglob("*")):
                return False
            try:
                self._rclone("sync", str(self.local), self.remote)
                return True
            except (RuntimeError, OSError) as exc:
                print(f"\nWARNING: Drive sync incomplete, retrying at the next sync. {exc}")
                return False

    def start(self) -> None:
        def loop() -> None:
            pause = threading.Event()
            while not pause.wait(SYNC_INTERVAL_SECONDS):
                self.push()

        threading.Thread(target=loop, name="drive-mirror", daemon=True).start()


def connect_drive(secret: str | None, local: Path, subdir: str) -> DriveMirror:
    """Restore from Drive, then start mirroring. A failed restore raises before any sync,
    so an incomplete local copy can never replace what is on Drive."""
    config = _write_config(parse_rclone_secret(secret))
    mirror = DriveMirror(_install_rclone(), config, local, subdir)
    print(f"Restoring artifacts from Google Drive: MyDrive/{subdir}")
    mirror.restore()
    mirror.start()
    return mirror
