"""Google Drive secret parsing and the safety rules of the Kaggle mirror."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from src.drive import DriveMirror, parse_rclone_secret

CONFIG = """[gdrive]
type = drive
client_id = id.apps.googleusercontent.com
client_secret = 100%secret
token = {"access_token":"a","refresh_token":"r","expiry":"2026-01-01T00:00:00Z"}
"""


class TestSecret:
    def test_accepts_base64_and_plain_text(self):
        encoded = base64.b64encode(CONFIG.encode()).decode()
        assert parse_rclone_secret(encoded) == parse_rclone_secret(CONFIG)
        assert parse_rclone_secret(encoded)["client_secret"] == "100%secret"

    @pytest.mark.parametrize("secret", [None, "", "  ", "not base64!", "[gdrive]\ntype = drive"])
    def test_unusable_secret_explains_the_fix(self, secret):
        with pytest.raises(RuntimeError, match="setup_kaggle_drive.sh"):
            parse_rclone_secret(secret)

    def test_requires_a_refresh_token(self):
        with pytest.raises(RuntimeError, match="refresh token"):
            parse_rclone_secret(CONFIG.replace('"refresh_token":"r",', ""))

    def test_error_does_not_reveal_the_secret(self):
        with pytest.raises(RuntimeError) as caught:
            parse_rclone_secret(CONFIG.replace("type = drive", "type = s3"))
        assert "100%secret" not in str(caught.value)
        assert caught.value.__suppress_context__


class TestMirror:
    @pytest.fixture
    def mirror(self, tmp_path, monkeypatch):
        mirror = DriveMirror(Path("rclone"), Path("conf"), tmp_path, "project/artifacts")
        mirror.calls = []
        monkeypatch.setattr(mirror, "_rclone", lambda *args: mirror.calls.append(args))
        return mirror

    def test_never_syncs_an_empty_folder_over_drive(self, mirror):
        (mirror.local / "runs").mkdir()
        assert not mirror.push()
        assert mirror.calls == []

    def test_push_syncs_local_to_drive(self, mirror):
        (mirror.local / "metrics.json").write_text("{}", encoding="utf-8")
        assert mirror.push()
        assert mirror.calls == [("sync", str(mirror.local), "gdrive:project/artifacts")]

    def test_restore_copies_drive_to_local_without_replacing_newer_files(self, mirror):
        mirror.restore()
        assert mirror.calls[-1] == (
            "copy", "gdrive:project/artifacts", str(mirror.local), "--update",
        )  # fmt: skip

    def test_failed_push_warns_without_raising(self, mirror, monkeypatch, capsys):
        def fail(*args):
            raise RuntimeError("offline")

        monkeypatch.setattr(mirror, "_rclone", fail)
        (mirror.local / "metrics.json").write_text("{}", encoding="utf-8")
        assert not mirror.push()
        assert "WARNING" in capsys.readouterr().out
