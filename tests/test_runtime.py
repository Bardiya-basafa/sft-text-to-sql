"""Connecting to the Hub with a secret, a browser sign-in, or not at all."""

from __future__ import annotations

import os

import pytest

from src import runtime
from src.hub import hub_enabled


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # setenv first, so monkeypatch also restores variables that the code under test changes.
    for name in (
        "HF_TOKEN", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "KAGGLE_KERNEL_RUN_TYPE", runtime.HUB_LOGIN_VAR,
    ):  # fmt: skip
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(runtime, "_read_platform_secret", lambda name: None)


def test_signs_in_with_the_browser_when_there_is_no_secret(monkeypatch):
    commands = []
    monkeypatch.setattr(runtime, "run", commands.append)
    runtime.load_secrets()
    assert "login()" in commands[0][-1]
    assert hub_enabled()
    assert "HF_TOKEN" not in os.environ


def test_failed_sign_in_stops_the_notebook(monkeypatch):
    def fail(command):
        raise RuntimeError("denied")

    monkeypatch.setattr(runtime, "run", fail)
    with pytest.raises(RuntimeError, match="denied"):
        runtime.load_secrets()
    assert not hub_enabled()


def test_kaggle_background_run_asks_for_the_secret_instead(monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        runtime.load_secrets()


def test_no_token_needed_without_the_hub():
    os.environ["HF_TOKEN"] = "placeholder"
    runtime.load_secrets(use_hub=False)
    assert not hub_enabled()


def test_token_is_read_from_the_platform(monkeypatch):
    monkeypatch.setattr(runtime, "_read_platform_secret", lambda name: "placeholder")
    runtime.load_secrets()
    assert hub_enabled()


@pytest.mark.parametrize(
    ("platform", "installed", "removed"),
    [("colab", True, True), ("kaggle", True, True), ("colab", False, False), ("local", True, False)],
)
def test_removes_torchao_only_from_hosted_images(monkeypatch, platform, installed, removed):
    def version(name):
        if not installed:
            raise runtime.importlib.metadata.PackageNotFoundError(name)
        return "0.10.0"

    commands = []
    monkeypatch.setattr(runtime, "detect_platform", lambda: platform)
    monkeypatch.setattr(runtime.importlib.metadata, "version", version)
    monkeypatch.setattr(runtime, "run", commands.append)
    runtime._remove_torchao()
    assert any("torchao" in command for command in commands) == removed
