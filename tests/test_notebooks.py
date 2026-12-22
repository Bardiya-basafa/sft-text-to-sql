"""Static notebook checks: valid JSON, code that compiles, and the shared bootstrap."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COLAB = sorted((ROOT / "notebooks").glob("*.ipynb"))
KAGGLE = sorted((ROOT / "notebooks" / "kaggle").glob("*.ipynb"))
EXPECTED = {
    "00_run_all.ipynb",
    "01_baseline_eval.ipynb",
    "02_data_prep.ipynb",
    "03_train_lora.ipynb",
    "04_final_eval_and_ship.ipynb",
    "05_qlora_bonus.ipynb",
}


def code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]


def notebook_id(path: Path) -> str:
    return path.relative_to(ROOT / "notebooks").as_posix()


def module_calls(path: Path) -> list[str]:
    return re.findall(r"run_module\('([\w.]+)'", "\n".join(code_cells(path)))


def test_all_expected_notebooks_exist():
    assert {path.name for path in COLAB} == EXPECTED
    assert {path.name for path in KAGGLE} == EXPECTED


@pytest.mark.parametrize("path", COLAB, ids=notebook_id)
def test_requests_a_t4_on_colab(path):
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    assert metadata["accelerator"] == "GPU"
    assert metadata["colab"]["gpuType"] == "T4"


@pytest.mark.parametrize("path", KAGGLE, ids=notebook_id)
class TestKaggleNotebook:
    def test_requests_a_t4_and_internet(self, path):
        metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
        assert metadata["kaggle"]["accelerator"] == "nvidiaTeslaT4"
        assert metadata["kaggle"]["isInternetEnabled"]

    def test_runs_the_same_steps_as_colab(self, path):
        assert module_calls(path) == module_calls(ROOT / "notebooks" / path.name)


@pytest.mark.parametrize("path", COLAB + KAGGLE, ids=notebook_id)
class TestNotebook:
    def test_uses_notebook_format_4(self, path):
        assert json.loads(path.read_text(encoding="utf-8"))["nbformat"] == 4

    def test_code_cells_compile(self, path):
        for source in code_cells(path):
            compile(source, str(path), "exec")

    def test_first_code_cell_bootstraps_the_session(self, path):
        first = code_cells(path)[0]
        for required in ("REPO_URL", "git", "requirements.txt", "USE_HF", "load_secrets", "--preflight"):
            assert required in first

    def test_code_cells_have_no_outputs(self, path):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == []
                assert cell["execution_count"] is None

    def test_uses_a_config_that_exists(self, path):
        for line in code_cells(path)[0].splitlines():
            if line.startswith("CONFIG ="):
                relative = line.split("=", 1)[1].split("#")[0].strip().strip("'\"")
                assert (ROOT / relative).exists(), relative
