"""Static notebook checks: valid JSON, code that compiles, and the shared bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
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


def test_all_expected_notebooks_exist():
    assert {path.name for path in NOTEBOOKS} == EXPECTED


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
class TestNotebook:
    def test_requests_a_t4_on_colab(self, path):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["metadata"]["accelerator"] == "GPU"
        assert notebook["metadata"]["colab"]["gpuType"] == "T4"

    def test_code_cells_compile(self, path):
        for source in code_cells(path):
            compile(source, str(path), "exec")

    def test_first_code_cell_bootstraps_the_session(self, path):
        first = code_cells(path)[0]
        for required in ("REPO_URL", "git", "requirements.txt", "load_secrets", "--preflight"):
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
