"""Prompt format, SQL extraction, and drift between src/prompts.py and space/app.py."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.prompts import (
    SYSTEM_PROMPT,
    TRAINING_CHAT_TEMPLATE,
    build_chat_messages,
    build_prompt_messages,
    build_user_message,
    extract_sql,
)

ROOT = Path(__file__).resolve().parent.parent
SHARED_NAMES = {
    "SYSTEM_PROMPT",
    "_FENCE_RE",
    "_OPEN_FENCE_RE",
    "_SQL_START_LINE_RE",
    "_SQL_START_ANY_RE",
    "build_user_message",
    "_first_statement",
    "extract_sql",
}


def _top_level_definitions(path: Path) -> dict[str, str]:
    definitions = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            definitions[node.targets[0].id] = ast.dump(node.value)
    return definitions


class TestMessages:
    def test_user_message_format(self):
        assert build_user_message(" CREATE TABLE t (a INT) ", " How many? ") == (
            "Schema:\nCREATE TABLE t (a INT)\n\nQuestion: How many?"
        )

    def test_prompt_has_explicit_system_message(self):
        messages = build_prompt_messages("CREATE TABLE t (a INT)", "How many?")
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPT

    def test_chat_ends_with_the_answer(self):
        messages = build_chat_messages("CREATE TABLE t (a INT)", "How many?", " SELECT 1 ")
        assert [message["role"] for message in messages] == ["system", "user", "assistant"]
        assert messages[-1]["content"] == "SELECT 1"


class TestExtractSql:
    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ("SELECT a FROM t", "SELECT a FROM t"),
            ("SELECT a FROM t;", "SELECT a FROM t"),
            ("  select a from t  ", "select a from t"),
            ("```sql\nSELECT a FROM t;\n```", "SELECT a FROM t"),
            ("```SQL\nSELECT a FROM t\n```", "SELECT a FROM t"),
            ("```\nSELECT a FROM t\n```", "SELECT a FROM t"),
            ("```SELECT a FROM t```", "SELECT a FROM t"),
            ("Here you go:\n```sql\nSELECT a FROM t\n```\nThis counts rows.", "SELECT a FROM t"),
            ("```python\nprint(1)\n```\n```sql\nSELECT a FROM t\n```", "SELECT a FROM t"),
            ("```sql\nSELECT a FROM t", "SELECT a FROM t"),
            ("You can use:\nSELECT a FROM t", "SELECT a FROM t"),
            ("The query is SELECT a FROM t", "SELECT a FROM t"),
            ("SELECT a FROM t\n\nThis returns a.", "SELECT a FROM t"),
            ("SELECT a FROM t; SELECT b FROM t;", "SELECT a FROM t"),
            ("SELECT a FROM t WHERE b = 'x;y'; DROP TABLE t", "SELECT a FROM t WHERE b = 'x;y'"),
            ("SELECT a FROM t WHERE b = 'it''s;'", "SELECT a FROM t WHERE b = 'it''s;'"),
            ("WITH c AS (SELECT 1) SELECT * FROM c", "WITH c AS (SELECT 1) SELECT * FROM c"),
            ("SELECT a FROM t<|im_end|>", "SELECT a FROM t"),
            ("", ""),
        ],
    )
    def test_extraction(self, output, expected):
        assert extract_sql(output) == expected

    def test_prose_without_sql_passes_through_and_later_fails_validation(self):
        assert extract_sql("I cannot help with that.") == "I cannot help with that."


class TestTrainingTemplate:
    def test_has_generation_markers(self):
        assert "{% generation %}" in TRAINING_CHAT_TEMPLATE
        assert "{% endgeneration %}" in TRAINING_CHAT_TEMPLATE

    def test_markers_cover_the_end_of_turn_token(self):
        start = TRAINING_CHAT_TEMPLATE.index("{% generation %}")
        end = TRAINING_CHAT_TEMPLATE.index("{% endgeneration %}")
        assert "<|im_end|>" in TRAINING_CHAT_TEMPLATE[start:end]
        assert "<|im_start|>" not in TRAINING_CHAT_TEMPLATE[start:end]


class TestSpaceDrift:
    def test_space_matches_shared_prompt_code(self):
        shared = _top_level_definitions(ROOT / "src" / "prompts.py")
        space = _top_level_definitions(ROOT / "space" / "app.py")
        for name in SHARED_NAMES:
            assert name in shared, f"{name} missing from src/prompts.py"
            assert name in space, f"{name} missing from space/app.py"
            assert shared[name] == space[name], f"{name} differs between src and space"

    def test_space_pins_match_repo_pins(self):
        def pins(path: Path) -> dict[str, str]:
            result = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                if "==" in line and not line.startswith(("#", "--")):
                    name, version = line.strip().split("==")
                    result[name.lower()] = version
            return result

        repo = pins(ROOT / "requirements.txt")
        for name, version in pins(ROOT / "space" / "requirements.txt").items():
            if name in repo:
                assert repo[name] == version, f"{name} pin differs between repo and Space"

    def test_space_sdk_version_matches_gradio_pin(self):
        readme = (ROOT / "space" / "README.md").read_text(encoding="utf-8")
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        gradio = next(line for line in requirements.splitlines() if line.startswith("gradio=="))
        assert f"sdk_version: {gradio.split('==')[1]}" in readme
