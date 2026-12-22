"""Results statistics and README filling."""

from __future__ import annotations

import pytest

from src.report import (
    base_vs_finetuned_table,
    comparison_table,
    discordant_pairs,
    examples_markdown,
    mcnemar_exact,
    pick_examples,
    update_readme,
    wilson_interval,
)


def metrics(exec_accuracy=0.5, exact=0.25):
    return {
        "n_scored": 200,
        "exec_accuracy": exec_accuracy,
        "exact_match": exact,
        "valid_sql_rate": 0.9,
        "exec_accuracy_empty_tables": 0.8,
        "peak_vram_allocated_gb": 1.5,
        "peak_vram_reserved_gb": 2.0,
        "seconds_per_example": 0.1,
    }


def scored(identifier, match, gold_valid=True):
    return {
        "id": identifier,
        "question": f"Question {identifier}",
        "context": "CREATE TABLE t (a INTEGER)",
        "gold_sql": "SELECT a FROM t",
        "pred_sql": "SELECT a FROM t" if match else "SELECT b FROM t",
        "exec_match": match,
        "gold_valid": gold_valid,
    }


class TestStatistics:
    def test_wilson_known_value(self):
        low, high = wilson_interval(50, 100)
        assert low == pytest.approx(0.4038, abs=1e-3)
        assert high == pytest.approx(0.5962, abs=1e-3)

    def test_wilson_stays_in_bounds(self):
        assert wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-9)
        assert wilson_interval(10, 10)[1] == pytest.approx(1.0, abs=1e-9)

    def test_wilson_no_data(self):
        assert wilson_interval(0, 0) == (0.0, 0.0)

    def test_mcnemar_no_disagreement(self):
        assert mcnemar_exact(0, 0) == 1.0

    def test_mcnemar_balanced_is_not_significant(self):
        assert mcnemar_exact(5, 5) == 1.0

    def test_mcnemar_known_value(self):
        assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
        assert mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)

    def test_mcnemar_is_symmetric(self):
        assert mcnemar_exact(3, 12) == mcnemar_exact(12, 3)


class TestTables:
    def test_main_table_has_values_and_ci(self):
        table = base_vs_finetuned_table(metrics(0.25), metrics(0.75), (2, 30))
        assert "25.0%" in table and "75.0%" in table
        assert "95% CI" in table
        assert "McNemar" in table
        assert "base only correct: 2" in table

    def test_comparison_table_lists_each_run(self):
        training = {
            "train_seconds": 1800,
            "peak_vram_allocated_gb": 3.0,
            "peak_vram_reserved_gb": 4.0,
            "trainable_parameters": 1000,
        }
        results = [
            {"model": "m1", "quantization": "none", "tuned": metrics(), "training": training},
            {"model": "m2", "quantization": "4-bit NF4", "tuned": metrics(), "training": training},
        ]
        table = comparison_table(results)
        assert "m1" in table and "m2" in table
        assert "30 min" in table
        assert "1,000" in table


class TestPairs:
    def test_counts_only_disagreements_with_valid_gold(self):
        base = [scored("a", True), scored("b", False), scored("c", True), scored("d", False)]
        tuned = [
            scored("a", False),
            scored("b", True),
            scored("c", True),
            scored("d", True, gold_valid=False),
        ]
        assert discordant_pairs(base, tuned) == (1, 1)


class TestExamples:
    def test_prefers_fixes_and_keeps_one_failure(self):
        base = [scored(name, False) for name in "abcde"]
        tuned = [scored(name, name != "e") for name in "abcde"]
        chosen = pick_examples(base, tuned, limit=4)
        assert [row["id"] for row in chosen] == ["a", "b", "c", "e"]

    def test_markdown_has_verdicts_and_never_blank_sql(self):
        base = [{**scored("a", False), "pred_sql": ""}]
        markdown = examples_markdown(pick_examples(base, [scored("a", True)]))
        assert "Fine-tuned (correct)" in markdown
        assert "Base model (wrong)" in markdown
        assert "(no SQL)" in markdown


class TestReadme:
    TEXT = (
        "Before\n<!-- RESULTS:table:START -->\nold\n<!-- RESULTS:table:END -->\n"
        "<!-- RESULTS:other:START -->\nkeep\n<!-- RESULTS:other:END -->\n"
    )

    def test_replaces_only_the_named_section(self):
        updated = update_readme(self.TEXT, "table", "new")
        assert "new" in updated and "old" not in updated
        assert "keep" in updated

    def test_can_update_twice(self):
        once = update_readme(self.TEXT, "table", "new")
        assert update_readme(once, "table", "new") == once

    def test_content_with_backslashes_is_literal(self):
        assert r"a\1b" in update_readme(self.TEXT, "table", r"a\1b")

    def test_missing_section_raises(self):
        with pytest.raises(ValueError, match="no markers"):
            update_readme(self.TEXT, "absent", "new")
