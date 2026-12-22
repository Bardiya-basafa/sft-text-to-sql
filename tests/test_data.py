"""Split determinism, leakage protection and max_length selection. No network or GPU."""

from __future__ import annotations

import pytest

from src.data import (
    assert_no_schema_leakage,
    assign_pool,
    build_splits,
    choose_max_length,
    clean_rows,
    example_id,
    percentile,
    read_jsonl,
    summarize_lengths,
    to_record,
    write_jsonl,
)

SIZES = {"train": 40, "val": 10, "test": 10}


def make_rows(count: int = 1000) -> list[dict[str, str]]:
    return [
        {
            "question": f"How many rows in table {index}?",
            "context": f"CREATE TABLE table_{index} (a INTEGER)",
            "answer": f"SELECT COUNT(*) FROM table_{index}",
        }
        for index in range(count)
    ]


def split(rows, **overrides):
    settings = {
        "sizes": SIZES,
        "test_fraction": 0.2,
        "val_fraction": 0.2,
        "seed": 42,
        "is_usable": lambda context, answer: True,
    }
    return build_splits(rows, **{**settings, **overrides})


class TestCleanRows:
    def test_drops_blank_fields(self):
        rows = [{"question": " ", "context": "c", "answer": "a"}, {"question": "q", "context": "c"}]
        cleaned, stats = clean_rows(rows)
        assert cleaned == []
        assert stats == {"raw": 2, "blank": 2, "duplicate": 0}

    def test_drops_near_duplicates(self):
        rows = [
            {"question": "How many?", "context": "CREATE TABLE t (a INT)", "answer": "x"},
            {"question": "how  many?", "context": "create table t (a int)", "answer": "y"},
        ]
        cleaned, stats = clean_rows(rows)
        assert len(cleaned) == 1
        assert stats["duplicate"] == 1

    def test_strips_whitespace(self):
        cleaned, _ = clean_rows([{"question": " q ", "context": " c ", "answer": " a "}])
        assert cleaned == [{"question": "q", "context": "c", "answer": "a"}]


class TestSplits:
    def test_sizes(self):
        splits, _ = split(make_rows())
        assert {name: len(rows) for name, rows in splits.items()} == SIZES

    def test_is_deterministic(self):
        assert split(make_rows())[0] == split(make_rows())[0]

    def test_input_order_does_not_matter(self):
        rows = make_rows()
        assert split(rows)[0] == split(list(reversed(rows)))[0]

    def test_seed_changes_the_split(self):
        assert split(make_rows(), seed=1)[0]["test"] != split(make_rows(), seed=2)[0]["test"]

    def test_shared_schema_stays_in_one_pool(self):
        pools = {
            assign_pool(context, test_fraction=0.2, val_fraction=0.2, seed=42)
            for context in ("CREATE TABLE t (a INT)", "create  table t (a int)")
        }
        assert len(pools) == 1

    def test_no_schema_crosses_splits(self):
        rows = [
            {
                "question": f"Question {index}",
                "context": f"CREATE TABLE table_{index % 100} (a INTEGER)",
                "answer": "SELECT 1",
            }
            for index in range(2000)
        ]
        assert_no_schema_leakage(split(rows)[0])

    def test_leakage_check_detects_a_shared_schema(self):
        record = to_record({"question": "q", "context": "c", "answer": "a"})
        with pytest.raises(ValueError, match="leak"):
            assert_no_schema_leakage({"train": [record], "test": [record]})

    def test_unusable_gold_is_skipped_and_counted(self):
        rows = make_rows()
        splits, stats = split(rows, is_usable=lambda context, answer: "7" not in context)
        assert all("7" not in row["context"] for row in splits["train"])
        assert stats["train"]["selected"] == SIZES["train"]

    def test_real_gold_check_rejects_broken_rows(self):
        rows = make_rows(300)
        broken = {"question": "Broken", "context": "CREATE TABLE z (a INTEGER)", "answer": "BAD"}
        sizes = {"train": 5, "val": 5, "test": 5}
        splits, _ = build_splits(
            [broken, *rows], sizes=sizes, test_fraction=0.2, val_fraction=0.2, seed=42
        )
        answers = {row["answer"] for rows_ in splits.values() for row in rows_}
        assert "BAD" not in answers

    def test_too_small_pool_raises(self):
        with pytest.raises(ValueError, match="only yielded"):
            split(make_rows(10))

    def test_records_hold_chat_messages(self):
        record = split(make_rows())[0]["train"][0]
        assert [message["role"] for message in record["messages"]] == [
            "system",
            "user",
            "assistant",
        ]
        assert record["messages"][-1]["content"] == record["answer"]
        assert record["id"] == example_id(record["context"], record["question"])


class TestLengths:
    def test_percentile_uses_nearest_rank(self):
        values = list(range(1, 101))
        assert percentile(values, 50) == 50
        assert percentile(values, 90) == 90
        assert percentile(values, 99.5) == 100

    def test_percentile_of_empty_raises(self):
        with pytest.raises(ValueError):
            percentile([], 50)

    def test_max_length_rounds_up(self):
        assert choose_max_length([10] * 99 + [100], q=99, round_to=8) == 16
        assert choose_max_length([10] * 99 + [100], q=100, round_to=8) == 104

    def test_max_length_stays_when_already_a_multiple(self):
        assert choose_max_length([16] * 10, q=100, round_to=8) == 16

    def test_summary_fields(self):
        summary = summarize_lengths([1, 2, 3, 4])
        assert summary["min"] == 1
        assert summary["max"] == 4
        assert summary["mean"] == 2.5
        assert "p99.5" in summary


class TestJsonl:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        rows = [{"a": 1}, {"a": "é"}]
        write_jsonl(path, rows)
        assert read_jsonl(path) == rows

    def test_skips_a_partial_final_line(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        path.write_text('{"a": 1}\n{"a": ', encoding="utf-8")
        assert read_jsonl(path) == [{"a": 1}]
