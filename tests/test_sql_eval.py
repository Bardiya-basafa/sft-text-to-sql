"""CPU-only tests for the SQL evaluation logic. Standard library plus pytest."""

from __future__ import annotations

import sqlite3

import pytest

from src.sql_eval import (
    SandboxDatabase,
    compare_queries,
    exact_match,
    extract_bindings,
    gold_is_usable,
    has_top_level_order_by,
    normalize_sql,
    rows_match,
    summarize_scores,
)

SCHEMA = "CREATE TABLE t (name VARCHAR, city VARCHAR, age INTEGER)"
JOIN_SCHEMA = (
    "CREATE TABLE a (id INTEGER, name VARCHAR); CREATE TABLE b (id INTEGER, city VARCHAR)"
)


class TestExactMatch:
    def test_ignores_case_spacing_and_trailing_semicolon(self):
        assert exact_match("select  COUNT(*)\nfrom head ;", "SELECT count(*) FROM head")

    def test_treats_quote_styles_as_equal(self):
        assert exact_match("SELECT a FROM t WHERE b = 'x'", 'SELECT a FROM t WHERE b = "x"')

    def test_literal_case_matters(self):
        assert not exact_match("SELECT a FROM t WHERE b = 'X'", "SELECT a FROM t WHERE b = 'x'")

    def test_different_queries_do_not_match(self):
        assert not exact_match("SELECT a FROM t", "SELECT b FROM t")

    def test_empty_prediction_never_matches(self):
        assert not exact_match("", "")
        assert not exact_match("   ", "SELECT 1")

    def test_normalize_keeps_embedded_quotes(self):
        assert normalize_sql('SELECT "it\'s"') == "select 'it''s'"


class TestOrderByDetection:
    def test_top_level(self):
        assert has_top_level_order_by("SELECT a FROM t ORDER BY a DESC")

    def test_subquery_only(self):
        assert not has_top_level_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)")

    def test_inside_a_string(self):
        assert not has_top_level_order_by("SELECT a FROM t WHERE b = 'order by'")

    def test_absent(self):
        assert not has_top_level_order_by("SELECT a FROM t")


class TestRowsMatch:
    def test_multiset_ignores_order(self):
        assert rows_match([(1,), (2,)], [(2,), (1,)])

    def test_multiset_counts_duplicates(self):
        assert not rows_match([(1,), (1,)], [(1,)])

    def test_ordered_compare_respects_order(self):
        assert not rows_match([(1,), (2,)], [(2,), (1,)], ordered=True)
        assert rows_match([(1,), (2,)], [(1,), (2,)], ordered=True)

    def test_int_and_float_are_equal(self):
        assert rows_match([(1,)], [(1.0,)])

    def test_rounds_float_noise(self):
        assert rows_match([(0.1 + 0.2,)], [(0.3,)])

    def test_string_is_not_a_number(self):
        assert not rows_match([("5",)], [(5,)])

    def test_none_is_handled(self):
        assert rows_match([(None, "a")], [(None, "a")])
        assert not rows_match([(None,)], [(0,)])

    def test_column_order_matters(self):
        assert not rows_match([(1, "a")], [("a", 1)])


class TestSandbox:
    def test_reads_schema(self):
        with SandboxDatabase(SCHEMA) as db:
            assert db.tables() == {
                "t": [("name", "VARCHAR"), ("city", "VARCHAR"), ("age", "INTEGER")]
            }

    def test_reads_multiple_tables(self):
        with SandboxDatabase(JOIN_SCHEMA) as db:
            assert list(db.tables()) == ["a", "b"]

    def test_invalid_schema_raises(self):
        with pytest.raises(sqlite3.Error):
            SandboxDatabase("CREATE TABLE (")

    @pytest.mark.parametrize(
        "statement",
        [
            "DROP TABLE t",
            "DELETE FROM t",
            "INSERT INTO t VALUES ('a', 'b', 1)",
            "UPDATE t SET age = 1",
            "CREATE TABLE other (x INTEGER)",
            "PRAGMA table_info(t)",
            "ATTACH DATABASE 'other.db' AS other",
            "SELECT 1; DROP TABLE t",
            "SELECT load_extension('evil')",
        ],
    )
    def test_query_blocks_anything_but_reads(self, statement):
        with SandboxDatabase(SCHEMA) as db:
            result = db.query(statement)
            assert not result.ok
            assert "t" in db.tables()

    def test_attach_cannot_create_a_file(self, tmp_path):
        target = tmp_path / "escape.db"
        with SandboxDatabase(SCHEMA) as db:
            assert not db.query(f"ATTACH DATABASE '{target}' AS other").ok
        with pytest.raises(sqlite3.Error):
            SandboxDatabase(f"ATTACH DATABASE '{target}' AS other")
        assert not target.exists()

    @pytest.mark.parametrize("statement", ["", "   ", "-- only a comment"])
    def test_non_queries_are_invalid(self, statement):
        with SandboxDatabase(SCHEMA) as db:
            assert not db.query(statement).ok

    def test_runaway_query_times_out(self):
        runaway = (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT COUNT(*) FROM c"
        )
        with SandboxDatabase(SCHEMA) as db:
            assert not db.query(runaway, timeout_s=0.1).ok

    def test_bounded_recursive_query_is_allowed(self):
        bounded = (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 3) "
            "SELECT COUNT(*) FROM c"
        )
        with SandboxDatabase(SCHEMA) as db:
            assert db.query(bounded).rows == [(3,)]

    def test_row_cap(self):
        with SandboxDatabase(SCHEMA) as db:
            db.populate("SELECT 1", "SELECT 1", seed=0, rows_per_table=10)
            assert not db.query("SELECT * FROM t AS x, t AS y", max_rows=50).ok

    def test_double_quoted_strings_work_as_literals(self):
        with SandboxDatabase(SCHEMA) as db:
            assert db.query('SELECT name FROM t WHERE city = "Paris"').ok


class TestBindings:
    def test_extracts_each_predicate_form(self):
        sql = (
            "SELECT a FROM t WHERE b = 'x' AND c > 5 AND d IN (1, 2) "
            "AND e BETWEEN 3 AND 9 AND f LIKE '%foo%' AND g != 'y' AND h < 4"
        )
        satisfying = extract_bindings(sql).satisfying
        assert satisfying["b"] == ["x"]
        assert satisfying["c"] == [6]
        assert satisfying["d"] == [1, 2]
        assert satisfying["e"] == [3, 9]
        assert satisfying["f"] == ["foo"]
        assert satisfying["g"] == ["y_other"]
        assert satisfying["h"] == [3]

    def test_includes_values_around_the_boundary(self):
        assert extract_bindings("SELECT a FROM t WHERE c > 5").boundary["c"] == [4, 5, 6]

    def test_strips_table_alias_and_lowercases(self):
        assert extract_bindings("SELECT a FROM t AS x WHERE x.City = 'Rome'").satisfying == {
            "city": ["Rome"]
        }

    def test_join_condition_is_not_a_literal(self):
        assert extract_bindings("SELECT 1 FROM a JOIN b ON a.id = b.id").satisfying == {}

    def test_negative_number(self):
        assert extract_bindings("SELECT a FROM t WHERE c = -3").satisfying["c"] == [-3]

    def test_escaped_quote(self):
        assert extract_bindings("SELECT a FROM t WHERE b = 'it''s'").satisfying["b"] == ["it's"]

    def test_not_like_avoids_the_pattern(self):
        assert extract_bindings("SELECT a FROM t WHERE b NOT LIKE '%x%'").satisfying["b"] == [
            "zzz_other"
        ]


class TestPopulate:
    def test_writes_requested_rows(self):
        with SandboxDatabase(SCHEMA) as db:
            db.populate("SELECT 1", "SELECT 1", seed=0, rows_per_table=20)
            assert db.query("SELECT COUNT(*) FROM t").rows == [(20,)]

    def test_anchor_row_satisfies_all_predicates_together(self):
        gold = "SELECT name FROM t WHERE age > 56 AND city = 'Paris'"
        with SandboxDatabase(SCHEMA) as db:
            db.populate(gold, gold, seed=0, rows_per_table=5)
            assert db.query(gold).rows

    def test_anchor_rows_join_across_tables(self):
        gold = "SELECT a.name FROM a JOIN b ON a.id = b.id WHERE b.city = 'Paris'"
        with SandboxDatabase(JOIN_SCHEMA) as db:
            db.populate(gold, gold, seed=0, rows_per_table=5)
            assert db.query(gold).rows

    def test_numeric_predicate_on_text_column(self):
        schema = "CREATE TABLE w (week VARCHAR, name VARCHAR)"
        gold = "SELECT name FROM w WHERE week > 5"
        with SandboxDatabase(schema) as db:
            db.populate(gold, gold, seed=0, rows_per_table=5)
            assert db.query(gold).rows

    def test_primary_key_collisions_do_not_fail(self):
        schema = "CREATE TABLE k (id INTEGER PRIMARY KEY, name VARCHAR)"
        with SandboxDatabase(schema) as db:
            db.populate("SELECT 1", "SELECT 1", seed=0, rows_per_table=20)
            assert db.query("SELECT COUNT(*) FROM k").ok

    def test_same_seed_gives_same_rows(self):
        gold = "SELECT name FROM t WHERE age > 3"

        def rows(seed):
            with SandboxDatabase(SCHEMA) as db:
                db.populate(gold, gold, seed=seed, rows_per_table=20)
                return db.query("SELECT * FROM t").rows

        assert rows(1) == rows(1)
        assert rows(1) != rows(2)


class TestCompareQueries:
    def test_identical_queries_match(self):
        sql = "SELECT name FROM t WHERE age > 56"
        result = compare_queries(sql, sql, SCHEMA)
        assert result.gold_valid and result.pred_valid
        assert result.exact_match and result.exec_match and result.discriminative

    def test_equivalent_queries_match_without_exact_match(self):
        result = compare_queries(
            "SELECT COUNT(*) FROM t WHERE 56 < age", "SELECT COUNT(*) FROM t WHERE age > 56", SCHEMA
        )
        assert result.exec_match and not result.exact_match

    def test_alias_does_not_change_the_result(self):
        result = compare_queries("SELECT T1.name FROM t AS T1", "SELECT name FROM t", SCHEMA)
        assert result.exec_match and not result.exact_match

    def test_empty_tables_alone_would_accept_a_wrong_query(self):
        result = compare_queries(
            "SELECT age FROM t WHERE age < 3", "SELECT name FROM t WHERE age > 5", SCHEMA
        )
        assert result.exec_match_empty
        assert not result.exec_match

    def test_off_by_one_comparison_is_caught(self):
        result = compare_queries(
            "SELECT age FROM t WHERE age >= 56", "SELECT age FROM t WHERE age > 56", SCHEMA
        )
        assert not result.exec_match

    def test_wrong_column_is_caught(self):
        assert not compare_queries("SELECT age FROM t", "SELECT name FROM t", SCHEMA).exec_match

    def test_wrong_filter_value_is_caught(self):
        result = compare_queries(
            "SELECT city FROM t WHERE city = 'Rome'",
            "SELECT city FROM t WHERE city = 'Paris'",
            SCHEMA,
        )
        assert not result.exec_match

    def test_literal_case_is_caught(self):
        result = compare_queries(
            "SELECT city FROM t WHERE city = 'paris'",
            "SELECT city FROM t WHERE city = 'Paris'",
            SCHEMA,
        )
        assert not result.exec_match

    def test_quote_style_does_not_matter(self):
        result = compare_queries(
            "SELECT name FROM t WHERE city = 'Paris'",
            'SELECT name FROM t WHERE city = "Paris"',
            SCHEMA,
        )
        assert result.exec_match

    def test_missing_distinct_is_caught(self):
        assert not compare_queries(
            "SELECT city FROM t", "SELECT DISTINCT city FROM t", SCHEMA
        ).exec_match

    def test_wrong_aggregate_is_caught(self):
        assert not compare_queries(
            "SELECT MIN(age) FROM t", "SELECT MAX(age) FROM t", SCHEMA
        ).exec_match

    def test_extra_column_is_caught(self):
        assert not compare_queries(
            "SELECT name, age FROM t", "SELECT name FROM t", SCHEMA
        ).exec_match

    def test_wrong_sort_direction_is_caught(self):
        assert not compare_queries(
            "SELECT age FROM t ORDER BY age DESC", "SELECT age FROM t ORDER BY age", SCHEMA
        ).exec_match

    def test_unneeded_order_by_is_accepted(self):
        assert compare_queries(
            "SELECT name FROM t ORDER BY age", "SELECT name FROM t", SCHEMA
        ).exec_match

    def test_count_star_equals_count_column(self):
        assert compare_queries(
            "SELECT COUNT(name) FROM t", "SELECT COUNT(*) FROM t", SCHEMA
        ).exec_match

    def test_invalid_prediction(self):
        result = compare_queries("SELECT missing FROM t", "SELECT name FROM t", SCHEMA)
        assert result.gold_valid and not result.pred_valid and not result.exec_match
        assert result.error

    def test_prose_prediction_is_invalid(self):
        result = compare_queries("I cannot answer that.", "SELECT name FROM t", SCHEMA)
        assert not result.pred_valid

    def test_empty_prediction_is_invalid(self):
        result = compare_queries("", "SELECT name FROM t WHERE age > 90", SCHEMA)
        assert not result.pred_valid and not result.exec_match

    def test_destructive_prediction_is_invalid(self):
        result = compare_queries("DROP TABLE t", "SELECT name FROM t", SCHEMA)
        assert not result.pred_valid and not result.exec_match

    def test_invalid_gold_is_flagged_for_exclusion(self):
        result = compare_queries("SELECT name FROM t", "SELECT missing FROM t", SCHEMA)
        assert not result.gold_valid

    def test_invalid_schema_is_flagged_for_exclusion(self):
        result = compare_queries("SELECT 1", "SELECT 1", "CREATE TABLE (")
        assert not result.gold_valid and not result.exec_match

    def test_join_query(self):
        gold = "SELECT a.name FROM a JOIN b ON a.id = b.id WHERE b.city = 'Paris'"
        result = compare_queries(gold, gold, JOIN_SCHEMA)
        assert result.exec_match and result.discriminative

    def test_is_deterministic(self):
        pred = "SELECT name FROM t WHERE age > 3"
        gold = "SELECT name FROM t WHERE age > 4"
        assert compare_queries(pred, gold, SCHEMA, seed=7) == compare_queries(
            pred, gold, SCHEMA, seed=7
        )


class TestGoldIsUsable:
    def test_valid_gold(self):
        assert gold_is_usable(SCHEMA, "SELECT name FROM t")

    def test_unknown_column(self):
        assert not gold_is_usable(SCHEMA, "SELECT missing FROM t")

    def test_unknown_table(self):
        assert not gold_is_usable(SCHEMA, "SELECT name FROM other")


class TestSummarize:
    @staticmethod
    def score(gold_valid=True, pred_valid=True, exact=False, match=False, empty=True, disc=True):
        return {
            "gold_valid": gold_valid,
            "pred_valid": pred_valid,
            "exact_match": exact,
            "exec_match": match,
            "exec_match_empty": empty,
            "discriminative": disc,
        }

    def test_rates_use_only_valid_gold(self):
        summary = summarize_scores(
            [
                self.score(exact=True, match=True),
                self.score(match=True),
                self.score(pred_valid=False, empty=False),
                self.score(pred_valid=False, empty=False),
                self.score(gold_valid=False, exact=True, match=True),
            ]
        )
        assert summary["n_examples"] == 5
        assert summary["n_scored"] == 4
        assert summary["n_gold_invalid"] == 1
        assert summary["exec_accuracy"] == pytest.approx(0.5)
        assert summary["exact_match"] == pytest.approx(0.25)
        assert summary["valid_sql_rate"] == pytest.approx(0.5)
        assert summary["exec_accuracy_empty_tables"] == pytest.approx(0.5)

    def test_handles_no_examples(self):
        assert summarize_scores([])["exec_accuracy"] == 0.0
