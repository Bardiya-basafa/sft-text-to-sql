# Chapter 12: Testing with pytest

**Runs on:** your laptop.

## Why tests exist

You just ran a lab and read its output by eye. That works once. But every time you change the code, you'd
need to do it again, and eventually you'd miss something.

A *test* is a small program that checks your code and shouts if something's wrong. You write it once, and
it runs forever.

**Think of it like this:** a checklist a pilot runs before each flight. The pilot isn't stupid. A
checklist simply never forgets a step.

Your tests matter for an extra reason in this project. GPU time is limited, and a bug in scoring might
take an hour to show up on Colab. These tests take seconds and need no GPU, so the notebooks run them
first.

**Pytest** is the most popular testing tool for Python.

## Your first test

**Try it.** Create `tests/test_first.py`:

```python
def add(a, b):
    return a + b


def test_add_works():
    assert add(2, 3) == 5


def test_add_fails_on_purpose():
    assert add(2, 3) == 6
```

Run it:

```bash
python -m pytest tests/test_first.py
```

You'll see one pass and one failure. pytest shows you exactly what happened:

```text
>       assert add(2, 3) == 6
E       assert 5 == 6
```

The rules are simple:

- A file named `test_*.py` is a test file.
- A function named `test_*` is a test.
- `assert something` means "this must be true". If it's false, the test fails.

pytest finds them all by itself. Fix the failing test by changing `6` to `5`, and run it again.

## Useful ways to run pytest

```bash
python -m pytest                      # everything
python -m pytest tests/test_first.py  # one file
python -m pytest -v                   # verbose: list each test
python -m pytest -x                   # stop at the first failure
python -m pytest -k add               # only tests with "add" in the name
python -m pytest -k "not fails"       # everything except those
```

You run it as `python -m pytest` so it definitely uses your venv's Python.

## The features this project uses

**Try it.** Replace `tests/test_first.py` with this, read it, and run it:

```python
import pytest


def divide(a, b):
    if b == 0:
        raise ValueError("b must not be zero")
    return a / b


# 1. Group related tests in a class. The name must start with Test.
class TestDivide:
    def test_simple(self):
        assert divide(6, 2) == 3


# 2. Check that an error happens. match= checks the message, using a regex.
def test_zero_raises():
    with pytest.raises(ValueError, match="zero"):
        divide(1, 0)


# 3. Compare decimals without worrying about tiny rounding differences.
def test_approx():
    assert 0.1 + 0.2 == pytest.approx(0.3)
    assert 0.40 == pytest.approx(0.4038, abs=1e-2)


# 4. Run one test with many inputs.
@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(6, 2, 3), (9, 3, 3), (1, 2, 0.5)],
)
def test_many(a, b, expected):
    assert divide(a, b) == expected


# 5. tmp_path is a fresh temporary folder, deleted later. pytest provides it
#    because you asked for it by naming it as an argument. This is a "fixture".
def test_files(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == "hello"
```

Run with `-v`. Notice that `test_many` appears three times, once per input.

## Build it: test the judge

The real test file has 412 lines, so copying is fine here. Reading it is the point.

```bash
rm tests/test_first.py
cp answer-key/tests/test_sql_eval.py tests/test_sql_eval.py
python -m pytest tests/test_sql_eval.py
```

Remember the note at the very start of this tutorial: **these tests have never been run before.** You're
the first. Here's how to deal with a failure:

1. Run `diff src/sql_eval.py answer-key/src/sql_eval.py`.
2. If there are differences, fix your typing and run the tests again.
3. If there are no differences, you've found a real bug in the original. Send Claude the failing test's
   output.

## Read the tests

Open `tests/test_sql_eval.py`. Tests are also the best documentation there is, because they show what the
code is supposed to do, and they're checked by a machine. Here's what each group checks.

### `TestExactMatch`

The rules of Chapter 9, one by one: case and spacing are ignored, quote styles are the same, literal case
matters, different queries differ, and an empty prediction never matches.

### `TestOrderByDetection` and `TestRowsMatch`

Top-level `ORDER BY` versus a subquery's or a string's. Multisets versus ordered lists. `1` equals `1.0`.
`"5"` doesn't equal `5`.

### `TestSandbox`

The most important group. Look at how it's written:

```python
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
```

Each dangerous statement must fail, and the table must survive. Add a new attack idea to that list any time
one occurs to you. That's the beauty of `parametrize`.

`test_attach_cannot_create_a_file` checks the real world rather than an error message. It tries to attach
a file in `tmp_path`, and then confirms that the file doesn't exist.

`test_row_cap` joins a table to itself to multiply the rows and confirms the cap stops it.

### `TestBindings` and `TestPopulate`

The Chapter 10 logic. `test_anchor_row_satisfies_all_predicates_together` is the key one: the anchor row
really does make the gold query find something. `test_same_seed_gives_same_rows` shows reproducibility:
same seed, same rows; a different seed, different rows.

### `TestCompareQueries`

This group is the specification for the judge. Read these test names as a list of promises:

```text
test_identical_queries_match
test_equivalent_queries_match_without_exact_match
test_empty_tables_alone_would_accept_a_wrong_query
test_off_by_one_comparison_is_caught
test_wrong_column_is_caught
test_wrong_filter_value_is_caught
test_literal_case_is_caught
test_missing_distinct_is_caught
test_wrong_aggregate_is_caught
test_extra_column_is_caught
test_wrong_sort_direction_is_caught
test_unneeded_order_by_is_accepted
test_count_star_equals_count_column
test_destructive_prediction_is_invalid
```

`test_count_star_equals_count_column` deserves a look. It records a *known limitation* in code.
`COUNT(*)` and `COUNT(name)` differ when `name` has `NULL` values, but the invented rows contain no NULLs.
So the judge can't tell them apart. The test makes this explicit, and the README mentions it too. A test
that documents a weakness is more honest than pretending it isn't there.

### `TestGoldIsUsable` and `TestSummarize`

The helpers. `test_rates_use_only_valid_gold` confirms an example with a broken gold query is excluded
from the percentages.

Notice `@staticmethod def score(...)` inside `TestSummarize`. It's a helper for building test data, and it
isn't a test, because its name doesn't start with `test`.

## Break it: see a test catch a bug

Tests only earn their keep if they fail when the code is wrong.

**Try each of these.** Make the change, run `python -m pytest tests/test_sql_eval.py`, read which test
fails, then undo it.

1. In `_values_for`, change `satisfying = literal + 1` to `satisfying = literal`.
2. In `rows_match`, change `Counter(gold) == Counter(pred)` to `set(gold) == set(pred)`.
3. In `has_top_level_order_by`, remove the `depth == 0` condition.
4. In `_Guard.__call__`, delete the two lines that refuse `ATTACH` and `DETACH`.

Before you run each one, guess which tests will fail.

Number 4 is a surprise: by my reading, **no test should fail.** `_configure` also sets the limit on
attached databases to 0, so `ATTACH` is still refused by a second, independent wall. That's called
*defence in depth*: one mistake doesn't open the door. To see the wall fall, also delete the
`SQLITE_LIMIT_ATTACHED` line and run the tests again.

Afterwards, run this to confirm you've undone everything:

```bash
diff src/sql_eval.py answer-key/src/sql_eval.py
```

## How the tests find `src`

`from src.sql_eval import ...` works because of `pythonpath = ["."]` in `pyproject.toml`, from Chapter 5.

**Break it.** Temporarily rename the file and see what happens:

```bash
mv pyproject.toml pyproject.toml.off
pytest tests/test_sql_eval.py
mv pyproject.toml.off pyproject.toml
```

Plain `pytest` without the config can't find `src`, so you get a `ModuleNotFoundError`. (`python -m pytest`
adds the current folder by itself, which is why that habit is so forgiving.)

## Check it

```bash
python -m pytest
git add -A
git commit -m "Add the SQL evaluation tests"
git push
```

## You're done when

- [ ] All tests in `tests/test_sql_eval.py` pass, or you've reported the failures to Claude.
- [ ] You can write a test using `pytest.raises`.
- [ ] You can write a test using `parametrize`.
- [ ] You can explain what `tmp_path` is.
- [ ] You've seen at least three of the "Break it" bugs get caught.
- [ ] You can explain why the tests run before anything uses a GPU.

Part 2 is finished. You've built a complete, tested SQL judge with no AI in it. Next, the AI.

Next: [Chapter 13: What an LLM is, and the Hugging Face Hub](13-llm-and-hub.md)
