# Chapter 11: `sql_eval.py` part 3: the safe sandbox

**Runs on:** your laptop.

## Model output can't be trusted

A language model is writing text, and you're about to run that text as code. It might produce:

- `DROP TABLE head`, which deletes data
- `ATTACH DATABASE '/some/path/file.db' AS x`, which creates files on your disk
- A query that never ends, freezing your whole evaluation
- A query that returns billions of rows, eating all your memory
- `SELECT load_extension('something')`, which tries to load outside code

It wouldn't be doing this out of malice. Models just write strange things. The rule is simple: **treat
model output like a stranger's USB stick.** A *sandbox* is a safe place where it can't hurt anything.

**Think of it like this:** a sandbox on a playground has walls. Kids can dig all they like, but the sand
stays in the box.

Your sandbox has four walls:

| Wall | Protects against | Tool |
|---|---|---|
| Lives only in memory | Touching real data | `sqlite3.connect(":memory:")` |
| A guard approving each action | Writing, deleting, attaching | An *authorizer* |
| A stopwatch | Queries that never end | A *progress handler* |
| A row limit | Gigantic results | `fetchmany` |

## How the authorizer works

SQLite lets you register a function that gets asked "may I do this?" before each small action. It
answers *OK* or *DENY*.

**Try it.** Make `labs/lab_guard.py`:

```python
import sqlite3

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE t (a INTEGER)")


def guard(action, arg1, arg2, database, trigger):
    print("asked:", action, arg1, arg2)
    if action == sqlite3.SQLITE_DROP_TABLE:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


conn.set_authorizer(guard)
print(conn.execute("SELECT a FROM t").fetchall())
try:
    conn.execute("DROP TABLE t")
except sqlite3.Error as exc:
    print(type(exc).__name__, exc)
```

Run it with `python -m labs.lab_guard`. You'll see the guard being asked about each small step, and then
`DROP TABLE` gets refused with a `DatabaseError`, `not authorized`.

The action numbers are constants. `sqlite3.SQLITE_SELECT` means "run a SELECT", and `sqlite3.SQLITE_READ`
means "read this column". `sqlite3.SQLITE_FUNCTION` means "call a function". `arg2` then holds the
function's name.

## Build it: the guard

Add to `src/sql_eval.py`:

```python
class _Guard:
    """SQLite authorizer: 'setup' builds the schema, 'query' permits reads only."""

    def __init__(self) -> None:
        self.mode = "setup"

    def __call__(self, action, arg1, arg2, database, trigger) -> int:
        if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        if self.mode == "query":
            return sqlite3.SQLITE_OK if action in _READ_ONLY_ACTIONS else sqlite3.SQLITE_DENY
        if self.mode == "setup" and action == sqlite3.SQLITE_PRAGMA:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
```

It's a class with `__call__`, so the object can be used as a function, and it can also remember
something: its `mode`. Think of a guard with three moods.

| Mode | When | What's allowed |
|---|---|---|
| `"setup"` | Creating tables and inserting rows | Nearly anything, but not `PRAGMA` |
| `"query"` | Running model SQL | Only the four read actions |
| `"internal"` | The judge reading table info | Also `PRAGMA` |

`ATTACH`, `DETACH` and `load_extension` are refused in every mode.

Why is `PRAGMA` denied during setup? Because the `context` text is also data from outside, and setup is
when it runs. `PRAGMA` could change database settings. Only the judge's own code, running in `"internal"`
mode, needs it.

`_READ_ONLY_ACTIONS`, from the top of the file, holds `SELECT`, `READ`, `FUNCTION` and `RECURSIVE`. That
last one allows `WITH RECURSIVE` queries. `getattr(sqlite3, "SQLITE_RECURSIVE", 33)` uses the constant
if the Python version has it, and otherwise the known number, 33.

## Build it: the result object

```python
@dataclass(frozen=True)
class ExecResult:
    ok: bool
    rows: list[tuple] | None = None
    error: str | None = None
```

A small box holding the outcome of running a query. It never raises an exception for a bad query.
Failure is just a normal value here, because wrong SQL is a normal, expected thing.

## Build it: the database

```python
class SandboxDatabase:
    """In-memory database for one schema. Raises sqlite3.Error if the schema is invalid."""

    def __init__(self, context: str) -> None:
        self.conn = sqlite3.connect(":memory:", isolation_level=None)
        self.guard = _Guard()
        self.conn.set_authorizer(self.guard)
        self._configure()
        self.conn.executescript(context)

    def _configure(self) -> None:
        # The dataset writes string literals in double quotes, so keep that SQLite
        # behaviour on even when a build disables it by default (Python 3.12+ API).
        if hasattr(self.conn, "setconfig"):
            for name in ("SQLITE_DBCONFIG_DQS_DML", "SQLITE_DBCONFIG_DQS_DDL"):
                option = getattr(sqlite3, name, None)
                if option is not None:
                    self.conn.setconfig(option, True)
        if hasattr(self.conn, "setlimit"):
            self.conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 5_000_000)
            self.conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)

    def __enter__(self) -> SandboxDatabase:
        return self

    def __exit__(self, *exc_info) -> None:
        self.conn.close()
```

**`__init__`** opens the database, installs the guard, sets its options, and then runs the `CREATE TABLE`
statements. The guard goes on *before* the schema runs. If the schema is broken, `executescript` raises
a `sqlite3.Error`.

`isolation_level=None` turns off Python's automatic transaction handling. Every statement takes effect
straight away, which keeps things simple here.

**`_configure`** sets two groups of things, both guarded with `hasattr` so they're skipped on older
Python versions:

- **DQS** ("double-quoted strings"), from Trap 2 in Chapter 7. This keeps `WHERE city = "Paris"` working.
- **Limits.** The longest allowed string is 5 MB, so a query can't build huge values, and zero attached
  databases are allowed. That's a second layer of defence behind the guard.

**`__enter__` and `__exit__`** make the `with` statement work, so the connection always closes:

```python
with SandboxDatabase(schema) as db:
    ...
```

## Build it: reading the schema

```python
    def tables(self) -> dict[str, list[tuple[str, str]]]:
        self.guard.mode = "internal"
        try:
            names = [
                row[0]
                for row in self.conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
                )
            ]
            return {
                name: [
                    (row[1], row[2])
                    for row in self.conn.execute(
                        f"PRAGMA table_info({_quote_identifier(name)})"
                    ).fetchall()
                ]
                for name in names
            }
        finally:
            self.guard.mode = "setup"
```

These lines stay inside the class, so keep the indentation.

It uses what you learned in Chapter 7. It reads table names from `sqlite_master`, skipping SQLite's own
internal `sqlite_...` tables. For each one, `PRAGMA table_info` gives the columns. The result looks like:

```python
{"t": [("name", "VARCHAR"), ("city", "VARCHAR"), ("age", "INTEGER")]}
```

The `try / finally` makes sure the guard goes back to `"setup"`, even if something fails.

## Build it: filling the tables

```python
    def populate(self, gold_sql: str, pred_sql: str, *, seed: Any, rows_per_table: int) -> None:
        rng = random.Random(str(seed))
        gold = extract_bindings(gold_sql)
        pred = extract_bindings(pred_sql)
        boundary: dict[str, list[Any]] = {}
        for bindings in (gold, pred):
            for source in (bindings.boundary, bindings.satisfying):
                for column, values in source.items():
                    _extend_unique(boundary.setdefault(column, []), values)
        strings = [*gold.strings, *pred.strings]

        for table, columns in self.tables().items():
            rows = [_anchor_row(columns, gold), _anchor_row(columns, pred)]
            while len(rows) < rows_per_table:
                rows.append(_random_row(columns, boundary, strings, rng))
            column_list = ", ".join(_quote_identifier(name) for name, _ in columns)
            placeholders = ", ".join("?" for _ in columns)
            self.conn.executemany(
                f"INSERT OR IGNORE INTO {_quote_identifier(table)} ({column_list}) "
                f"VALUES ({placeholders})",
                rows,
            )
```

All of Chapter 10 comes together here:

1. Make a private random generator from the seed.
2. Collect bindings from **both** queries. This is important. If only the gold query's values were used,
   a prediction with a wrong filter like `city = 'Rome'` would never see a `'Rome'` row, and wouldn't get
   a chance to return something different.
3. For each table, start with one anchor row per query, and add random rows up to the target.
4. Insert them, with `?` placeholders and quoted names.

`INSERT OR IGNORE` handles `PRIMARY KEY` collisions (Chapter 7) by skipping them. So a table with a
primary key may end up with fewer rows than requested.

## Build it: running a query

```python
    def query(self, sql: str, *, timeout_s: float = 2.0, max_rows: int = 10_000) -> ExecResult:
        if not sql or not sql.strip():
            return ExecResult(ok=False, error="empty query")
        deadline = time.monotonic() + timeout_s
        self.guard.mode = "query"
        self.conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        cursor = None
        try:
            cursor = self.conn.execute(sql)
            if cursor.description is None:
                return ExecResult(ok=False, error="statement returned no result set")
            rows = cursor.fetchmany(max_rows + 1)
        except _RUNTIME_ERRORS as exc:
            return ExecResult(ok=False, error=f"{type(exc).__name__}: {exc}")
        finally:
            if cursor is not None:
                cursor.close()
            self.conn.set_progress_handler(None, 0)
            self.guard.mode = "setup"
        if len(rows) > max_rows:
            return ExecResult(ok=False, error=f"result exceeds {max_rows} rows")
        return ExecResult(ok=True, rows=rows)
```

Line by line:

- **Empty SQL** fails at once.
- **`set_progress_handler(function, 10_000)`** tells SQLite to call the function every 10,000 internal
  steps. If it returns something true, SQLite stops the query. This is the stopwatch.
- **`self.conn.execute(sql)`** can raise several kinds of error, and all of them get caught. `execute`
  refuses multiple statements, so `SELECT 1; DROP TABLE t` fails right there.
- **`cursor.description is None`** catches anything that isn't a query, like a lone comment.
- **`fetchmany(max_rows + 1)`** asks for one row more than the limit. If it gets that extra row, the
  result is too large. Clever, and it never loads more than the limit plus one.
- **`finally`** always cleans up: close the cursor, remove the stopwatch, put the guard back.

`_RUNTIME_ERRORS`, defined at the top, is `(sqlite3.Error, sqlite3.Warning, ValueError, OverflowError)`.
Python may raise any of those for odd SQL, depending on its version.

You can't try this yet, because the file isn't finished. The lab at the end of this chapter covers it.

## Build it: the final score for one prediction

```python
@dataclass(frozen=True)
class Comparison:
    gold_valid: bool
    pred_valid: bool
    exact_match: bool
    exec_match: bool
    exec_match_empty: bool
    discriminative: bool
    error: str | None = None
```

Every result for one example:

| Field | Meaning |
|---|---|
| `gold_valid` | The dataset's own answer runs. If not, this example isn't counted. |
| `pred_valid` | The model's SQL ran without errors |
| `exact_match` | The text matched after normalizing |
| `exec_match` | Same rows on all populated databases. **This is the main score.** |
| `exec_match_empty` | Same rows on empty tables. The inflated score, for comparison only. |
| `discriminative` | The gold query returned at least one row somewhere, so the test had teeth |
| `error` | What went wrong, if something did |

```python
def compare_queries(
    pred_sql: str,
    gold_sql: str,
    context: str,
    *,
    num_databases: int = 3,
    rows_per_table: int = 20,
    seed: int = 0,
    timeout_s: float = 2.0,
) -> Comparison:
    """Score one prediction. `exec_match` requires agreement on every populated database."""
    exact = exact_match(pred_sql, gold_sql)
    try:
        with SandboxDatabase(context) as db:
            gold_empty = db.query(gold_sql, timeout_s=timeout_s)
            pred_empty = db.query(pred_sql, timeout_s=timeout_s)
    except _RUNTIME_ERRORS as exc:
        return Comparison(False, False, exact, False, False, False, f"schema: {exc}")

    if not gold_empty.ok:
        return Comparison(
            False, pred_empty.ok, exact, False, False, False, f"gold: {gold_empty.error}"
        )
    if not pred_empty.ok:
        return Comparison(True, False, exact, False, False, False, pred_empty.error)

    ordered = has_top_level_order_by(gold_sql)
    empty_match = rows_match(gold_empty.rows, pred_empty.rows, ordered=ordered)
    discriminative = False

    for index in range(num_databases):
        try:
            with SandboxDatabase(context) as db:
                db.populate(
                    gold_sql, pred_sql, seed=f"{seed}:{index}", rows_per_table=rows_per_table
                )
                gold_result = db.query(gold_sql, timeout_s=timeout_s)
                pred_result = db.query(pred_sql, timeout_s=timeout_s)
        except _RUNTIME_ERRORS as exc:
            return Comparison(True, True, exact, False, empty_match, False, f"populate: {exc}")
        if not gold_result.ok:
            return Comparison(
                False, True, exact, False, empty_match, False, f"gold: {gold_result.error}"
            )
        if not pred_result.ok:
            return Comparison(True, True, exact, False, empty_match, True, pred_result.error)
        discriminative = discriminative or bool(gold_result.rows)
        if not rows_match(gold_result.rows, pred_result.rows, ordered=ordered):
            return Comparison(True, True, exact, False, empty_match, True)

    return Comparison(True, True, exact, True, empty_match, discriminative)
```

The steps, in order:

1. **Score the text** with `exact_match`.
2. **Run both on empty tables.** This cheaply discovers whether each query even runs. A broken schema
   ends things here.
3. **If gold fails**, flag it. It's the dataset's fault, so it shouldn't count against the model.
4. **If pred fails**, the prediction is invalid. Done.
5. **Decide on ordering.** It depends on the *gold* query only. If gold has no `ORDER BY`, order doesn't
   count, and an unneeded `ORDER BY` in the prediction does no harm.
6. **For each seeded database:** build a new one, fill it, run both, compare. The first disagreement
   ends it with a fail.
7. **If they agree on all of them**, it's a pass.

## Build it: three small helpers

```python
def gold_is_usable(context: str, gold_sql: str) -> bool:
    """True if the gold query runs on its schema and agrees with itself on populated data."""
    comparison = compare_queries(gold_sql, gold_sql, context, num_databases=1)
    return comparison.gold_valid and comparison.exec_match


def comparison_to_dict(comparison: Comparison) -> dict[str, Any]:
    return asdict(comparison)


def summarize_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example scores. Examples whose gold query fails are not counted."""
    scored = [score for score in scores if score["gold_valid"]]
    total = len(scored)

    def rate(key: str) -> float:
        return sum(bool(score[key]) for score in scored) / total if total else 0.0

    return {
        "n_examples": len(scores),
        "n_scored": total,
        "n_gold_invalid": len(scores) - total,
        "exec_accuracy": rate("exec_match"),
        "exact_match": rate("exact_match"),
        "valid_sql_rate": rate("pred_valid"),
        "exec_accuracy_empty_tables": rate("exec_match_empty"),
        "discriminative_rate": rate("discriminative"),
    }
```

- **`gold_is_usable`** runs a query against itself. It's used in Chapter 22 to throw out dataset rows
  whose "correct" answer doesn't even run.
- **`comparison_to_dict`** turns the result into a dictionary, ready for JSON.
- **`summarize_scores`** turns a list of per-example results into percentages. Inside, `rate` counts how
  many are true, divides by the total, and avoids dividing by zero. Note that it only counts examples
  where the gold query is valid.

## Check it

The whole file is complete now.

```bash
diff src/sql_eval.py answer-key/src/sql_eval.py
```

Silence means they match.

**Try it.** Make `labs/lab_judge.py`:

```python
from src.sql_eval import SandboxDatabase, compare_queries

SCHEMA = "CREATE TABLE t (name VARCHAR, city VARCHAR, age INTEGER)"

print("--- look at invented rows")
gold = "SELECT name FROM t WHERE age > 56 AND city = 'Paris'"
with SandboxDatabase(SCHEMA) as db:
    print(db.tables())
    db.populate(gold, gold, seed=0, rows_per_table=8)
    for row in db.query("SELECT * FROM t").rows:
        print(row)
    print("gold finds:", db.query(gold).rows)

print("--- empty tables are fooled, populated tables are not")
wrong = "SELECT age FROM t WHERE age < 3"
right = "SELECT name FROM t WHERE age > 5"
print(compare_queries(wrong, right, SCHEMA))

print("--- different text, same meaning")
print(compare_queries(
    "SELECT COUNT(*) FROM t WHERE 56 < age",
    "SELECT COUNT(*) FROM t WHERE age > 56",
    SCHEMA,
))

print("--- off by one")
print(compare_queries(
    "SELECT age FROM t WHERE age >= 56",
    "SELECT age FROM t WHERE age > 56",
    SCHEMA,
))

print("--- attacks")
with SandboxDatabase(SCHEMA) as db:
    for attack in [
        "DROP TABLE t",
        "DELETE FROM t",
        "UPDATE t SET age = 1",
        "PRAGMA table_info(t)",
        "ATTACH DATABASE 'other.db' AS other",
        "SELECT 1; DROP TABLE t",
        "SELECT load_extension('evil')",
    ]:
        print(attack, "->", db.query(attack))
    print("table still there:", "t" in db.tables())

print("--- a query that would never end")
runaway = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
    "SELECT COUNT(*) FROM c"
)
with SandboxDatabase(SCHEMA) as db:
    print(db.query(runaway, timeout_s=0.1))
```

Run it with `python -m labs.lab_judge`.

What you should see:

- **Invented rows.** The first two rows are anchors, identical here since both queries are the same:
  `('1', 'Paris', 57)`. The rest vary. `gold finds:` isn't empty.
- **Fooled:** `exec_match_empty=True` but `exec_match=False`.
- **Same meaning:** `exec_match=True` while `exact_match=False`. The text differs, but both queries
  mean the same thing, so they count the same rows on every database.
- **Off by one:** `exec_match=False`. This one is guaranteed rather than lucky. The prediction's own
  anchor row has `age` of exactly 56, because that's the value that satisfies `age >= 56`. The prediction
  returns that row and the gold query doesn't.
- **Attacks:** every one gives `ok=False`, and the table is still there.
- **Never ending:** `ok=False`, with an `interrupted` error after about 0.1 seconds.

**Break it.** Each of these shows why a wall exists. Undo each one afterward.

1. In `query`, comment out the `set_progress_handler(lambda ...` line by putting `#` in front, and run
   the lab. The last query hangs forever. Press `Ctrl+C`.
2. In `_Guard.__call__`, change `SQLITE_DENY` to `SQLITE_OK` on the `query` mode line. Now `DROP TABLE t`
   runs and destroys the table, and `"t" in db.tables()` prints `False`.
3. In `populate`, change `rows = [_anchor_row(columns, gold), _anchor_row(columns, pred)]` to `rows = []`,
   and change `rows_per_table=8` to `rows_per_table=2` in the lab. The gold query now often finds nothing.
   That's what the anchors are for.

```bash
diff src/sql_eval.py answer-key/src/sql_eval.py
git add -A
git commit -m "Add the SQL sandbox and comparison"
git push
```

## You're done when

- [ ] You can name the four walls of the sandbox, and what each one stops.
- [ ] You can explain the three guard modes.
- [ ] You can explain why `populate` collects values from both queries.
- [ ] You can explain why `fetchmany(max_rows + 1)` asks for one extra row.
- [ ] You can explain what `discriminative` tells you.
- [ ] `diff src/sql_eval.py answer-key/src/sql_eval.py` prints nothing.

Next: [Chapter 12: Testing with pytest](12-pytest.md)
