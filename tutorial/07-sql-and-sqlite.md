# Chapter 7: SQL and SQLite from zero

**Runs on:** your laptop.

Your model's whole job is to write SQL. You can't judge its work if you can't read it.

## What a database is

A database holds information in *tables*. A table is like a spreadsheet: each *column* has a name, and
each *row* is one record.

```text
people
+------+-------+-----+
| name | city  | age |
+------+-------+-----+
| Ann  | Paris |  30 |
| Bob  | Rome  |  60 |
| Cid  | Paris |  70 |
| Dee  | Oslo  |  25 |
+------+-------+-----+
```

**SQL** (Structured Query Language) is the language for asking a database questions. A question is
called a *query*. You describe the answer you want, and the database works out how to find it.

**SQLite** is a small database that comes built into Python. No server and no installation. It can
even live entirely in memory and disappear when you're done, and that's exactly what the judge will
use.

## Your lab

**Try it.** Make `labs/lab_sql.py` in your project:

```python
import sqlite3

conn = sqlite3.connect(":memory:")   # a database that lives in memory

conn.execute("CREATE TABLE people (name VARCHAR, city VARCHAR, age INTEGER)")
conn.executemany(
    "INSERT INTO people VALUES (?, ?, ?)",
    [("Ann", "Paris", 30), ("Bob", "Rome", 60), ("Cid", "Paris", 70), ("Dee", "Oslo", 25)],
)
conn.execute("CREATE TABLE cities (city VARCHAR, country VARCHAR)")
conn.executemany(
    "INSERT INTO cities VALUES (?, ?)",
    [("Paris", "France"), ("Rome", "Italy")],
)


def show(sql):
    print(sql)
    print("  ->", conn.execute(sql).fetchall())


show("SELECT name FROM people")
```

Run it:

```bash
python -m labs.lab_sql
```

You should see:

```text
SELECT name FROM people
  -> [('Ann',), ('Bob',), ('Cid',), ('Dee',)]
```

Results come back as a list of tuples: one tuple per row.

In the rest of this chapter, add each `show(...)` line to the bottom of the file and run it again.
SQL keywords aren't case-sensitive, but writing them in capitals is the tradition.

## Python's sqlite3 in 60 seconds

| Code | What it does |
|---|---|
| `sqlite3.connect(":memory:")` | Opens a database in memory |
| `conn.execute(sql)` | Runs one statement and gives you a *cursor* |
| `cursor.fetchall()` | Gets all the rows from that cursor |
| `cursor.fetchmany(n)` | Gets up to `n` rows |
| `cursor.description` | Column information, or `None` if the statement returned no rows |
| `conn.executemany(sql, rows)` | Runs a statement once per row |
| `conn.executescript(text)` | Runs several statements separated by `;` |
| `conn.close()` | Closes it |

The `?` marks are *placeholders*. You give values separately, and SQLite handles them safely. Never
build SQL by pasting values into a string, because a value containing `'` would break the query, or
worse, change its meaning.

## SELECT: choosing columns

```python
show("SELECT name, age FROM people")
show("SELECT * FROM people")           # * means every column
```

## WHERE: choosing rows

```python
show("SELECT name FROM people WHERE age > 56")
# -> [('Bob',), ('Cid',)]
show("SELECT name FROM people WHERE city = 'Paris'")
# -> [('Ann',), ('Cid',)]
show("SELECT name FROM people WHERE age > 56 AND city = 'Paris'")
# -> [('Cid',)]
show("SELECT name FROM people WHERE city = 'Rome' OR city = 'Oslo'")
# -> [('Bob',), ('Dee',)]
show("SELECT name FROM people WHERE NOT city = 'Paris'")
# -> [('Bob',), ('Dee',)]
```

Comparisons: `=`, `!=` (or `<>`), `<`, `<=`, `>`, `>=`.

Text goes in single quotes. Numbers don't get quotes.

Three helpers that show up in nearly every dataset query:

```python
show("SELECT name FROM people WHERE city IN ('Rome', 'Oslo')")
# -> [('Bob',), ('Dee',)]
show("SELECT name FROM people WHERE age BETWEEN 25 AND 30")
# -> [('Ann',), ('Dee',)]        includes both ends
show("SELECT name FROM people WHERE city LIKE 'P%'")
# -> [('Ann',), ('Cid',)]        % means any run of characters
show("SELECT name FROM people WHERE name LIKE '_ob'")
# -> [('Bob',)]                  _ means exactly one character
```

## Calculating: aggregates

These squash many rows into one answer.

```python
show("SELECT COUNT(*) FROM people")
# -> [(4,)]
show("SELECT COUNT(*) FROM people WHERE age > 56")
# -> [(2,)]
show("SELECT MIN(age), MAX(age), AVG(age), SUM(age) FROM people")
# -> [(25, 70, 46.25, 185)]
show("SELECT DISTINCT city FROM people")
# -> three rows, one each for Paris, Rome, Oslo, in some order
show("SELECT COUNT(DISTINCT city) FROM people")
# -> [(3,)]
```

## GROUP BY: one answer per group

```python
show("SELECT city, COUNT(*) FROM people GROUP BY city")
# -> Oslo 1, Paris 2, Rome 1
show("SELECT city, AVG(age) FROM people GROUP BY city")
# -> Oslo 25.0, Paris 50.0, Rome 60.0
show("SELECT city FROM people GROUP BY city HAVING COUNT(*) > 1")
# -> [('Paris',)]
```

`WHERE` filters rows before grouping. `HAVING` filters groups after.

## ORDER BY and LIMIT

```python
show("SELECT name FROM people ORDER BY age")
# -> Dee, Ann, Bob, Cid
show("SELECT name FROM people ORDER BY age DESC")
# -> Cid, Bob, Ann, Dee
show("SELECT name FROM people ORDER BY age DESC LIMIT 1")
# -> [('Cid',)]
```

**An important rule for your judge:** without `ORDER BY`, a database may return rows in any order. So
when comparing a model's answer to the correct one, order only counts if the correct query asked for
an order.

## JOIN: combining tables

```python
show("""
    SELECT p.name, c.country
    FROM people AS p
    JOIN cities AS c ON p.city = c.city
""")
# -> Ann France, Bob Italy, Cid France
```

`AS p` gives a table a nickname. `JOIN ... ON` pairs rows wherever the condition is true. Dee is
missing, because Oslo isn't in `cities`.

The dataset's answers use this style a lot: `SELECT T1.name FROM a AS T1 JOIN b AS T2 ON T1.id = T2.id`.

## Queries inside queries

```python
show("SELECT name FROM people WHERE age > (SELECT AVG(age) FROM people)")
# -> [('Bob',), ('Cid',)]

show("""
    WITH old AS (SELECT * FROM people WHERE age > 56)
    SELECT COUNT(*) FROM old
""")
# -> [(2,)]
```

`WITH` names a temporary result, to keep a query readable. That's why `extract_sql` in Chapter 15
treats both `SELECT` and `WITH` as the start of a query.

## Creating and changing data

These make changes rather than asking questions.

```python
conn.execute("INSERT INTO people VALUES ('Eve', 'Rome', 41)")
conn.execute("UPDATE people SET age = 42 WHERE name = 'Eve'")
show("SELECT * FROM people WHERE name = 'Eve'")
# -> [('Eve', 'Rome', 42)]
conn.execute("DELETE FROM people WHERE name = 'Eve'")
```

`DROP TABLE people` would delete the entire table. Keep that in mind: a model's output is untrusted
text, and it could say anything. Chapter 11 builds the guard.

### PRIMARY KEY and INSERT OR IGNORE

A `PRIMARY KEY` column can't hold the same value twice.

```python
conn.execute("CREATE TABLE k (id INTEGER PRIMARY KEY, name VARCHAR)")
conn.execute("INSERT INTO k VALUES (1, 'a')")
try:
    conn.execute("INSERT INTO k VALUES (1, 'b')")
except sqlite3.IntegrityError as exc:
    print("error:", exc)
conn.execute("INSERT OR IGNORE INTO k VALUES (1, 'b')")   # no error, row skipped
show("SELECT * FROM k")
# -> [(1, 'a')]
```

You'll need `INSERT OR IGNORE` when inventing fake rows, because random values can collide.

## How to ask SQLite about itself

Every database has a hidden table, `sqlite_master`, listing what exists.

```python
show("SELECT name FROM sqlite_master WHERE type = 'table'")
# -> people, cities, k

show("PRAGMA table_info(people)")
# -> [(0, 'name', 'VARCHAR', 0, None, 0), (1, 'city', 'VARCHAR', 0, None, 0), (2, 'age', 'INTEGER', 0, None, 0)]
```

`PRAGMA` is a special SQLite command for settings and information. Each row in `table_info` gives the
position, name, declared type, and more. So `row[1]` is the name and `row[2]` is the type. The judge
reads a schema this way.

## Two traps in SQLite

### Trap 1: types are a suggestion

In most databases, a column's type is a strict rule. In SQLite it's more of a preference, called
*affinity*. A column declared `VARCHAR` prefers text, and converts what you give it.

```python
conn.execute("CREATE TABLE w (week VARCHAR)")
conn.executemany("INSERT INTO w VALUES (?)", [(5,), (10,)])
show("SELECT week, typeof(week) FROM w")
# -> [('5', 'text'), ('10', 'text')]
show("SELECT week FROM w WHERE week > 3")
# -> [('5',)]
```

Look at that second result. `10 > 3`, but SQLite compared them as *text*, and alphabetically `'10'`
comes before `'3'`. In the dataset, many number-looking columns are declared `VARCHAR`, so your fake
rows need to deal with this.

SQLite decides affinity from the words in the declared type, in this order:

| The declared type contains | Affinity |
|---|---|
| `INT` | INTEGER |
| `CHAR`, `CLOB` or `TEXT` | TEXT |
| `BLOB`, or no type at all | BLOB |
| `REAL`, `FLOA` or `DOUB` | REAL |
| Anything else | NUMERIC |

### Trap 2: double quotes

Standard SQL uses single quotes for text, and double quotes for column names. SQLite has an old
leniency: if `"Paris"` doesn't match a column, it treats it as text.

```python
show('SELECT name FROM people WHERE city = "Paris"')
# -> [('Ann',), ('Cid',)]
```

The dataset writes its answers this way, like `WHERE city = "Paris"`. Some SQLite builds turn off
this leniency, so the judge turns it back on (Chapter 11).

A query can also fail for plain reasons, which the judge must survive:

**Break it.**

```python
for bad in ["SELECT missing FROM people", "SELEC name FROM people", "SELECT 1 FROM nowhere"]:
    try:
        conn.execute(bad)
    except sqlite3.Error as exc:
        print(type(exc).__name__, exc)
```

Each prints an `OperationalError`, with a description of the problem.

## What the dataset looks like

Each row in `b-mc2/sql-create-context` has three fields.

```json
{
  "question": "How many heads of the departments are older than 56?",
  "context": "CREATE TABLE head (age INTEGER)",
  "answer": "SELECT COUNT(*) FROM head WHERE age > 56"
}
```

The `context` tells the model what tables exist, but no rows are given. **So how would you check
whether an answer is correct?** Try this in your lab:

```python
empty = sqlite3.connect(":memory:")
empty.execute("CREATE TABLE head (age INTEGER, name VARCHAR)")
print(empty.execute("SELECT name FROM head WHERE age > 56").fetchall())
print(empty.execute("SELECT name FROM head WHERE age < 3").fetchall())
```

Both print `[]`. They're opposite queries and they look the same. Hold that thought until Chapter 10.

## You're done when

- [ ] Without help, you can write queries for: how many people live in Paris? who is the oldest? what's
      the average age per city? which country does each person live in?
- [ ] You can explain the difference between `WHERE` and `HAVING`.
- [ ] You can explain why comparing results without `ORDER BY` must ignore row order.
- [ ] You can explain why `week > 3` missed the row with week 10.
- [ ] You saw why empty tables can't tell a right query from a wrong one.

Next: [Chapter 8: Regular expressions from zero](08-regex.md)
