# Chapter 9: `sql_eval.py` part 1: comparing text and rows

**Runs on:** your laptop.

Now you write real project code. `src/sql_eval.py` is the judge. It has two questions to answer about
a model's SQL:

1. **Exact match:** is the text the same as the correct answer, ignoring unimportant differences?
2. **Execution accuracy:** when you run both queries, do they return the same rows?

In this chapter, you write the first answer and the row-comparison part of the second one.

## Why two scores?

Look at these two queries:

```sql
SELECT COUNT(*) FROM t WHERE age > 56
SELECT COUNT(*) FROM t WHERE 56 < age
```

They mean the same thing and return the same result, but the text differs. Exact match says wrong, and
execution says right. So exact match is too strict, and it needs a partner.

Execution has the opposite weakness, as you saw at the end of Chapter 7. So you measure both.

## Build it: the top of the file

Create `src/sql_eval.py`. Start with the top section. Type it all, even though you'll only use some of
the constants in this chapter. The next two chapters explain the rest.

```python
"""SQL scoring: exact match and execution accuracy. Standard library only.

The dataset's context holds CREATE TABLE statements but no rows, so comparing results on
empty tables would call almost any valid query correct. Each comparison therefore runs
on several seeded databases, filled with values taken from the literals in both queries:
one "anchor" row per query satisfies that query's predicates, and the remaining rows mix
boundary values with a small shared domain so that joins and filters hit real data.

Model output is untrusted. Queries run in-memory under an authorizer that only permits
reads, with a wall-clock timeout and a row cap.
"""

from __future__ import annotations

import random
import re
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

_TOKEN_RE = re.compile(
    r"""
    '(?:[^']|'')*'
  | "(?:[^"]|"")*"
  | `[^`]*`
  | \[[^\]]*\]
  | [A-Za-z_][A-Za-z0-9_$]*
  | \d+(?:\.\d+)?(?:[eE][+-]?\d+)?
  | <=|>=|<>|!=|==|\|\|
  | \S
    """,
    re.X,
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_COMPARISON_OPS = {"=", "==", "!=", "<>", "<", "<=", ">", ">="}
_NON_COLUMN_WORDS = {
    "and", "or", "not", "where", "on", "having", "when", "then", "else",
    "select", "by", "case", "from", "join", "null",
}  # fmt: skip
_TEXT_DOMAIN = ("1", "2", "3", "alpha", "beta", "gamma")
_REAL_DOMAIN = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
_BOUND_VALUE_PROBABILITY = 0.6
_POOL_VALUE_PROBABILITY = 0.7

_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_READ_ONLY_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    _SQLITE_RECURSIVE,
}
_RUNTIME_ERRORS = (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError)
```

### What you just typed

- **The docstring** at the top describes the whole file. `argparse` and humans both read these.
- **"Standard library only"** is a design choice. This file imports nothing you'd have to install, so
  its tests can run anywhere in a second, with no GPU.
- **A leading underscore**, like `_TOKEN_RE`, is a Python convention meaning "private: only this file
  should use this".
- **`_TOKEN_RE`** is the tokenizer from Chapter 8.
- **`_NUMBER_RE`** matches a number. **`_IDENTIFIER_RE`** matches a name.

Everything else gets explained when it's used.

## Build it: tokens and quotes

Add this below:

```python
def _tokenize(sql: str) -> list[str]:
    return _TOKEN_RE.findall(sql or "")


def _is_string_token(token: str) -> bool:
    return len(token) >= 2 and token[0] in "'\"" and token[-1] == token[0]


def _unquote(token: str) -> str:
    quote = token[0]
    return token[1:-1].replace(quote * 2, quote)
```

**`_tokenize`** chops SQL into tokens. `sql or ""` protects against `None`.

**`_is_string_token`** answers: is this a quoted string? It checks three things: at least 2 characters
long, starts with `'` or `"`, and ends with the same quote it started with. `"'\""` is a Python string
holding the two characters `'` and `"`.

**`_unquote`** removes the outer quotes and turns doubled quotes back into single ones. `quote * 2`
repeats a string, so `"'" * 2` is `''`.

**Try it.** Open `python` in your project folder, with your venv active:

```python
>>> from src.sql_eval import _tokenize, _is_string_token, _unquote
>>> _tokenize("SELECT a FROM t WHERE b = 'it''s'")
['SELECT', 'a', 'FROM', 't', 'WHERE', 'b', '=', "'it''s'"]
>>> _is_string_token("'x'"), _is_string_token("x"), _is_string_token('"x"')
(True, False, True)
>>> _unquote("'it''s'")
"it's"
```

The interactive prompt doesn't notice file changes. After editing a file, press `Ctrl+D` and start
`python` again.

## Build it: exact match

```python
def normalize_sql(sql: str) -> str:
    """Canonical form for exact match: ignores case, spacing, quote style, trailing ';'.

    String literals keep their case, because 'Paris' and 'paris' are different queries.
    """
    tokens = []
    for token in _tokenize((sql or "").strip().rstrip(";").strip()):
        if _is_string_token(token):
            inner = _unquote(token).replace("'", "''")
            tokens.append(f"'{inner}'")
        else:
            tokens.append(token.lower())
    return " ".join(tokens)


def exact_match(pred_sql: str, gold_sql: str) -> bool:
    normalized = normalize_sql(pred_sql)
    return bool(normalized) and normalized == normalize_sql(gold_sql)
```

**The idea:** two queries count as "the same" if they match after you tidy them up in the same way.
Tidying up like this is called *normalizing*, and the tidy version is the *canonical form*.

Going through `normalize_sql`:

1. `.strip().rstrip(";").strip()` removes outer spaces, then a trailing semicolon, then any spaces
   exposed by that.
2. For each token, if it's a string, rewrite it with single quotes. Its contents stay exactly the
   same, so `"Paris"` becomes `'Paris'` and stays capitalized.
3. Anything else gets lowercased, so `SELECT` becomes `select`.
4. Join all the tokens with single spaces, which erases differences in spacing.

**In `exact_match`:** `bool(normalized) and ...` means that an empty prediction can't match, even if
the correct answer were somehow also empty.

**A word you'll see everywhere:** *gold* means "the correct answer from the dataset". *pred* means "the
model's prediction". `gold_sql` and `pred_sql` follow that naming.

**Try it.**

```python
>>> from src.sql_eval import normalize_sql, exact_match
>>> normalize_sql("select  COUNT(*)\nfrom head ;")
'select count ( * ) from head'
>>> normalize_sql('SELECT "it\'s"')
"select 'it''s'"
>>> exact_match("select  COUNT(*)\nfrom head ;", "SELECT count(*) FROM head")
True
>>> exact_match("SELECT a FROM t WHERE b = 'x'", 'SELECT a FROM t WHERE b = "x"')
True
>>> exact_match("SELECT a FROM t WHERE b = 'X'", "SELECT a FROM t WHERE b = 'x'")
False
>>> exact_match("", "")
False
```

**Break it.** In `normalize_sql`, delete the `if _is_string_token(token)` branch so that everything is
lowercased. Two of the calls above change. The `'X'` call flips to `True`, because `'X'` and `'x'` now
count as the same. The quote-style call flips to `False`, because `'x'` and `"x"` no longer get rewritten
to one style. Now undo your change. Why does this matter? `WHERE city = 'Paris'` and
`WHERE city = 'paris'` really are different queries.

## Build it: did the query ask for an order?

Remember from Chapter 7: rows only have a guaranteed order if the query says `ORDER BY`. And only an
`ORDER BY` on the outside counts. One inside a subquery doesn't fix the order of the final result.

```python
def has_top_level_order_by(sql: str) -> bool:
    tokens = _tokenize(sql)
    depth = 0
    for index, token in enumerate(tokens):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif (
            depth == 0
            and token.lower() == "order"
            and index + 1 < len(tokens)
            and tokens[index + 1].lower() == "by"
        ):
            return True
    return False
```

**How it works:** `depth` counts how many parentheses you're inside. `(` adds one, `)` subtracts one.
When `depth` is 0, you're at the top level. If at the top level you see `order` followed by `by`, the
answer is yes.

`index + 1 < len(tokens)` checks that there's a next token, before looking at it. Reading past the end
of a list raises an error.

Using tokens rather than a plain text search has a nice benefit: the text `'order by'` inside a string
is one token, so it can't fool this.

**Try it.**

```python
>>> from src.sql_eval import has_top_level_order_by as ob
>>> ob("SELECT a FROM t ORDER BY a DESC")
True
>>> ob("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)")
False
>>> ob("SELECT a FROM t WHERE b = 'order by'")
False
```

## Build it: comparing rows

```python
def _normalize_value(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    if isinstance(value, bytes):
        return value.hex()
    return value


def rows_match(gold_rows: list[tuple], pred_rows: list[tuple], *, ordered: bool = False) -> bool:
    gold = [tuple(_normalize_value(value) for value in row) for row in gold_rows]
    pred = [tuple(_normalize_value(value) for value in row) for row in pred_rows]
    return gold == pred if ordered else Counter(gold) == Counter(pred)
```

**`_normalize_value`** handles the differences in how values are represented:

- `1` and `1.0` should be equal, so all numbers become floats.
- Computers can't store most decimals exactly. `0.1 + 0.2` gives `0.30000000000000004`. Rounding to 6
  places hides this noise.
- `bytes` become a hex string, so they can be compared and later saved as JSON.
- Text and `None` stay as they are. `"5"` and `5` remain different.

**`rows_match`** compares two result sets:

- If `ordered` is true, the lists must match exactly, position by position.
- Otherwise it compares `Counter`s, which is multiset comparison (Chapter 4). Order doesn't matter, but
  how many times a row appears does.

`gold == pred if ordered else Counter(gold) == Counter(pred)` is a one-line `if`. It reads "this, if
that, otherwise the other".

The double comprehension is worth reading slowly. For each row, make a new tuple of normalized values.
Tuples can go inside a `Counter`, but lists can't.

**Try it.**

```python
>>> from src.sql_eval import rows_match
>>> rows_match([(1,), (2,)], [(2,), (1,)])
True
>>> rows_match([(1,), (2,)], [(2,), (1,)], ordered=True)
False
>>> rows_match([(1,), (1,)], [(1,)])
False
>>> rows_match([(1,)], [(1.0,)])
True
>>> rows_match([(0.1 + 0.2,)], [(0.3,)])
True
>>> rows_match([("5",)], [(5,)])
False
>>> rows_match([(1, "a")], [("a", 1)])
False
```

The last line shows that column order matters. `SELECT name, age` and `SELECT age, name` give different
results, which is the strict choice.

**Break it.** Change `round(float(value), 6)` to `float(value)`. Which call breaks? The `0.1 + 0.2` one
now returns `False`. Restore it.

## Check it

You've only written part of the file, so a plain `diff` would show the missing parts. Compare just the
part you wrote, which is the first 120 lines:

```bash
diff <(head -n 120 src/sql_eval.py) <(head -n 120 answer-key/src/sql_eval.py)
```

`<( ... )` is a bash feature that hands a command's output to `diff` as if it were a file. It's one of
those things that doesn't work in fish. If you see no output, the two are identical.

Then save your work:

```bash
git add -A
git commit -m "Add exact match and row comparison"
git push
```

## You're done when

- [ ] You can explain why two scores are needed, with an example.
- [ ] You can explain what `normalize_sql` changes and what it refuses to change.
- [ ] You can explain the difference between ordered comparison and multiset comparison.
- [ ] You know what "gold" and "pred" mean.
- [ ] `diff` shows no differences in those lines.

Next: [Chapter 10: Why empty tables lie](10-sql-eval-fake-data.md)
