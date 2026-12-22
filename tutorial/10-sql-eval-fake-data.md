# Chapter 10: `sql_eval.py` part 2: why empty tables lie

**Runs on:** your laptop.

This chapter solves the project's most interesting problem. Read this part slowly.

## The problem

The dataset gives you empty tables. Compare these two queries:

```sql
SELECT name FROM t WHERE age > 5     -- correct
SELECT age  FROM t WHERE age < 3     -- totally wrong
```

On an empty table, both return nothing. So a judge that uses empty tables would say they match. Nearly
every valid query would "pass", and accuracy would look wonderful and mean nothing.

## The obvious fix and why it fails

"Fill the tables with random rows." Try thinking through this query:

```sql
SELECT name FROM t WHERE city = 'Paris' AND age > 56
```

Random rows almost never contain exactly `'Paris'`. So the correct query returns nothing, and any
query that returns nothing still matches it. You've got the same problem back.

## The clever fix

**Read the queries first, then make up rows on purpose.**

**Think of it like this:** you want to test whether a kid can find "the red ball in the big box". An
empty room proves nothing. So you put a red ball in a big box, and also a blue ball in the big box, and
a red ball in a small box. Now finding the right one proves something.

You look at both the correct query and the model's query, and collect each `column <op> value` part.
Those parts are called *predicates*. From each predicate you make:

1. **Satisfying values**: values that make the predicate true. For `age > 56`, use `57`.
2. **Boundary values**: values right around the edge. For `age > 56`, use `55, 56, 57`.

Then you build rows:

- **One anchor row per query:** a row that satisfies *all* of that query's predicates at once. This
  guarantees the correct query finds something.
- **Many random rows:** these mix boundary values and a small set of common values, so that near-misses
  behave differently. `age > 56` and `age >= 56` only disagree if some row has `age = 56` exactly, and
  the boundary values make that likely.

Run all of this on 3 different seeded databases. A prediction counts as correct only if it matches on
all 3.

The word *seed* comes from Chapter 4. Same seed, same rows, every time. So your score can be
reproduced exactly.

## Build it: the bindings

*Bindings* is the name for "the values we collected for each column".

Add to `src/sql_eval.py`:

```python
@dataclass
class Bindings:
    """Values per column: ones that satisfy a predicate, and ones near its boundary."""

    satisfying: dict[str, list[Any]] = field(default_factory=dict)
    boundary: dict[str, list[Any]] = field(default_factory=dict)
    strings: list[str] = field(default_factory=list)


def _extend_unique(target: list[Any], values: list[Any]) -> None:
    for value in values:
        if value not in target:
            target.append(value)
```

`Bindings` is just three containers. `strings` collects every quoted string anywhere in the query.
`_extend_unique` adds values to a list, skipping ones already there.

## Build it: reading a value out of the tokens

```python
def _to_number(token: str) -> int | float:
    return int(token) if token.isdigit() else float(token)


def _parse_literal(tokens: list[str], index: int) -> tuple[Any, int]:
    if index >= len(tokens):
        return None, index
    token = tokens[index]
    if token == "-" and index + 1 < len(tokens) and _NUMBER_RE.fullmatch(tokens[index + 1]):
        return -_to_number(tokens[index + 1]), index + 2
    if _NUMBER_RE.fullmatch(token):
        return _to_number(token), index + 1
    if _is_string_token(token):
        return _unquote(token), index + 1
    return None, index
```

A *literal* is a value written directly in the code, like `56` or `'Paris'`.

`_parse_literal` looks at one position in the token list. It returns two things: the value it found,
and the position right after it. If there's no literal there, it returns `None` and the same position.

Why return the next position? Because a negative number takes two tokens, `-` and `3`. The caller needs
to know how far to move ahead.

## Build it: finding the column name

```python
def _column_name(tokens: list[str], index: int) -> str | None:
    if index < 0:
        return None
    token = tokens[index]
    if _IDENTIFIER_RE.fullmatch(token):
        return None if token.lower() in _NON_COLUMN_WORDS else token.lower()
    if len(token) >= 2 and (token[0], token[-1]) in {('"', '"'), ("`", "`"), ("[", "]")}:
        return token[1:-1].lower()
    return None
```

This looks at the token just before an operator and asks: is that a column name?

- If it looks like a name, it's a column, unless it's in `_NON_COLUMN_WORDS`. That set holds SQL words
  like `where` and `and`, so `WHERE 5 = 5` doesn't produce a column called `where`.
- If it's quoted, like `"age"`, `` `age` `` or `[age]`, strip the quotes.
- Column names are lowercased, because SQL names aren't case-sensitive.

Table aliases work by accident here, in a good way. In `T1.age > 5`, the tokens are `T1`, `.`, `age`,
`>`, `5`. The token just before `>` is `age`, so the alias is ignored.

## Build it: choosing the values

```python
def _values_for(op: str, literal: Any) -> tuple[list[Any], list[Any]]:
    """Return (values satisfying the predicate, values to place around its boundary)."""
    if isinstance(literal, (int, float)):
        if op == ">" or op in ("!=", "<>"):
            satisfying = literal + 1
        elif op == "<":
            satisfying = literal - 1
        else:
            satisfying = literal
        return [satisfying], [literal - 1, literal, literal + 1]
    text = str(literal)
    if op in ("like", "not like"):
        core = text.replace("%", "").replace("_", " ").strip() or "x"
        return ([core], [core]) if op == "like" else (["zzz_other"], ["zzz_other", core])
    if op in ("!=", "<>"):
        return [f"{text}_other"], [text, f"{text}_other"]
    return [text], [text]


def _record(bindings: Bindings, column: str | None, op: str, literal: Any) -> None:
    if column is None:
        return
    satisfying, boundary = _values_for(op, literal)
    _extend_unique(bindings.satisfying.setdefault(column, []), satisfying)
    _extend_unique(bindings.boundary.setdefault(column, []), boundary)
```

Here's what `_values_for` decides:

| Predicate | Satisfying | Boundary |
|---|---|---|
| `age > 5` | `6` | `4, 5, 6` |
| `age < 5` | `4` | `4, 5, 6` |
| `age >= 5`, `age <= 5`, `age = 5` | `5` | `4, 5, 6` |
| `age != 5` | `6` | `4, 5, 6` |
| `city = 'Rome'` | `'Rome'` | `'Rome'` |
| `city != 'Rome'` | `'Rome_other'` | `'Rome'`, `'Rome_other'` |
| `name LIKE '%foo%'` | `'foo'` | `'foo'` |
| `name NOT LIKE '%foo%'` | `'zzz_other'` | `'zzz_other'`, `'foo'` |

For `LIKE`, it removes `%`, and it changes `_` to a space. Any value matching the pattern is fine, and
what remains of the pattern does match. `or "x"` covers a pattern that's only wildcards.

`_record` adds one predicate's values to the bindings.

## Build it: scanning a whole query

```python
def extract_bindings(sql: str) -> Bindings:
    """Collect `column <op> literal` predicates, including BETWEEN, IN and LIKE."""
    tokens = _tokenize(sql)
    bindings = Bindings()
    _extend_unique(bindings.strings, [_unquote(t) for t in tokens if _is_string_token(t)])

    for index, token in enumerate(tokens):
        lowered = token.lower()
        negated = index > 0 and tokens[index - 1].lower() == "not"
        column_index = index - 2 if negated else index - 1

        if lowered in _COMPARISON_OPS or lowered == "like":
            literal, _ = _parse_literal(tokens, index + 1)
            if literal is not None:
                op = "not like" if lowered == "like" and negated else lowered
                _record(bindings, _column_name(tokens, column_index), op, literal)

        elif lowered == "between":
            low, cursor = _parse_literal(tokens, index + 1)
            if low is None or cursor >= len(tokens) or tokens[cursor].lower() != "and":
                continue
            high, _ = _parse_literal(tokens, cursor + 1)
            if high is None:
                continue
            column = _column_name(tokens, column_index)
            op = "!=" if negated else "between"
            _record(bindings, column, op, low)
            _record(bindings, column, op, high)

        elif lowered == "in" and index + 1 < len(tokens) and tokens[index + 1] == "(":
            column = _column_name(tokens, column_index)
            op = "!=" if negated else "in"
            cursor = index + 2
            while cursor < len(tokens):
                literal, next_cursor = _parse_literal(tokens, cursor)
                if literal is None:
                    break
                _record(bindings, column, op, literal)
                cursor = next_cursor
                if cursor < len(tokens) and tokens[cursor] == ",":
                    cursor += 1
                else:
                    break
    return bindings
```

Walk through it:

1. **Tokenize**, and remember every quoted string.
2. **Look at each token.** Keep track of whether the previous word was `NOT`, because in `b NOT LIKE
   'x'` the column is two tokens back rather than one. That's `column_index`.
3. **If the token is a comparison or `LIKE`:** the value is the next token, and the column is the one
   before. This also means `a.id = b.id` records nothing, because `b` isn't a literal. So join conditions
   are safely skipped.
4. **If it's `BETWEEN`:** parse `low`, check for `AND`, parse `high`. Record both ends. `NOT BETWEEN`
   uses `!=`, which gives values outside the range.
5. **If it's `IN (`:** step through a comma-separated list of literals. It stops at the first thing
   that isn't a literal, such as a subquery.

**This is deliberately not a full SQL parser.** It's a simple scan that handles the common shapes. For
unusual queries, it just collects fewer hints, and the random rows take over. Because it's a helper for
generating data, being imperfect costs little.

**Try it.**

```python
>>> from src.sql_eval import extract_bindings
>>> b = extract_bindings("SELECT a FROM t WHERE c > 5 AND city = 'Rome'")
>>> b.satisfying
{'c': [6], 'city': ['Rome']}
>>> b.boundary
{'c': [4, 5, 6], 'city': ['Rome']}
>>> b.strings
['Rome']
>>> extract_bindings("SELECT 1 FROM a JOIN b ON a.id = b.id").satisfying
{}
>>> extract_bindings("SELECT a FROM t WHERE e BETWEEN 3 AND 9").satisfying
{'e': [3, 9]}
>>> extract_bindings("SELECT a FROM t WHERE d IN (1, 2)").satisfying
{'d': [1, 2]}
>>> extract_bindings("SELECT a FROM t AS x WHERE x.City = 'Rome'").satisfying
{'city': ['Rome']}
>>> extract_bindings("SELECT a FROM t WHERE b NOT LIKE '%x%'").satisfying
{'b': ['zzz_other']}
>>> extract_bindings("SELECT a FROM t WHERE c = -3").satisfying
{'c': [-3]}
```

## Build it: fitting values to column types

Remember the affinity trap from Chapter 7. A number stored in a `VARCHAR` column becomes text. So the
generator has to make values of the right kind for each column.

```python
def _affinity(declared_type: str | None) -> str:
    """SQLite's column affinity rules, applied in the documented order."""
    declared = (declared_type or "").upper()
    if "INT" in declared:
        return "integer"
    if any(key in declared for key in ("CHAR", "CLOB", "TEXT")):
        return "text"
    if "BLOB" in declared or not declared:
        return "text"
    if any(key in declared for key in ("REAL", "FLOA", "DOUB")):
        return "real"
    return "numeric"


def _coerce(value: Any, affinity: str) -> Any:
    if affinity == "text":
        return str(value)
    if isinstance(value, str):
        if not _NUMBER_RE.fullmatch(value):
            return value
        value = _to_number(value)
    return float(value) if affinity == "real" else value


def _default_value(affinity: str, rng: random.Random | None) -> Any:
    """Anchor rows pass rng=None and get a constant, so anchors join across tables."""
    if affinity == "real":
        return _REAL_DOMAIN[0] if rng is None else rng.choice(_REAL_DOMAIN)
    if affinity == "text":
        return _TEXT_DOMAIN[0] if rng is None else rng.choice(_TEXT_DOMAIN)
    return 1 if rng is None else rng.randint(1, 6)
```

**`_affinity`** follows SQLite's table from Chapter 7, in the same order. The one difference is that
BLOB or no type is treated as text here, since text values are the natural thing to generate for those.

**`_coerce`** converts a value to fit the column. For a text column, it's always `str(value)`. For a
number column, a number-looking string becomes a number. A non-number string stays as it is, because
SQLite permits that.

**`_default_value`** gives a value for a column that no predicate mentioned.

- Random rows pick from a *small* pool: only 6 values. That's deliberate. If `id` values rarely
  matched, joins would find nothing. A small shared pool means joins and `GROUP BY` have real work to do.
- Anchor rows (`rng=None`) always use the first value. So `a.id` and `b.id` in two anchor rows are both
  `1`, and they join.

The pool for text, `("1", "2", "3", "alpha", "beta", "gamma")`, has both number-like and word-like values
for the same reason.

## Build it: making rows

```python
def _anchor_row(columns: list[tuple[str, str]], bindings: Bindings) -> list[Any]:
    row = []
    for name, declared in columns:
        affinity = _affinity(declared)
        candidates = bindings.satisfying.get(name.lower())
        value = candidates[0] if candidates else _default_value(affinity, None)
        row.append(_coerce(value, affinity))
    return row


def _random_row(
    columns: list[tuple[str, str]],
    boundary: dict[str, list[Any]],
    strings: list[str],
    rng: random.Random,
) -> list[Any]:
    row = []
    for name, declared in columns:
        affinity = _affinity(declared)
        candidates = boundary.get(name.lower())
        roll = rng.random()
        if candidates and roll < _BOUND_VALUE_PROBABILITY:
            value = rng.choice(candidates)
        elif strings and affinity == "text" and roll < _POOL_VALUE_PROBABILITY:
            value = rng.choice(strings)
        else:
            value = _default_value(affinity, rng)
        row.append(_coerce(value, affinity))
    return row


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
```

`columns` is a list of `(name, declared_type)` pairs.

**`_anchor_row`** makes one row, using the first satisfying value for each column. Its whole purpose is
to make a query's filter true.

**`_random_row`** rolls a number from 0 to 1 for each column:

| Roll | Value comes from |
|---|---|
| Under 0.6, if this column has boundary values | The boundary values |
| Under 0.7, if it's a text column and the query has strings | Any string from the queries |
| Otherwise | The small default pool |

**`_quote_identifier`** puts a column or table name inside double quotes, safely, so a name with a space
in it still works: `"first name"`. Column names come from the dataset, so this also stops a strange name
from breaking the `INSERT` statement.

**Try it.** These private functions are worth poking at directly.

```python
>>> from src.sql_eval import extract_bindings, _anchor_row, _affinity, _coerce
>>> gold = "SELECT name FROM t WHERE age > 56 AND city = 'Paris'"
>>> columns = [("name", "VARCHAR"), ("city", "VARCHAR"), ("age", "INTEGER")]
>>> _anchor_row(columns, extract_bindings(gold))
['1', 'Paris', 57]
>>> _affinity("VARCHAR(20)"), _affinity("BIGINT"), _affinity("DOUBLE"), _affinity(None), _affinity("DATE")
('text', 'integer', 'real', 'text', 'numeric')
>>> _coerce(6, "text"), _coerce("6", "integer"), _coerce("abc", "integer"), _coerce(2, "real")
('6', 6, 'abc', 2.0)
```

That anchor row is what makes the query find something: `name` got a default `'1'`, `city` got `'Paris'`,
and `age` got `57`.

**Think about it.** Why not just use `57` and `'Paris'` for every row? Then `age > 56` and `age > 50`
would look the same, and every wrong filter would pass. The random rows are what catch near-misses.

## Check it

```bash
diff <(sed -n '123,304p' src/sql_eval.py) <(sed -n '123,304p' answer-key/src/sql_eval.py)
```

`sed -n '123,304p'` prints lines 123 to 304. No output means they're the same. If line numbers are off
because of a blank line somewhere, the diff will show a block of differences. Check the top of the
differences first.

```bash
git add -A
git commit -m "Add predicate extraction and fake row generation"
git push
```

## You're done when

- [ ] You can explain, without notes, why empty tables make execution accuracy meaningless.
- [ ] You can explain what an anchor row is, and why each query gets one.
- [ ] You can explain why random rows use a small pool of values rather than a large one.
- [ ] You can say what `extract_bindings` returns for `WHERE age >= 18 AND name LIKE 'A%'`, then check
      it in Python.
- [ ] You can name one kind of query where this approach misses a difference. (Hint: the answer key's
      README lists one under Limitations, involving `COUNT`.)

Next: [Chapter 11: The safe sandbox](11-sql-eval-sandbox.md)
