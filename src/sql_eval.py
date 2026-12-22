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


def _tokenize(sql: str) -> list[str]:
    return _TOKEN_RE.findall(sql or "")


def _is_string_token(token: str) -> bool:
    return len(token) >= 2 and token[0] in "'\"" and token[-1] == token[0]


def _unquote(token: str) -> str:
    quote = token[0]
    return token[1:-1].replace(quote * 2, quote)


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


def _column_name(tokens: list[str], index: int) -> str | None:
    if index < 0:
        return None
    token = tokens[index]
    if _IDENTIFIER_RE.fullmatch(token):
        return None if token.lower() in _NON_COLUMN_WORDS else token.lower()
    if len(token) >= 2 and (token[0], token[-1]) in {('"', '"'), ("`", "`"), ("[", "]")}:
        return token[1:-1].lower()
    return None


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


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    rows: list[tuple] | None = None
    error: str | None = None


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


@dataclass(frozen=True)
class Comparison:
    gold_valid: bool
    pred_valid: bool
    exact_match: bool
    exec_match: bool
    exec_match_empty: bool
    discriminative: bool
    error: str | None = None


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
