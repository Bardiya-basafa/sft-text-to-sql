# Chapter 8: Regular expressions from zero

**Runs on:** your laptop.

The judge has to cut SQL into pieces, and `extract_sql` has to find SQL inside a chatty reply. Both use
*regular expressions*.

## What a regex is

A *regular expression* (regex) is a small pattern that describes text.

**Think of it like this:** a very picky search box. A normal search finds the word "cat". A regex can
find "any three digits followed by a dash" or "any word starting with a capital letter".

Python's regex tool is the `re` module. Start the interactive prompt in your project folder:

```bash
python
```

```python
>>> import re
```

Use raw strings, `r"..."`, for patterns, so that backslashes reach `re` untouched.

## The building blocks

### Plain characters match themselves

```python
>>> re.findall(r"cat", "cat concat dog")
['cat', 'cat']
```

`re.findall(pattern, text)` returns every match.

### Character classes

| Pattern | Matches |
|---|---|
| `[abc]` | One of a, b or c |
| `[a-z]` | One lowercase letter |
| `[A-Za-z0-9_]` | One letter, digit or underscore |
| `[^abc]` | Any one character that's **not** a, b or c |
| `.` | Any one character, except a newline |
| `\d` | One digit |
| `\s` | One whitespace character |
| `\S` | One non-whitespace character |

```python
>>> re.findall(r"[aeiou]", "SELECT age")
['a', 'e']
>>> re.findall(r"\d", "age 56")
['5', '6']
```

### Quantifiers: how many

| Pattern | Means |
|---|---|
| `x*` | Zero or more |
| `x+` | One or more |
| `x?` | Zero or one |
| `x{2}` | Exactly two |

```python
>>> re.findall(r"\d+", "age 56 and 7")
['56', '7']
>>> re.findall(r"[A-Za-z_][A-Za-z0-9_]*", "SELECT t1.age_2 FROM head")
['SELECT', 't1', 'age_2', 'FROM', 'head']
```

That last pattern means: one letter or underscore, then any number of letters, digits or underscores.
It's the rule for a name in SQL.

### Greedy and lazy

By default, a quantifier grabs as much as it can. This is called *greedy*. Adding `?` makes it grab as
little as it can, called *lazy*.

```python
>>> re.findall(r"<.*>", "<a> and <b>")
['<a> and <b>']
>>> re.findall(r"<.*?>", "<a> and <b>")
['<a>', '<b>']
```

### Alternatives and groups

`|` means "or". Parentheses make a group.

```python
>>> re.findall(r"cat|dog", "cat dog cow")
['cat', 'dog']
```

Careful: when a pattern contains a *capturing group*, `findall` returns only what the group captured.

```python
>>> re.findall(r"(\d+)px", "12px 30px")
['12', '30']
```

`(?:...)` is a *non-capturing group*: it groups without capturing.

```python
>>> re.findall(r"(?:\d+)px", "12px 30px")
['12px', '30px']
```

With two capturing groups, you get tuples:

```python
>>> re.findall(r"(\w+)=(\d+)", "a=1 b=2")
[('a', '1'), ('b', '2')]
```

### Anchors and word boundaries

| Pattern | Matches at |
|---|---|
| `^` | The start of the text (or of each line, with `re.M`) |
| `$` | The end of the text |
| `\b` | The edge of a word |

```python
>>> re.findall(r"\bSELECT\b", "SELECT SELECTED")
['SELECT']
```

### Escaping

To match a special character literally, put a backslash in front.

```python
>>> re.findall(r"\(\d+\)", "f(12) g(3)")
['(12)', '(3)']
```

## The functions you'll use

```python
>>> re.search(r"\d+", "age 56 and 7")            # the first match, anywhere
<re.Match object; span=(4, 6), match='56'>
>>> m = re.search(r"\d+", "age 56 and 7")
>>> m.group(0), m.start(), m.end()
('56', 4, 6)
>>> re.search(r"\d+", "no digits") is None
True
>>> re.match(r"\d+", "age 56")                   # only at the very start. Returns None here.
>>> bool(re.fullmatch(r"\d+", "56")), bool(re.fullmatch(r"\d+", "56a"))
(True, False)
>>> re.sub(r"\d+", "N", "age 56 and 7")          # find and replace
'age N and N'
>>> re.split(r"\s*,\s*", "a , b,c")
['a', 'b', 'c']
```

`fullmatch` means "the entire text must match". `re.compile` saves a pattern for reuse:

```python
>>> number = re.compile(r"\d+")
>>> number.findall("1 22"), bool(number.fullmatch("5"))
(['1', '22'], True)
```

## Flags

| Flag | Effect |
|---|---|
| `re.I` | Ignore case |
| `re.M` | `^` and `$` match at each line, not only the ends of the text |
| `re.S` | `.` also matches newlines |
| `re.X` | "Verbose": spaces in the pattern are ignored, so you can lay it out neatly |

Combine them with `|`.

```python
>>> re.findall(r"^select", "SELECT a\nselect b", re.I | re.M)
['SELECT', 'select']
```

## The first real pattern: the SQL tokenizer

Here's the most important regex in the project, from `src/sql_eval.py`. Its job is to chop SQL into
pieces. Those pieces are called *tokens*. (These are different from the model's tokens that you'll
meet in Chapter 14. It's the same word for the same general idea.)

Make `labs/lab_regex.py`:

```python
import re

TOKEN_RE = re.compile(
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

for sql in [
    "SELECT a FROM t WHERE b = 'x'",
    "select  COUNT(*)\nfrom head ;",
    "SELECT name FROM t WHERE note = 'it''s, ok' AND age >= 5.5",
    'SELECT "a b", [c d], `e` FROM t',
]:
    print(TOKEN_RE.findall(sql))
```

Run it:

```bash
python -m labs.lab_regex
```

You should see:

```text
['SELECT', 'a', 'FROM', 't', 'WHERE', 'b', '=', "'x'"]
['select', 'COUNT', '(', '*', ')', 'from', 'head', ';']
['SELECT', 'name', 'FROM', 't', 'WHERE', 'note', '=', "'it''s, ok'", 'AND', 'age', '>=', '5.5']
['SELECT', '"a b"', ',', '[c d]', ',', '`e`', 'FROM', 't']
```

Notice what it got right. `'it''s, ok'` stays as one token, even with a comma and a quote inside.
Whitespace between tokens disappears, because nothing in the pattern matches it, so `findall` skips it.

### Reading it line by line

It's a list of alternatives, tried in order. The first one that fits at the current position wins.

| Line | Matches | Example |
|---|---|---|
| `'(?:[^']\|'')*'` | Single-quoted text | `'it''s'` |
| `"(?:[^"]\|"")*"` | Double-quoted text | `"Paris"` |
| `` `[^`]*` `` | Backtick-quoted name | `` `age` `` |
| `\[[^\]]*\]` | Bracket-quoted name | `[first name]` |
| `[A-Za-z_][A-Za-z0-9_$]*` | A word | `SELECT`, `age_2` |
| `\d+(?:\.\d+)?(?:[eE][+-]?\d+)?` | A number | `56`, `5.5`, `1e5` |
| `<=\|>=\|<>\|!=\|==\|\|\|` | Two-character operators | `<=` |
| `\S` | Any other single character | `(`, `=`, `,` |

Let's slow down on the first line, `'(?:[^']|'')*'`:

1. `'` an opening quote.
2. `(?: ... )*` zero or more of the following:
   - `[^']` any character that isn't a quote, **or**
   - `''` two quotes in a row, which is how SQL writes a quote inside text.
3. `'` a closing quote.

The order of the lines matters. Strings come first, so a word or semicolon inside quotes isn't split
apart. Two-character operators come before `\S`, so `<=` stays together and doesn't become `<` and
`=`. And `\S` comes last as a catch-all, so no visible character ever gets lost.

`re.X` ignores the line breaks and spaces in the pattern, which is why it can be laid out like a
table.

**Break it.** Move the `\S` line to be the first alternative and run the lab again. Now every single
character becomes its own token, because `\S` matches first every time. Move it back.

**Break it again.** Change `(?:\.\d+)?` to `(\.\d+)?`, making it a capturing group, and see how
`findall` changes. It starts returning groups, and the tokens vanish. Change it back. This is exactly
why the pattern uses `(?:...)` throughout.

## Three more patterns you'll meet

They all live in `src/prompts.py` and they're used to find SQL in a chatty reply. A *code fence* is
three backticks around code, the way AI models usually format code.

````python
FENCE_RE = re.compile(r"```(?:([A-Za-z0-9_+-]+)[ \t]*\n)?(.*?)```", re.S)
````

Reading it:

1. ```` ``` ```` opening backticks.
2. `(?:([A-Za-z0-9_+-]+)[ \t]*\n)?` optionally, a language name (captured), spaces, and a newline.
3. `(.*?)` the body, captured lazily so it stops at the first closing fence. `re.S` lets it cross lines.
4. ```` ``` ```` closing backticks.

There are two capturing groups, so `findall` returns `(language, body)` tuples.

**Try it.** Add this to your lab:

````python
FENCE_RE = re.compile(r"```(?:([A-Za-z0-9_+-]+)[ \t]*\n)?(.*?)```", re.S)
print(FENCE_RE.findall("Here:\n```sql\nSELECT a\n```\nDone."))
print(FENCE_RE.findall("```SELECT a```"))
````

You should see:

```text
[('sql', 'SELECT a\n')]
[('', 'SELECT a')]
```

## You're done when

- [ ] You can write a regex that finds all numbers in a sentence.
- [ ] You can explain the difference between `.*` and `.*?`.
- [ ] You can explain the difference between `( )` and `(?: )`.
- [ ] You can explain why strings come first in the token pattern.
- [ ] Your lab printed the four token lists above.

Next: [Chapter 9: `sql_eval.py` part 1](09-sql-eval-compare.md)
