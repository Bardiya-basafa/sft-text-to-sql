# Chapter 3: Python, the language

**Runs on:** your laptop.

This chapter teaches the parts of Python that the project uses. Nothing here is padding: each piece
appears in the real code.

## Check your Python

```bash
python3 --version
```

You want `Python 3.11` or newer. If it's older, jump ahead to the `uv` note in
[Chapter 5](05-venv-and-packages.md), then come back.

## Two ways to run Python

**The interactive prompt.** You type a line, and it answers straight away. Good for experiments.

```bash
python3
```

You will see `>>>`. Type `2 + 2`, press Enter, and you get `4`. Press `Ctrl+D` to leave.

**A file.** Good for anything you want to keep.

```bash
cd ~/playground
echo 'print("hello from a file")' > first.py
python3 first.py
```

In the sections below, lines beginning with `>>>` go in the interactive prompt. You don't type the
`>>>` itself. Lines without it show the answer.

## Values and variables

A *variable* is a name stuck on a value, like a label on a jar.

```python
>>> age = 56
>>> name = "head"
>>> rate = 0.0002
>>> ready = True
>>> nothing = None
>>> type(age), type(name), type(rate), type(ready), type(nothing)
(<class 'int'>, <class 'str'>, <class 'float'>, <class 'bool'>, <class 'NoneType'>)
```

- `int`: whole number
- `float`: decimal number
- `str`: text, also called a *string*
- `bool`: `True` or `False`
- `None`: "no value here"

Big numbers can use underscores for readability, so `1_000_000` is just a million.

## Maths and comparison

```python
>>> 7 / 2       # normal division
3.5
>>> 7 // 2      # whole-number division
3
>>> 7 % 2       # the remainder
1
>>> 2 ** 10     # power
1024
>>> 5 > 3, 5 == 5, 5 != 5
(True, True, False)
```

`%` matters later. `some_huge_number % 1000000` always gives a number from 0 to 999,999, and that's
how the project assigns examples to splits.

## Strings

```python
>>> text = "  SELECT a FROM t;  "
>>> text.strip()                  # remove spaces at both ends
'SELECT a FROM t;'
>>> text.strip().rstrip(";")      # also remove ; from the right
'SELECT a FROM t'
>>> "SELECT".lower(), "select".upper()
('select', 'SELECT')
>>> "a  b\n c".split()            # split on any whitespace
['a', 'b', 'c']
>>> " ".join(["a", "b", "c"])     # the reverse of split
'a b c'
>>> "it's".replace("'", "''")
"it''s"
>>> "users.txt".startswith("users"), "x" in "xyz"
(True, True)
```

Combining `split` and `join` collapses all whitespace into single spaces. The project does that in
exactly one line:

```python
>>> " ".join("How   many\n  rows?".split()).lower()
'how many rows?'
```

### Slicing

Square brackets pick out pieces. Counting starts at 0, and the end position isn't included.

```python
>>> s = "SELECT"
>>> s[0], s[-1]         # first, last
('S', 'T')
>>> s[1:3]              # from 1 up to, but not including, 3
'EL'
>>> s[:3], s[3:]        # start to 3, then 3 to end
('SEL', 'ECT')
>>> s[1:-1]             # drop the first and last
'ELEC'
```

### f-strings

Put an `f` before the quotes, and anything in `{}` gets filled in.

```python
>>> done, total = 3, 8
>>> f"generated {done}/{total}"
'generated 3/8'
>>> rate = 0.8125
>>> f"{rate * 100:.1f}%"        # one decimal place
'81.2%'
>>> f"{1244:,}"                 # thousands separators
'1,244'
>>> f"{255:x}", f"{255:064x}"[-4:]   # hexadecimal, padded with zeros
('ff', '00ff')
```

Python rounds `81.25` to `81.2` here because of how decimals are stored. Don't worry about that.

Text can span lines with triple quotes:

```python
>>> message = """line one
... line two"""
```

Two strings side by side glue together, which is how the project writes long text:

```python
>>> ("hello " "world")
'hello world'
```

`\n` inside a string means a new line. `\t` is a tab. A string with `r` in front, like `r"\d+"`, is
*raw*: backslashes stay as backslashes. You will use raw strings for patterns in Chapter 8.

## Lists, tuples, dictionaries, sets

These four hold many values.

### Lists: an ordered, changeable row

```python
>>> steps = ["data", "train"]
>>> steps.append("eval")
>>> steps
['data', 'train', 'eval']
>>> len(steps), steps[0], steps[-1], steps[:2]
(3, 'data', 'eval', ['data', 'train'])
```

### Tuples: an ordered row that can't change

```python
>>> pair = (3, 7)
>>> a, b = pair      # "unpacking": two jars get two values
>>> a, b
(3, 7)
```

Database rows come back as tuples: `("Paris", 56)`. A one-item tuple needs a trailing comma: `(5,)`.

### Dictionaries: look things up by name

```python
>>> row = {"question": "How many?", "answer": "SELECT 1"}
>>> row["question"]
'How many?'
>>> row.get("missing")           # None instead of an error
>>> row.get("missing", "dflt")
'dflt'
>>> row["id"] = "abc"            # add a key
>>> list(row)                    # the keys
['question', 'answer', 'id']
>>> for key, value in row.items():
...     print(key, value)
...
question How many?
answer SELECT 1
id abc
```

After a line ending in `:`, the prompt shows `...`. Indent with 4 spaces, and press Enter on an empty
line to finish.

`setdefault` means "give me this key, and create it first if it's missing":

```python
>>> groups = {}
>>> groups.setdefault("age", []).append(5)
>>> groups.setdefault("age", []).append(6)
>>> groups
{'age': [5, 6]}
```

### Sets: unique values, fast membership tests

```python
>>> seen = {"a", "b"}
>>> seen.add("a")
>>> seen
{'a', 'b'}
>>> "a" in seen
True
>>> {"a", "b"} & {"b", "c"}     # in both
{'b'}
>>> {"a", "b"} - {"b"}          # in the first, not the second
{'a'}
>>> {"a"} <= {"a", "b"}         # is it a subset?
True
```

The display order of a set may differ on your machine. Sets have no order.

## if, for, while

Python uses indentation to group lines. Those 4 spaces are part of the grammar.

```python
n = 7
if n > 10:
    print("big")
elif n > 5:
    print("medium")
else:
    print("small")

for number in [1, 2, 3]:
    print(number)

for index, name in enumerate(["a", "b"]):
    print(index, name)     # 0 a, then 1 b

for index in range(0, 10, 4):
    print(index)           # 0, 4, 8

count = 0
while count < 3:
    count += 1
```

Inside a loop, `continue` skips to the next round and `break` leaves the loop.

Put this in `~/playground/flow.py` and run it with `python3 flow.py`.

A value counts as "falsey" if it's empty: `0`, `""`, `[]`, `{}`, `None`. So `if not text:` means "if
text is empty". And `or` gives you a fallback:

```python
>>> "" or "fallback"
'fallback'
>>> None or ""
''
```

The project uses that for things like `(sql or "")`, which means "if sql is None, use an empty
string".

## Comprehensions: building a collection in one line

These appear all over the project, so learn to read them.

```python
>>> [n * 2 for n in [1, 2, 3]]
[2, 4, 6]
>>> [n for n in [1, 2, 3, 4] if n % 2 == 0]
[2, 4]
>>> {n: n * n for n in [1, 2]}
{1: 1, 2: 4}
>>> {n % 2 for n in [1, 2, 3]}
{0, 1}
>>> sum(n > 2 for n in [1, 2, 3, 4])     # True counts as 1
2
>>> any(n > 3 for n in [1, 2, 3, 4]), all(n > 3 for n in [1, 2, 3, 4])
(True, False)
```

Read it as a sentence: "give me `n * 2`, for each `n` in this list, if this condition holds."

## Handy built-in functions

```python
>>> sorted([3, 1, 2]), max([3, 1]), min([3, 1]), sum([1, 2])
([1, 2, 3], 3, 1, 3)
>>> sorted(["bb", "a"], key=len)               # sort by a rule
['a', 'bb']
>>> list(zip(["a", "b"], [1, 2]))              # pair things up
[('a', 1), ('b', 2)]
>>> list(zip(["a", "b"], [1, 2], strict=True)) # error if lengths differ
[('a', 1), ('b', 2)]
>>> int("42"), float("1.5"), str(7), bool(0)
(42, 1.5, '7', False)
>>> round(3.14159, 2)
3.14
>>> isinstance(5, (int, float))
True
>>> int("ff", 16)                              # read a hexadecimal string
255
```

`strict=True` is a small safety habit. If two lists that should match don't, you get an error
rather than silently losing data.

## Functions

A function is a named recipe.

```python
def add(a, b=10):
    """Add two numbers. This string is called a docstring."""
    return a + b

print(add(1))          # 11
print(add(1, 2))       # 3
print(add(a=1, b=2))   # 3, using names
```

### Keyword-only arguments

Anything after a bare `*` must be given by name. The project uses this constantly, because a line
that says `load_config(path, smoke=True)` is far clearer than `load_config(path, True)`.

```python
def load(path, *, smoke=False):
    return path, smoke

print(load("a.yaml", smoke=True))   # ('a.yaml', True)
# load("a.yaml", True)              # TypeError
```

### Packing and unpacking with * and **

`*` handles rows of values. `**` handles dictionaries of named values.

```python
def join_all(*parts):            # parts collects everything into a tuple
    return "-".join(parts)

print(join_all("a", "b", "c"))   # a-b-c

def show(**settings):            # settings collects names into a dict
    return settings

print(show(lr=0.1, seed=42))     # {'lr': 0.1, 'seed': 42}

options = {"lr": 0.1, "seed": 42}
print(show(**options))           # the same: unpack a dict into named arguments

first = [1, 2]
print([*first, 3])                       # [1, 2, 3]
print({**options, "seed": 7})            # {'lr': 0.1, 'seed': 7}: later values win
```

You'll see this in the real code: `model.generate(**encoded, **generation_kwargs(...))`.

### Lambda: a small nameless function

```python
>>> sorted(["bb", "a", "ccc"], key=lambda word: -len(word))
['ccc', 'bb', 'a']
```

### A function inside a function

A function can define helpers inside itself, and those helpers can read the outer variables.

```python
def summarize(scores):
    total = len(scores)
    def rate(key):
        return sum(s[key] for s in scores) / total
    return rate("a"), rate("b")

print(summarize([{"a": 1, "b": 0}, {"a": 1, "b": 1}]))   # (1.0, 0.5)
```

### yield: a function that hands out values one at a time

A normal function returns once. A function with `yield` pauses after each value. The web demo uses
this to show the SQL appearing word by word.

```python
def count_up():
    yield 1
    yield 2

for value in count_up():
    print(value)     # 1, then 2
```

## Type hints

Python lets you note what type a value should be. The hints don't change how the program runs.
They exist for people and tools.

```python
def get_name(path: str, limit: int = 5) -> list[str]:
    return [path] * limit
```

Other forms you will see:

| Hint | Means |
|---|---|
| `str \| None` | A string, or `None` |
| `list[dict[str, str]]` | A list of dictionaries, whose keys and values are strings |
| `tuple[str, ...]` | A tuple of any number of strings |
| `Any` | Anything at all |
| `Callable[[str, str], bool]` | A function that takes two strings and returns a bool |
| `Iterable[int]` | Anything you can loop over |

Nearly every project file begins with:

```python
from __future__ import annotations
```

This tells Python not to evaluate the hints when the file loads. It means a hint can mention a class
that doesn't exist yet, and it makes loading slightly quicker. Treat it as a standard opening line.

## Classes

A *class* is a blueprint, and an *object* is one thing built from it.

```python
class Counter2:
    def __init__(self, start):      # runs when the object is created
        self.value = start          # self is "this particular object"

    def bump(self):
        self.value += 1
        return self.value

c = Counter2(5)
print(c.bump())    # 6
```

### Special methods

Methods with double underscores let your object work with Python's own syntax.

```python
class Guard:
    def __call__(self, action):     # lets you use the object like a function
        return action == "read"

g = Guard()
print(g("read"), g("drop"))         # True False


class Box:
    def __enter__(self):            # runs at the start of a with block
        print("open")
        return self

    def __exit__(self, *exc_info):  # runs at the end, even after an error
        print("close")

with Box() as box:
    print("inside")
# open, inside, close
```

The sandbox in Chapter 11 uses both of these. `__call__` makes the guard usable as a function, and
`__enter__` / `__exit__` guarantee the database closes.

### Inheritance

A class can build on another class and replace some of its methods.

```python
class Base:
    def on_save(self):
        print("nothing")

class Mine(Base):
    def on_save(self):
        print("saved!")

Mine().on_save()     # saved!
```

The training code uses this to add its own behaviour to the trainer's events.

### Decorators

A word beginning with `@` above a definition wraps it with extra behaviour.

```python
class Run:
    def __init__(self, name):
        self.name = name

    @property              # read it like a value, with no ()
    def repo(self):
        return f"{self.name}-checkpoints"

    @staticmethod          # doesn't use self
    def hello():
        return "hi"

print(Run("x").repo, Run.hello())   # x-checkpoints hi
```

### Dataclasses

Writing `__init__` for classes that just hold data is boring, so `@dataclass` writes it for you.

```python
from dataclasses import dataclass, field, replace, asdict, fields

@dataclass(frozen=True)        # frozen: can't change after creation
class Model:
    name: str
    bits: int = 32             # a default value

m = Model(name="qwen")
print(m)                       # Model(name='qwen', bits=32)
print(m == Model("qwen", 32))  # True: compared by content

small = replace(m, bits=4)     # a copy with one field changed
print(small, asdict(small))
print([f.name for f in fields(Model)])   # ['name', 'bits']

try:
    m.bits = 8
except Exception as exc:
    print(type(exc).__name__)            # FrozenInstanceError

@dataclass
class Bag:
    items: list = field(default_factory=list)   # each Bag gets a fresh list

print(Bag(), Bag().items is Bag().items)        # Bag(items=[]) False
```

**Break it.** Change `field(default_factory=list)` to `= []`. Python refuses with a `ValueError`,
because a shared list would be a classic bug.

## Exceptions: how errors work

When something goes wrong, Python *raises* an exception. If nobody catches it, the program stops and
prints a *traceback*.

```python
def divide(a, b):
    if b == 0:
        raise ValueError("b must not be zero")
    return a / b

try:
    divide(1, 0)
except ValueError as exc:
    print("caught:", exc)
finally:
    print("this always runs")
```

**Reading a traceback:** start at the **bottom**. The last line is the error. The lines above it
show the chain of calls that got there.

**Try it.** Save this as `crash.py` and run it.

```python
def outer():
    inner()

def inner():
    return {}["missing"]

outer()
```

You should see `KeyError: 'missing'` at the bottom, and above it, the lines in `inner` and `outer`
that led there.

A pattern you'll see in the project is translating an error into a clearer one:

```python
try:
    int("abc")
except ValueError as exc:
    raise RuntimeError("the config value is not a number") from exc
```

Exception types are classes, and one `except` can catch several:

```python
ERRORS = (ValueError, KeyError)
try:
    {}["x"]
except ERRORS as exc:
    print(type(exc).__name__)   # KeyError
```

## with: tidy up automatically

`with` runs setup and cleanup for you. The most common use is files.

```python
with open("note.txt", "w", encoding="utf-8") as handle:
    handle.write("hello\n")
# the file is closed here, even if an error happened

with open("note.txt", encoding="utf-8") as handle:
    for line in handle:
        print(line.strip())
```

Open modes: `"r"` reads (the default), `"w"` replaces, `"a"` appends, and `"rb"` reads raw bytes.
Always say `encoding="utf-8"`, so the code behaves the same on every computer.

## Modules and imports

Any `.py` file is a *module*. A folder of them is a *package*.

```python
import math                       # the whole module
print(math.ceil(2.1))             # 3

from pathlib import Path          # one thing from a module
```

Make a tiny package to see how your project will work.

**Try it.**

```bash
cd ~/playground
mkdir -p mypkg
touch mypkg/__init__.py
cat > mypkg/tools.py << 'EOF'
def shout(text):
    return text.upper()

print("tools.py was imported, __name__ is", __name__)

if __name__ == "__main__":
    print("tools.py was run directly")
    print(shout("hello"))
EOF
python3 -m mypkg.tools
python3 -c "from mypkg.tools import shout; print(shout('imported'))"
```

The first command prints `__name__ is __main__`, then `tools.py was run directly`, then `HELLO`.
The second prints `__name__ is mypkg.tools` and then `IMPORTED`, and skips the `if` block.

Two ideas here carry the whole project:

**`if __name__ == "__main__":`** separates "this file was run" from "this file was imported". Project
modules can be used both ways.

**`python3 -m mypkg.tools`** runs a module by its package name, starting from the folder you're
in. Compare what happens without `-m`:

```bash
mkdir -p labs
echo 'from mypkg.tools import shout; print(shout("hi"))' > labs/try_it.py
python3 labs/try_it.py
```

This fails with `ModuleNotFoundError: No module named 'mypkg'`. When you run a file directly, Python
searches from *the file's folder*, not from where you're standing. Now try:

```bash
python3 -m labs.try_it
```

It works. **That's why every lab in this tutorial and every step of the project uses `python -m`.**

### Imports inside functions

You'll often see `import` inside a function in this project. It delays a slow import, such as
`torch`, until it's actually needed. That's why the tests can run in seconds without a GPU library.

## Comments you will see

- `# noqa: E402` tells a code-style checker "this import isn't at the top, and that's deliberate".
- `# fmt: skip` tells the code formatter not to reflow these lines.
- `getattr(thing, "name", default)` reads an attribute, with a fallback if it doesn't exist.
- `hasattr(thing, "name")` asks whether an attribute exists.

These last two let code work across Python versions.

## You're done when

- [ ] You can read `[row["id"] for row in rows if row["id"] not in done]` and say what it does.
- [ ] You can explain the difference between a list, a tuple, a dict and a set.
- [ ] You can write a function with a keyword-only argument.
- [ ] You can write a frozen dataclass and make a modified copy using `replace`.
- [ ] You can read a traceback starting from the bottom.
- [ ] You can explain why `python -m labs.try_it` works when `python labs/try_it.py` fails.

Next: [Chapter 4: Python, the standard library](04-python-standard-library.md)
