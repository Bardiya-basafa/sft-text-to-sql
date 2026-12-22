# Chapter 4: Python, the standard library

**Runs on:** your laptop.

Python comes with a large box of ready-made tools called the *standard library*. You don't install
it. This chapter covers every piece the project uses, each with something to run.

Work in `~/playground` and use `python3`.

## pathlib: files and folders

`Path` represents a location. Use `/` to join pieces, which works on every operating system.

```python
>>> from pathlib import Path
>>> p = Path("notes") / "day1.txt"
>>> p
PosixPath('notes/day1.txt')
>>> p.name, p.suffix, p.parent, p.stem
('day1.txt', '.txt', PosixPath('notes'), 'day1')
>>> p.parent.mkdir(parents=True, exist_ok=True)     # like mkdir -p
>>> p.write_text("hello\n", encoding="utf-8")
6
>>> p.read_text(encoding="utf-8")
'hello\n'
>>> p.exists(), p.is_dir(), p.parent.is_dir()
(True, False, True)
>>> p.with_suffix(".txt.tmp")
PosixPath('notes/day1.txt.tmp')
>>> list(Path("notes").glob("day*"))
[PosixPath('notes/day1.txt')]
>>> Path("notes/none.txt").unlink(missing_ok=True)  # delete, no error if missing
```

`Path(__file__)` is a trick used in the project to find itself. `__file__` is the current file's
path. So in `src/runtime.py`:

```python
REPO_ROOT = Path(__file__).resolve().parent.parent
```

Reading right to left: this file is `.../project/src/runtime.py`. Its `.parent` is `src`. The
parent of that is the project folder. `.resolve()` makes it absolute first. Now the code can find
`requirements.txt` no matter where you run it from.

## JSON and JSONL

*JSON* is a text format for structured data. It looks like Python dictionaries and lists, and nearly
every language can read it.

```python
>>> import json
>>> row = {"id": "a1", "ok": True, "note": None, "items": [1, 2]}
>>> text = json.dumps(row)
>>> text
'{"id": "a1", "ok": true, "note": null, "items": [1, 2]}'
>>> json.loads(text) == row
True
>>> print(json.dumps({"a": 1}, indent=2))
{
  "a": 1
}
>>> json.dumps({"q": "é"}), json.dumps({"q": "é"}, ensure_ascii=False)
('{"q": "\\u00e9"}', '{"q": "é"}')
```

`dumps` means "dump to string". `loads` means "load from string".

**JSONL** ("JSON Lines") is one JSON object per line. It's perfect for datasets because you can add
to the end one row at a time, and if a crash cuts off the last line, the earlier lines survive.

**Try it.** Save as `jsonl_demo.py`:

```python
import json
from pathlib import Path

path = Path("rows.jsonl")
with open(path, "w", encoding="utf-8") as handle:
    handle.write(json.dumps({"a": 1}) + "\n")
    handle.write(json.dumps({"a": 2}) + "\n")

with open(path, "a", encoding="utf-8") as handle:
    handle.write('{"a": ')        # simulate a crash halfway through a line

rows = []
with open(path, encoding="utf-8") as handle:
    for line in handle:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print("skipped a broken line")
print(rows)
```

You should see `skipped a broken line` and then `[{'a': 1}, {'a': 2}]`. This is nearly the same code
as `read_jsonl` in `src/data.py`.

## os: talking to the operating system

```python
>>> import os
>>> os.environ["GREETING"] = "hi"          # set an environment variable
>>> os.environ.get("GREETING")
'hi'
>>> os.environ.get("MISSING", "default")
'default'
>>> os.environ.setdefault("GREETING", "ignored")   # only sets it if it's missing
'hi'
>>> os.environ["SEEN_BY_CHILD"] = "yes"
>>> os.system('echo $SEEN_BY_CHILD')
yes
0
```

Two file operations matter for surviving crashes.

**`os.replace(a, b)`** renames in one single step, called an *atomic* operation. Anyone looking at `b`
sees either the complete old file or the complete new file, never half of one. So the project writes
to a temporary file first and then swaps it in. If the machine dies during the write, the real file is
untouched.

**`os.fsync(handle.fileno())`** forces the data onto the disk. When you write to a file, the
operating system usually holds the data in memory for a while. `flush()` moves it from Python to the
operating system, and `fsync` moves it to the actual disk.

```python
import os

with open("safe.txt.tmp", "w", encoding="utf-8") as handle:
    handle.write("complete content\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace("safe.txt.tmp", "safe.txt")
```

## shutil: bigger file operations

```python
>>> import shutil
>>> shutil.copytree("notes", "notes2")
'notes2'
>>> shutil.rmtree("notes2", ignore_errors=True)   # delete a folder tree
```

## hashlib: fingerprints for data

A *hash function* turns any input into a fixed-size fingerprint. The same input always gives the
same fingerprint, and a tiny change gives a completely different one.

**Think of it like this:** a magic stamp that gives every text its own pattern. You can't get the text
back from the pattern, and two different texts basically never share one.

```python
>>> import hashlib
>>> hashlib.sha256(b"hello").hexdigest()[:16]
'2cf24dba5fb0a30e'
>>> hashlib.sha256(b"hellp").hexdigest()[:16] == hashlib.sha256(b"hello").hexdigest()[:16]
False
```

`b"hello"` is *bytes*, the raw form. Hash functions work on bytes, so convert text first with
`.encode("utf-8")`.

The project uses hashes in two clever ways.

**1. Stable random-looking numbers.** A hex string is a number, so you can convert it:

```python
>>> number = int(hashlib.sha256("CREATE TABLE t".encode("utf-8")).hexdigest(), 16)
>>> number % 1_000_000 / 1_000_000       # some fraction between 0 and 1
```

Run it twice and you get the same fraction. It'll be the same on any computer, forever. That's how
each schema gets a permanent split.

Compare that with Python's own `hash()`, which changes every time you restart Python:

```bash
python3 -c 'print(hash("abc"))'
python3 -c 'print(hash("abc"))'
```

Those two numbers differ. So never use `hash()` for anything that must be reproducible.

**2. Detecting changes.** Hash a file, and if the hash later differs, the file changed.

```python
import hashlib

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

print(file_sha256("safe.txt"))
```

This reads the file 1 MB at a time, so even a 2 GB model file doesn't fill up memory. The odd line,
`iter(function, stop_value)`, means "keep calling this function until it returns the stop value".
At the end of a file, `read` returns empty bytes, `b""`.

## collections: Counter and deque

**Counter** counts how many of each thing there are. Comparing two Counters compares two bags of
items while ignoring their order. That's exactly how SQL results get compared.

```python
>>> from collections import Counter
>>> Counter(["a", "b", "a"])
Counter({'a': 2, 'b': 1})
>>> Counter([1, 2]) == Counter([2, 1])
True
>>> Counter([1, 1]) == Counter([1])
False
```

A collection like this, where order doesn't matter but duplicates do, is called a *multiset*.

**deque** ("deck") is a list that's fast at both ends. The project uses it to hold the last few
chunks of output.

```python
>>> from collections import deque
>>> d = deque()
>>> d.append("a"); d.append("b"); d.append("c")
>>> d.popleft()
'a'
>>> d
deque(['b', 'c'])
```

## time: measuring how long things take

```python
>>> import time
>>> start = time.monotonic()
>>> time.sleep(0.5)
>>> round(time.monotonic() - start, 1)
0.5
```

`time.monotonic()` is a stopwatch that never goes backwards. Use it instead of the wall clock, which
can jump when the computer adjusts its time. Your number may be larger if you pause while typing.

## random: reproducible randomness

Computer randomness is a calculation that only looks random. It starts from a *seed*. The same
seed gives the same sequence.

```python
>>> import random
>>> a = random.Random("42")
>>> b = random.Random("42")
>>> [a.randint(1, 6) for _ in range(5)] == [b.randint(1, 6) for _ in range(5)]
True
>>> rng = random.Random("7")
>>> rng.random()                     # a fraction from 0 to 1
>>> rng.choice(["a", "b", "c"])
```

`random.Random(seed)` makes a private generator. This way, nothing else in the program can disturb
your sequence. That's how the fake database rows stay identical from run to run.

`_` as a variable name means "I don't care about this value".

## math

```python
>>> import math
>>> math.ceil(2.1), math.floor(2.9)     # round up, round down
(3, 2)
>>> math.sqrt(16)
4.0
>>> math.comb(10, 2)                    # ways to choose 2 things out of 10
45
>>> math.inf > 10**100
True
```

## uuid: unique names

```python
>>> import uuid
>>> uuid.uuid4().hex[:12]     # 12 random hex characters
```

The training code uses this to name a Weights & Biases run.

## argparse: reading command-line options

This turns `python -m src.data --config a.yaml --smoke` into Python values. Every project module with
a command-line interface uses it.

**Try it.** Save as `cli_demo.py`:

```python
import argparse

parser = argparse.ArgumentParser(description="A demo.")
parser.add_argument("--config", required=True)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--retries", type=int, default=1)
parser.add_argument("--which", choices=("base", "finetuned"))
args = parser.parse_args()
print(args)
print(args.config, args.smoke, args.retries)
```

Now run each of these and read the replies:

```bash
python3 cli_demo.py --help
python3 cli_demo.py
python3 cli_demo.py --config a.yaml
python3 cli_demo.py --config a.yaml --smoke --retries 3 --which base
python3 cli_demo.py --config a.yaml --which nonsense
python3 cli_demo.py --config a.yaml --stop-after-steps 3
```

Notes:

- `store_true` makes a flag: `False` unless it's present.
- `--help` is generated for free.
- A name like `--stop-after-steps` would become `args.stop_after_steps`.
- Bad input gets a clear error and exit code 2.

## subprocess: starting other programs

Python can start other programs and wait for them. The project uses this to run each pipeline step in
its own process, so GPU memory is completely released between steps.

**Try it.** Save as `sub_demo.py`:

```python
import subprocess
import sys

done = subprocess.run([sys.executable, "-c", "print('hello from a child')"])
print("exit code:", done.returncode)

done = subprocess.run([sys.executable, "-c", "raise SystemExit(3)"])
print("exit code:", done.returncode)

try:
    subprocess.run(["ls", "/no/such/folder"], check=True)
except subprocess.CalledProcessError as exc:
    print("failed with", exc.returncode)
```

`sys.executable` is the path of the Python running right now. Using it guarantees that the child
uses the same Python and the same packages. Note the command is a *list* of words rather than one
string, so spaces can't confuse it.

`subprocess.Popen` is the lower-level version. It starts the program and lets you read its output
while it runs. You'll see it in Chapter 20.

## sys

```python
>>> import sys
>>> sys.version.split()[0]
>>> sys.executable
>>> "pathlib" in sys.modules         # has this module been imported?
```

`sys.stdout.write(text)` prints without adding a newline, and `sys.stdout.flush()` pushes it to the
screen right away. `raise SystemExit(1)` ends the program with exit code 1.

## importlib.metadata: which package version is installed?

```python
>>> import importlib.metadata
>>> importlib.metadata.version("pip")
```

For a package that isn't installed, it raises `PackageNotFoundError`. The project uses this to
confirm that the versions it asked for are the versions it actually got.

## re: patterns in text

Regular expressions have their own chapter: [Chapter 8](08-regex.md).

## A few more, covered where they're used

| Module | Used for | Chapter |
|---|---|---|
| `sqlite3` | A real database | 7 |
| `dataclasses` | Data-holding classes | 3, 19 |
| `codecs` | Decoding output that arrives in pieces | 20 |
| `threading` | Running two things at once in the demo | 35 |
| `ast` | Reading Python code as data | 35 |

## You're done when

- [ ] You can write a list of dictionaries to a JSONL file and read it back, without help.
- [ ] You can explain why the project writes to a temporary file and then uses `os.replace`.
- [ ] You can explain why `hashlib` is used instead of `hash()`.
- [ ] You can write a small `argparse` script with a required option and a flag.
- [ ] You can run another program from Python and check its exit code.

Next: [Chapter 5: Virtual environments and packages](05-venv-and-packages.md)
