# Chapter 35: Gradio and Hugging Face Spaces

**Runs on:** your laptop.

A model on a page impresses other engineers. A box where anybody can type a question impresses everyone.

## Gradio

**Gradio** builds a web page for a Python function, with almost no effort: you describe the inputs and outputs, and it does the rest.

**Try it.** Make `labs/lab_gradio.py`:

```python
import gradio as gr


def shout(text, times):
    return (text.upper() + "! ") * int(times)


with gr.Blocks(title="My first app") as demo:
    gr.Markdown("# Shouting machine")
    with gr.Row():
        with gr.Column():
            words = gr.Textbox(label="Words", placeholder="Type something")
            times = gr.Slider(1, 5, value=2, step=1, label="How many times")
            button = gr.Button("Shout", variant="primary")
        with gr.Column():
            result = gr.Textbox(label="Result")
    gr.Examples(examples=[["hello", 3], ["select", 1]], inputs=[words, times])
    button.click(shout, inputs=[words, times], outputs=[result])

demo.launch()
```

Run it with `python -m labs.lab_gradio`. It prints a URL like `http://127.0.0.1:7860`. Open it. That address means "this computer", so only you can see this. Press `Ctrl+C` in the terminal to stop it.

| Code | Meaning |
|---|---|
| `gr.Blocks()` | The page. Everything inside `with` becomes part of it. |
| `gr.Row()`, `gr.Column()` | Layout: side by side, or stacked |
| `gr.Textbox`, `gr.Slider`, `gr.Button`, `gr.Markdown` | Parts of the page, called *components* |
| `gr.Examples` | Clickable sample inputs |
| `button.click(function, inputs, outputs)` | "When clicked, call this function with those inputs' values, and put the result in those outputs" |
| `demo.launch()` | Start the web server |

### Live updates with `yield`

A function that *yields* (Chapter 3) sends each value to the page as it goes.

**Try it.** Replace `shout` with this, and run it again:

```python
import time


def shout(text, times):
    built = ""
    for _ in range(int(times) * 3):
        built += text.upper() + " "
        yield built
        time.sleep(0.3)
```

The result grows word by word. That's how chat apps seem to type. Add `gr.Error` to your toolkit too:

```python
def shout(text, times):
    if not text:
        raise gr.Error("Type something first.")
    return text.upper()
```

It shows a friendly pop-up on the page, not a crash.

## Streaming a model's output

`model.generate` normally returns only once it's completely finished. To show text as it's written, you need two things:

1. **A streamer:** an object that `generate` passes tokens to as it makes them. `TextIteratorStreamer` lets you loop over them as text.
2. **A thread:** the generating and the reading have to happen at once. A *thread* lets one program do two things at a time.

**Think of it like this:** one person is writing letters, while another reads each letter aloud as soon as it's written. If it were one person, they'd have to write the whole page before reading any of it.

**Try it.** Make `labs/lab_threads.py`:

```python
import threading
import time
from queue import Queue

mailbox = Queue()


def worker():
    for word in ["SELECT", "COUNT(*)", "FROM", "head"]:
        time.sleep(0.5)
        mailbox.put(word)
    mailbox.put(None)   # "I'm done"


thread = threading.Thread(target=worker, daemon=True)
thread.start()

while True:
    word = mailbox.get()      # waits until something arrives
    if word is None:
        break
    print(word, flush=True)
thread.join()                 # wait for the thread to finish
```

Run it. Words appear one at a time. `TextIteratorStreamer` is essentially a queue like this one. `daemon=True` means the thread won't stop the program from exiting.

## Build it: `space/app.py`

The app has to run on its own on Hugging Face's servers, with only the files in `space/`. So it can't import from `src/`. It keeps its own copy of the prompt code, and a test makes sure the copy doesn't drift.

```bash
mkdir -p space
```

Create `space/app.py`:

```python
"""Gradio demo: a natural-language question plus a table schema becomes one SQLite query.

Self-contained for Hugging Face Spaces. Set the MODEL_ID Space variable to the merged model
repo; src/ship.py does this when it deploys. The prompt and extraction code mirror
src/prompts.py, and tests/test_prompts.py fails if they drift apart.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("MODEL_ID", "").strip()
MAX_SCHEMA_CHARS = 4000
MAX_QUESTION_CHARS = 500
MAX_NEW_TOKENS = 128
VALIDATION_TIMEOUT_S = 2.0

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a database schema and a question, "
    "reply with one valid SQLite query that answers the question. "
    "Reply with the SQL only: no explanation and no markdown."
)

_FENCE_RE = re.compile(r"```(?:([A-Za-z0-9_+-]+)[ \t]*\n)?(.*?)```", re.S)
_OPEN_FENCE_RE = re.compile(r"^```[A-Za-z0-9_+-]*[ \t]*\n?")
_SQL_START_LINE_RE = re.compile(r"^[ \t]*(?:SELECT|WITH)\b", re.I | re.M)
_SQL_START_ANY_RE = re.compile(r"\b(?:SELECT|WITH)\b")

EXAMPLES = [
    [
        "CREATE TABLE head (age INTEGER, name VARCHAR, born_state VARCHAR)",
        "How many heads of departments are older than 56?",
    ],
    [
        "CREATE TABLE employees (id INTEGER, name VARCHAR, salary REAL, department_id INTEGER); "
        "CREATE TABLE departments (id INTEGER, name VARCHAR)",
        "List the names of employees in the Sales department, highest salary first.",
    ],
    [
        "CREATE TABLE orders (order_id INTEGER, customer VARCHAR, total REAL, order_date VARCHAR)",
        "What is the average order total for each customer?",
    ],
]

_READ_ONLY_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
_BLOCKED_DURING_SETUP = {
    sqlite3.SQLITE_ATTACH,
    sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA,
}


def build_user_message(context: str, question: str) -> str:
    return f"Schema:\n{context.strip()}\n\nQuestion: {question.strip()}"


def _first_statement(sql: str) -> str:
    quote = None
    end = None
    index = 0
    while index < len(sql):
        char = sql[index]
        if quote:
            if char == quote:
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    index += 1
                else:
                    quote = None
        elif char in "'\"`":
            quote = char
        elif char == ";":
            end = index
            break
        index += 1
    if end is not None:
        return sql[:end].strip()
    return re.split(r"\n\s*\n", sql.strip(), maxsplit=1)[0].strip()


def extract_sql(text: str) -> str:
    if not text:
        return ""
    text = text.replace("<|im_end|>", " ").replace("<|endoftext|>", " ").strip()
    fences = _FENCE_RE.findall(text)
    if fences:
        tagged = [body for language, body in fences if language.lower() in ("sql", "sqlite")]
        return _first_statement(tagged[0] if tagged else fences[0][1])
    text = _OPEN_FENCE_RE.sub("", text)
    start = _SQL_START_LINE_RE.search(text) or _SQL_START_ANY_RE.search(text)
    return _first_statement(text[start.start() :] if start else text)
```

You know all of this. `MAX_SCHEMA_CHARS` and `MAX_QUESTION_CHARS` limit how much a stranger can make your free server chew on.

### The second sandbox

A public demo takes SQL from the model *and* a schema from any stranger. So the check here needs its own guard.

```python
def _setup_guard(action, arg1, arg2, database, trigger):
    return sqlite3.SQLITE_DENY if action in _BLOCKED_DURING_SETUP else sqlite3.SQLITE_OK


def _query_guard(action, arg1, arg2, database, trigger):
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _READ_ONLY_ACTIONS else sqlite3.SQLITE_DENY


def validate_sql(schema: str, sql: str) -> str:
    """Check the query against empty tables, in memory, with reads only."""
    if not sql:
        return "**Check:** the model returned no SQL."
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        if hasattr(connection, "setlimit"):
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 5_000_000)
            connection.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        connection.set_authorizer(_setup_guard)
        try:
            connection.executescript(schema)
        except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
            return f"**Check:** your schema did not run in SQLite: `{exc}`"
        connection.set_authorizer(_query_guard)
        deadline = time.monotonic() + VALIDATION_TIMEOUT_S
        connection.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            cursor = connection.execute(sql)
            if cursor.description is None:
                return "**Check:** the output is not a query that returns rows."
            cursor.fetchmany(1)
        except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
            return f"**Check:** the query does not run against this schema: `{exc}`"
        return "**Check:** the query runs against this schema. Review its logic before use."
    finally:
        connection.close()
```

It's the sandbox from Chapter 11, in a simpler form. It only asks: **does this query run against this schema?** It can't say whether the query is *right*, and the message says so plainly: "Review its logic before use." Be honest about what a check can and can't do.

### Loading the model

```python
if not MODEL_ID:
    raise RuntimeError("Set the MODEL_ID Space variable to the fine-tuned model repo.")

TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
MODEL = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
MODEL.eval()
EOS_TOKEN_IDS = [
    TOKENIZER.convert_tokens_to_ids("<|im_end|>"),
    TOKENIZER.convert_tokens_to_ids("<|endoftext|>"),
]
```

This code runs at the top level, not inside a function, so the model loads once when the server starts. That's what you want, so each request doesn't need to reload it. The free server has a CPU only, so it's `float32`.

The model's name comes from an environment variable, set by `ship.py`. The same file can serve any model.

### The function behind the button

```python
def generate_sql(schema: str, question: str):
    """Stream the query as it is generated, then validate the final SQL."""
    schema = (schema or "").strip()
    question = (question or "").strip()
    if not schema or not question:
        raise gr.Error("Enter both a schema and a question.")
    if len(schema) > MAX_SCHEMA_CHARS:
        raise gr.Error(f"Keep the schema under {MAX_SCHEMA_CHARS} characters.")
    if len(question) > MAX_QUESTION_CHARS:
        raise gr.Error(f"Keep the question under {MAX_QUESTION_CHARS} characters.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(schema, question)},
    ]
    text = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = TOKENIZER(text, return_tensors="pt", add_special_tokens=False)
    streamer = TextIteratorStreamer(TOKENIZER, skip_prompt=True, skip_special_tokens=True)
    failures: list[Exception] = []

    def worker() -> None:
        try:
            MODEL.generate(
                **inputs,
                streamer=streamer,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=TOKENIZER.pad_token_id,
                eos_token_id=EOS_TOKEN_IDS,
            )
        except Exception as exc:
            failures.append(exc)
            streamer.end()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    partial = ""
    for chunk in streamer:
        partial += chunk
        yield partial, "Generating..."
    thread.join()
    if failures:
        raise gr.Error(f"Generation failed: {failures[0]}")
    sql = extract_sql(partial)
    yield sql, validate_sql(schema, sql)
```

The steps:

1. **Check the inputs**, using `gr.Error` for a friendly message.
2. **Build the prompt** the same way as training.
3. **Start `generate` in a thread,** with a streamer. Same settings as your exam.
4. **Loop over the streamer,** yielding the partial text. The page updates live.
5. **At the end,** clean the text with `extract_sql`, validate it, and yield the final result.

**A subtle failure case:** if `generate` crashes in the thread, then nothing else would ever signal the streamer, and the loop would wait forever. So `except` records the error, and calls `streamer.end()` to release the loop. The main thread then raises it. Errors in threads don't travel on their own, and you have to carry them across.

### The page

```python
with gr.Blocks(title="Text to SQL") as demo:
    gr.Markdown(
        "# Text to SQL\n"
        "Paste `CREATE TABLE` statements, ask a question, and get one SQLite query from a "
        f"tiny fine-tuned model ([{MODEL_ID}](https://huggingface.co/{MODEL_ID})). "
        "It runs on a free CPU, so expect a few seconds. The query is only checked against "
        "your schema, never run on real data, so review it before use."
    )
    with gr.Row():
        with gr.Column():
            schema_input = gr.Textbox(
                label="Schema",
                lines=6,
                placeholder="CREATE TABLE head (age INTEGER, name VARCHAR)",
            )
            question_input = gr.Textbox(
                label="Question",
                lines=2,
                placeholder="How many heads of departments are older than 56?",
            )
            submit = gr.Button("Generate SQL", variant="primary")
        with gr.Column():
            sql_output = gr.Code(label="Generated SQL", language="sql", interactive=False)
            check_output = gr.Markdown()
    gr.Examples(examples=EXAMPLES, inputs=[schema_input, question_input], cache_examples=False)
    submit.click(
        generate_sql,
        inputs=[schema_input, question_input],
        outputs=[sql_output, check_output],
    )

demo.queue(max_size=16)

if __name__ == "__main__":
    demo.launch()
```

`gr.Code` shows text with SQL colouring. `demo.queue(max_size=16)` makes visitors wait their turn, rather than overloading a small CPU.

## The other two Space files

**Create `space/requirements.txt`:**

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.11.0+cpu
transformers==5.22.1
accelerate==1.15.0
huggingface_hub==2.4.0
gradio==6.31.0
```

The Space installs these when it builds. The first line adds PyTorch's CPU download site, because a free Space has no GPU, and the CPU build is much smaller. Only what the app needs is listed.

**Create `space/README.md`:**

```markdown
---
title: Text to SQL Demo
emoji: 🗄️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Turn a question plus a table schema into SQLite.
---

# Text to SQL Demo

Paste `CREATE TABLE` statements and a question to get one SQLite query from a fine-tuned
Qwen2.5-0.5B model. Runs on the free CPU tier.

The app reads the model repo from the `MODEL_ID` Space variable. `python -m src.ship --action space`
sets it when it deploys. To deploy by hand, add `MODEL_ID` under Settings > Variables.

Generated queries are checked against empty in-memory tables with reads only. They never run on
real data, so review them before use.
```

The front matter tells Spaces how to run it: which framework and version (`sdk`, `sdk_version`), which Python, and which file to start. `sdk_version` must match the Gradio version in `requirements.txt`, and there's a test for that.

## Check it

```bash
diff space/app.py answer-key/space/app.py
diff space/requirements.txt answer-key/space/requirements.txt
diff space/README.md answer-key/space/README.md
```

**Try it.** Run the demo on your laptop, using the base model, before you've deployed anything:

```bash
MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct python space/app.py
```

Open the URL. Click an example, then **Generate SQL**. Watch the query appear piece by piece. Then try your own tables and questions. Try to make it fail: empty boxes, a broken schema, or a very long question.

Next, try **your** fine-tuned model, if you pushed it:

```bash
MODEL_ID=YOUR-USERNAME/qwen2.5-0.5b-text-to-sql python space/app.py
```

Compare the two on the same questions. That's the difference your training made, on screen. Stop with `Ctrl+C`.

**Break it.** Run with no model set:

```bash
python space/app.py
```

It stops immediately, with a message saying what to do.

## Drift tests: how two copies stay equal

`app.py` holds a copy of `extract_sql`. Copies drift apart over time: somebody fixes a bug in one, and forgets the other. Then the demo behaves differently from what you tested. So a test compares them.

But it doesn't compare the text, because a comment or a blank line shouldn't fail it. It compares the code's *structure*, using Python's `ast` module (Abstract Syntax Tree), which reads code as data.

**Try it.** In `python`:

```python
>>> import ast
>>> tree = ast.parse("def f(a):\n    # a comment\n    return a + 1\n")
>>> tree.body[0].name
'f'
>>> ast.dump(ast.parse("x = 1  # note").body[0]) == ast.dump(ast.parse("x = 1").body[0])
True
>>> ast.dump(ast.parse("x = 1").body[0]) == ast.dump(ast.parse("x = 2").body[0])
False
```

Comments and spacing vanish. Only the meaning stays. Now all of `tests/test_prompts.py` can run:

```bash
python -m pytest tests/test_prompts.py
```

`TestSpaceDrift` has three tests: the shared code matches, the pinned versions match, and the SDK version matches the Gradio pin.

**Break it.** Add a word to `SYSTEM_PROMPT` in `space/app.py` only. Run the test, and see which name it reports. Undo it.

## Spaces: put it online

A **Space** is a repo that Hugging Face runs for you. You upload the files, it installs the requirements, and it runs `app.py` at a public address. The free tier gives you CPU, and a Space goes to sleep after a period with no visitors. It wakes up on the next visit, which takes a minute or so.

The function you already wrote, `deploy_space`, does three things:

1. **`create_repo(repo_type="space", space_sdk="gradio")`** makes the Space.
2. **`add_space_variable(key="MODEL_ID", ...)`** sets the environment variable. A *variable* is public, and suits non-secrets. A *secret* is hidden, and it's for tokens. Your model is public, so the Space needs no token.
3. **`upload_folder`** uploads the `space/` folder, and that triggers a build.

**This publishes a public demo.** Your real model has to be public, or the Space can't load it. On your laptop, with `HF_TOKEN` set:

```bash
python -m src.ship --config configs/lora_qwen05b.yaml --action space
```

Open the URL it prints. You'll see **Building**. Click **Logs** to watch `pip` install your requirements. When it says **Running**, try it out.

If the build fails, the logs say why. Common causes are a version that can't be installed, or the `MODEL_ID` model being private.

**Send the link to someone.** You built a thing that works on the internet.

```bash
git add -A
git commit -m "Add the Gradio demo"
git push
```

## You're done when

- [ ] You can build a small Gradio page with inputs, a button and an output.
- [ ] You can explain why streaming needs a thread.
- [ ] You can explain what `streamer.end()` in the `except` block protects against.
- [ ] You ran the demo locally, and compared the base model with yours.
- [ ] All of `tests/test_prompts.py` passes.
- [ ] You can explain why the drift test uses `ast` rather than comparing text.
- [ ] Your Space is running, if you chose to publish it.

Next: [Chapter 36: `report.py` and the statistics](36-report-and-stats.md)
