# Chapter 15: `prompts.py`

**Runs on:** your laptop.

This small file has an outsized job: it's the single source of truth for how you talk to the model and how you
read its reply. The baseline, the training, the final exam and the demo all use it.

## Why one shared file matters

Imagine the exam asks questions in a different format than the training did. Your score drops, and you can't tell
whether the model got worse or the wording changed. If everything goes through a single file, that can't happen.

## Build it: the prompts

Create `src/prompts.py`:

```python
"""Prompt format and SQL extraction. Baseline, training, eval and the demo all share these.

An explicit system message is always sent because Qwen's chat template otherwise
injects its default "You are Qwen..." system prompt.

space/app.py keeps its own copy of the prompt and extraction code so the Space stays
self-contained; tests/test_prompts.py fails if the two copies drift apart.
"""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a database schema and a question, "
    "reply with one valid SQLite query that answers the question. "
    "Reply with the SQL only: no explanation and no markdown."
)
```

This is the job description. Each sentence does something. "SQLite" names the dialect. "One valid query" discourages
several. "SQL only" discourages chatty essays.

## Build it: the training template

```python
# Used only if TRL's own patched template is unavailable. It renders the same text as
# Qwen's template for system/user/assistant messages and adds the generation markers
# that assistant_only_loss needs. src/train.py checks that equivalence before training.
TRAINING_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "{{- '<|im_start|>assistant\n' -}}"
    "{% generation %}"
    "{{- message['content'] + '<|im_end|>' -}}"
    "{% endgeneration %}"
    "{{- '\n' -}}"
    "{%- else -%}"
    "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\n' -}}"
    "{%- endif -%}"
)
```

You know enough Jinja to read this. It loops over messages. A non-assistant message is written as
`<|im_start|>role\ncontent<|im_end|>\n`. An assistant message is the same, but with one new thing around it:

```text
{% generation %} ... {% endgeneration %}
```

This isn't normal Jinja. Transformers added these two tags for one purpose: to mark **the part the model is supposed
to learn to write.**

Think about what training should do. The model sees the system prompt, the schema, the question and the answer. You
don't want it graded on predicting the system prompt. You only want it graded on writing the answer. These tags tell
the training code which tokens count. The tags surround the answer *and* `<|im_end|>`, so it also learns when to stop.
Chapter 29 shows the rest of this mechanism.

Notice `<|im_start|>assistant\n` is outside the tags, since that part is given to the model rather than written by it.

## Build it: building messages

```python
_FENCE_RE = re.compile(r"```(?:([A-Za-z0-9_+-]+)[ \t]*\n)?(.*?)```", re.S)
_OPEN_FENCE_RE = re.compile(r"^```[A-Za-z0-9_+-]*[ \t]*\n?")
_SQL_START_LINE_RE = re.compile(r"^[ \t]*(?:SELECT|WITH)\b", re.I | re.M)
_SQL_START_ANY_RE = re.compile(r"\b(?:SELECT|WITH)\b")


def build_user_message(context: str, question: str) -> str:
    return f"Schema:\n{context.strip()}\n\nQuestion: {question.strip()}"


def build_prompt_messages(context: str, question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(context, question)},
    ]


def build_chat_messages(context: str, question: str, answer: str) -> list[dict[str, str]]:
    return [
        *build_prompt_messages(context, question),
        {"role": "assistant", "content": answer.strip()},
    ]
```

- **`build_user_message`** formats the input.
- **`build_prompt_messages`** makes the system and user messages. Generating uses this.
- **`build_chat_messages`** adds the correct answer. Training uses this. It calls the function above rather than
  copying it, so the two can't differ.

## Build it: finding the SQL in a reply

Before training, the model loves to write things like:

````text
Sure! Here's the query:

```sql
SELECT COUNT(*) FROM head WHERE age > 56;
```

This counts the heads older than 56.
````

You need just the SQL. It would be unfair to mark that wrong. So both the base model and the fine-tuned model go through
the same cleaning. Then the score measures whether the SQL is right, not how it's wrapped.

```python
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
```

**`_first_statement`** keeps only the first SQL statement. The simple idea "cut at the first `;`" fails, because a `;`
can be inside a string: `WHERE b = 'x;y'`. So this walks through one character at a time, and remembers whether it's
inside quotes.

- `quote` holds the quote character we're currently inside, or `None`.
- Inside quotes, it only looks for the closing quote. A doubled quote (`''`) is an escaped quote, so it skips both.
- Outside quotes, a quote character starts a string, and a `;` marks the end.

If there's no semicolon, the last line takes everything up to the first blank line. So `SELECT a FROM t\n\nThis returns a.`
gives you only the query. `\n\s*\n` means a newline, optional spaces, and another newline.

```python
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

**`extract_sql`** tries strategies from most certain to least:

1. Remove leftover special tokens.
2. **Is there a closed code fence?** Prefer one labelled `sql` or `sqlite`. Otherwise take the first fence.
3. **Is there an unclosed fence?** This happens when the model hits its length limit partway through. Remove the opening.
4. **Find where the SQL starts.** First try a line starting with `SELECT` or `WITH`, in any case. Failing that, look for
   those words in capitals anywhere.
5. **If nothing looks like SQL**, pass the text through as it is. It will fail when it runs, and that's the right result.

Why must the anywhere-search be capitals only? Think about "Here's one with a join: SELECT ...". A case-insensitive search
would start at the word "with", and that isn't SQL. At the start of a line a lowercase match is safe enough, but in the
middle of a sentence you need capitals.

`A or B` uses `A` if it found something, and otherwise `B`. That's the "falsey" rule from Chapter 3: no match is `None`.

## Check it

```bash
diff src/prompts.py answer-key/src/prompts.py
```

**Try it.** Make `labs/lab_prompts.py`:

````python
from transformers import AutoTokenizer

from src.prompts import build_chat_messages, build_prompt_messages, extract_sql

tok = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775"
)

context = "CREATE TABLE head (age INTEGER)"
question = "How many heads are older than 56?"
answer = "SELECT COUNT(*) FROM head WHERE age > 56"

print("=== what training sees")
print(tok.apply_chat_template(build_chat_messages(context, question, answer), tokenize=False))

print("=== what generation sees")
print(tok.apply_chat_template(
    build_prompt_messages(context, question), tokenize=False, add_generation_prompt=True
))

print("=== extraction")
for reply in [
    "SELECT a FROM t;",
    "```sql\nSELECT a FROM t;\n```",
    "Here you go:\n```sql\nSELECT a FROM t\n```\nThis counts rows.",
    "```python\nprint(1)\n```\n```sql\nSELECT a FROM t\n```",
    "```sql\nSELECT a FROM t",
    "The query is SELECT a FROM t",
    "SELECT a FROM t\n\nThis returns a.",
    "SELECT a FROM t WHERE b = 'x;y'; DROP TABLE t",
    "I cannot help with that.",
]:
    print(repr(reply), "->", repr(extract_sql(reply)))
````

Run it with `python -m labs.lab_prompts`.

The first two sections show you the exact text the model sees. Spend some time on this, because you're looking at the
real interface between you and the model.

Every extraction should give `'SELECT a FROM t'`, except these two:

- The `x;y` one should give `"SELECT a FROM t WHERE b = 'x;y'"`. The semicolon inside quotes is kept, and the `DROP TABLE`
  is cut off.
- The last one passes through unchanged as `'I cannot help with that.'`.

**Break it.** In `_first_statement`, replace the whole function body with a naive version:

```python
    return sql.split(";")[0].strip()
```

Run the lab. The `x;y` query is now cut in half: `SELECT a FROM t WHERE b = 'x`. Now undo it with `git` or your editor, and
check that `diff` is silent again.

## Build it: the tests

```bash
cp answer-key/tests/test_prompts.py tests/test_prompts.py
python -m pytest tests/test_prompts.py -k "not TestSpaceDrift"
```

The `-k` filter skips one class of tests, which needs `space/app.py`. You'll write that in Chapter 35.

Open the file and read it. `TestExtractSql` uses `parametrize`, with every shape of reply listed as a pair of input and
expected output. When you later meet a new way the model mangles its output, you add one line here.

`TestTrainingTemplate.test_markers_cover_the_end_of_turn_token` checks that `<|im_end|>` is inside the generation tags and
`<|im_start|>` isn't. This is a test of the point made earlier: the model must learn to stop.

If a test fails and `diff` is silent, send Claude the output.

```bash
git add -A
git commit -m "Add prompts and SQL extraction"
git push
```

## You're done when

- [ ] You can explain why every part of the project uses the same prompt code.
- [ ] You can explain what `{% generation %}` marks, and why `<|im_end|>` is inside it.
- [ ] You can explain why `_first_statement` walks character by character.
- [ ] You can list `extract_sql`'s strategies, in order.
- [ ] You can explain why extraction is applied equally to both models, and why that's fair.
- [ ] Your `diff` is silent, and the tests pass, or you've reported the failure.

Next: [Chapter 16: Notebooks, Colab and Kaggle](16-colab-and-kaggle.md)
