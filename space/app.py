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


if not MODEL_ID:
    raise RuntimeError("Set the MODEL_ID Space variable to the fine-tuned model repo.")

TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
MODEL = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
MODEL.eval()
EOS_TOKEN_IDS = [
    TOKENIZER.convert_tokens_to_ids("<|im_end|>"),
    TOKENIZER.convert_tokens_to_ids("<|endoftext|>"),
]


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
