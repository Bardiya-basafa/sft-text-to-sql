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
