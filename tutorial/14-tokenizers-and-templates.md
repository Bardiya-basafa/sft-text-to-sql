# Chapter 14: Tokenizers and chat templates

**Runs on:** your laptop. Only small files get downloaded here.

## Models don't read letters

A model only works with numbers. So text must be turned into numbers first. A **tokenizer** does that.

**Think of it like this:** Lego. The tokenizer breaks text into a fixed set of bricks, and each brick has a
number printed on it. The model only ever sees the numbers. When it replies, the tokenizer turns numbers back
into text.

Each brick is called a *token*. A token might be a word, part of a word, or a single symbol.

Why not whole words? There are too many words, and new ones appear constantly. With word-pieces, a fixed set
of about 150,000 bricks can build any text at all.

## Tokenize some text

**Try it.** Make `labs/lab_tokens.py`:

```python
from transformers import AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)

text = "SELECT COUNT(*) FROM head WHERE age > 56"
ids = tok(text, add_special_tokens=False)["input_ids"]

print("ids:    ", ids)
print("tokens: ", tok.convert_ids_to_tokens(ids))
print("back:   ", tok.decode(ids))
print("count:  ", len(ids), "tokens from", len(text), "characters")
print("vocab:  ", len(tok))
```

Run it with `python -m labs.lab_tokens`.

What you should see: a list of numbers, then the pieces those numbers stand for, then your original text again.

You'll probably see a strange `Ġ` in the pieces. It marks a space at the start of a token, so `ĠFROM` means
" FROM". Also notice that `56` may be split into separate digits. That's the sort of thing you can only learn
by looking.

`AutoTokenizer.from_pretrained` means "work out which kind of tokenizer this repo uses, and load it". The
`Auto` classes all do this.

**Try this:** change `text`, and look at how these get split: `"antidisestablishmentarianism"`,
`"SELECT"`, `"select"`, and `"head_of_department"`. Rare words take several tokens.

### Why you care about token counts

A longer text means more tokens, which means more memory and more time. The model also has to fit a whole
batch into the same length. So later you'll measure how long your examples are, and choose a maximum length.
That's Chapter 23.

## Special tokens

Some bricks aren't text. They're signals. Add this to your lab:

```python
print("--- special tokens")
for special in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]:
    print(special, tok.convert_tokens_to_ids(special))
print("pad:", tok.pad_token, "eos:", tok.eos_token)
```

| Token | Meaning |
|---|---|
| `<\|im_start\|>` | "A new message starts here" |
| `<\|im_end\|>` | "That message is finished". **This is how the model says it's done.** |
| `<\|endoftext\|>` | "The whole text is finished" |

The *pad* token is filler, explained below. *eos* means "end of sequence".

## Chat templates

Chat models expect a conversation in a very particular format. A *chat template* converts a tidy list of
messages into that exact text.

Add this:

```python
print("--- a chat")
messages = [
    {"role": "system", "content": "You write SQL."},
    {"role": "user", "content": "How many rows?"},
    {"role": "assistant", "content": "SELECT COUNT(*) FROM t"},
]
print(tok.apply_chat_template(messages, tokenize=False))
```

You should see:

```text
<|im_start|>system
You write SQL.<|im_end|>
<|im_start|>user
How many rows?<|im_end|>
<|im_start|>assistant
SELECT COUNT(*) FROM t<|im_end|>
```

The three *roles* are:

- **system:** background instructions, the job description.
- **user:** what the person says.
- **assistant:** what the model replies.

This is the shape of all your training data: one system message, one user message and one assistant message.

### The generation prompt

To ask the model to reply, the text must end right where its reply should begin. Add this:

```python
print("--- asking for a reply")
prompt = messages[:-1]
print(tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True))
```

It ends with:

```text
<|im_start|>assistant
```

That final line is the cue. `add_generation_prompt=True` adds it. Training uses the complete conversation,
and generating uses this cut-off form.

### Trap: the hidden system prompt

**Break it.** Add this, with no system message:

```python
print("--- no system message")
print(tok.apply_chat_template(
    [{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True
))
```

A system message appears that you never wrote: something like "You are Qwen, created by Alibaba Cloud...".
The template inserts it if you don't provide your own. If your training and your exam were inconsistent about
this, the model would see different things. So the project always sends its own system message.

### Trap: rendering versus tokenizing

In Transformers version 5, `apply_chat_template(..., tokenize=True)` returns a richer object, not a plain list
of numbers. The project avoids any confusion by always using two separate steps:

```python
text = tok.apply_chat_template(messages, tokenize=False)
ids = tok(text, add_special_tokens=False)["input_ids"]
print("--- token count:", len(ids))
```

`add_special_tokens=False` matters here. The template already wrote the special tokens into the text, so this
prevents any from being added twice.

## Jinja: the template language

Print the template itself:

```python
print("--- the template")
print(tok.chat_template)
```

It's a program written in **Jinja**, a small language for filling in text. Most of this template handles tools
you aren't using. Just learn enough Jinja to read it.

**Try it.** Make `labs/lab_jinja.py`:

```python
from jinja2 import Template

template = Template(
    "{% for m in messages %}"
    "[{{ m['role'] }}] {{ m['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}[assistant] {% endif %}"
)

print(template.render(
    messages=[{"role": "user", "content": "Hi"}],
    add_generation_prompt=True,
))
```

Run it. You should see:

```text
[user] Hi
[assistant] 
```

The rules:

| Syntax | Meaning |
|---|---|
| `{{ value }}` | Print this value |
| `{% for ... %} ... {% endfor %}` | A loop |
| `{% if ... %} ... {% endif %}` | A condition |
| `{%- ... -%}`, `{{- ... -}}` | The same, but the `-` removes whitespace next to the tag |

Those whitespace dashes are all over real templates. A chat template has to produce *exact* text, and a stray
newline would change the tokens.

**Try this:** set `add_generation_prompt=False`, and the last line disappears.

## Padding: making a batch rectangular

A GPU works on a *batch*, several examples at once, and a batch must be a neat rectangle. But texts have
different lengths. So you fill the short ones with a meaningless *pad* token.

**Try it.** Make `labs/lab_padding.py`:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775"
)
texts = ["SELECT", "SELECT COUNT(*) FROM t"]

for side in ("right", "left"):
    tok.padding_side = side
    batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    print(side)
    print("  input_ids:     ", batch["input_ids"].tolist())
    print("  attention_mask:", batch["attention_mask"].tolist())
```

Run it. `return_tensors="pt"` returns PyTorch tensors, which Chapter 17 explains.

- The pad token's number appears on the right side in the first case, and on the left in the second.
- `attention_mask` has `1` for real tokens and `0` for padding. It tells the model "ignore these".

**Which side you pad on matters enormously:**

| Task | Pad on | Why |
|---|---|---|
| **Training** | Right | The whole example is known, and this is the simplest layout |
| **Generating** | Left | The model continues from the *end* of the row, so the end must be real text |

If you pad on the right when generating, the model is asked to continue from a row of padding, and the output
for short prompts turns to garbage. You'll see this happen in Chapter 18. That's why `generate.py` sets
`tokenizer.padding_side = "left"` and `train.py` sets `"right"`.

## You're done when

- [ ] You can turn text into token ids and back again.
- [ ] You can explain what `<|im_end|>` is for.
- [ ] You can write the rendered form of a three-message chat, by hand.
- [ ] You can explain `add_generation_prompt`.
- [ ] You can explain why the project always sends a system message.
- [ ] You can explain why generation pads on the left and training on the right.
- [ ] You can read `{% for %}`, `{% if %}` and `{{ }}` in a template.

Next: [Chapter 15: `prompts.py`](15-prompts.md)
