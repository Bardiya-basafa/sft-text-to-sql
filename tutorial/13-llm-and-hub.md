# Chapter 13: What an LLM is, and the Hugging Face Hub

**Runs on:** your laptop.

## What a language model actually does

A *large language model* (LLM) does one thing: **given some text, it guesses what comes next.**

That's all. It's autocomplete, made enormously good.

**Think of it like this:** I say "The cat sat on the...", and you think "mat". You didn't look it up.
You've heard so many sentences that the next word feels obvious. A language model works the same way,
except its "feeling" is a list of probabilities over every word it knows:

```text
"The cat sat on the"  -->   mat 41%    floor 12%    couch 9%    roof 3%    ...
```

To write a whole answer, it does this in a loop:

1. Read the text so far.
2. Guess the next piece.
3. Add that piece to the text.
4. Go back to step 1, and stop when it produces a special "I'm finished" piece.

There's no filing cabinet of facts in there, and no understanding of SQL rules. There are only
probabilities, learned from seeing a very large amount of text. You will run this loop by hand in
Chapter 18.

## Weights: the model's memory

Those probabilities come from a giant pile of numbers called *weights* or *parameters*.

**Think of it like this:** a sound-mixing desk with half a billion knobs. Text goes in one end, flows
through all the knobs, and probabilities come out the other end. Nobody set the knobs by hand. Training
turned them, tiny bit by tiny bit, until the output got good.

The "0.5B" in the model's name means about 0.5 billion of these. A model file is mostly just these
numbers, saved in order.

The arithmetic is worth remembering, because it decides whether things fit on a GPU:

| How each number is stored | Bytes per number | 0.5 billion numbers take |
|---|---|---|
| 32-bit float | 4 | about 2 GB |
| 16-bit float | 2 | about 1 GB |
| 4-bit | 0.5 | about 0.25 GB |

## What's inside: a stack of blocks

You don't need the maths for this project, but you do need the *names*, because you'll choose which parts
to train.

```text
  text pieces (tokens)
        |
   embedding layer       turns each piece into a list of numbers
        |
  +-----v-----+
  |  Block 1  |          each block has two parts:
  |           |
  | attention |          "look at the other words"
  |    MLP    |          "think about what you found"
  +-----------+
        |
       ...               the same block, repeated many times
        |
  +-----v-----+
  |  Block N  |
  +-----------+
        |
     lm_head             turns numbers back into probabilities for the next piece
```

**Attention** lets each word look at the other words and decide which ones matter. In "How many heads are
older than 56?", the word "older" needs to find "56". Attention has four sets of knobs:

| Name | Short for | Job |
|---|---|---|
| `q_proj` | query | "What am I looking for?" |
| `k_proj` | key | "What do I offer to others?" |
| `v_proj` | value | "What information do I pass on?" |
| `o_proj` | output | Tidies up the combined result |

**The MLP** is plain number-crunching that happens to each word separately. It also has three sets of
knobs:

| Name | Job |
|---|---|
| `up_proj` | Expands the numbers into a bigger space |
| `gate_proj` | Decides which of them to let through |
| `down_proj` | Squeezes them back down |

`proj` is short for "projection", which is a fancy word for a layer that multiplies numbers by a big table
of weights.

Those seven names are exactly what's in your config file later:

```yaml
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

## The model's name

`Qwen/Qwen2.5-0.5B-Instruct` breaks down like this:

| Part | Meaning |
|---|---|
| `Qwen/` | The organization that published it |
| `Qwen2.5` | The model family and version |
| `0.5B` | About 0.5 billion parameters |
| `Instruct` | Already trained to follow instructions in a chat format, rather than just continue text |

## Hugging Face Hub: GitHub for AI

**Hugging Face** is a company. The **Hub**, at <https://huggingface.co>, is its website, and it works like
GitHub, but for AI. It's built on Git, and it stores huge files well.

It has three kinds of repo:

| Kind | Holds | URL looks like |
|---|---|---|
| Model | Weights and settings | `huggingface.co/Qwen/Qwen2.5-0.5B-Instruct` |
| Dataset | Data | `huggingface.co/datasets/b-mc2/sql-create-context` |
| Space | A running web app | `huggingface.co/spaces/you/text-to-sql-demo` |

This project uses all three, and it stores its progress there too.

**Try it.** Open these pages in a browser and look around.

1. <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>. The front page is the *model card*. Read it. Click
   **Files and versions**, and find:

   | File | What it is |
   |---|---|
   | `config.json` | The model's shape: how many blocks, how wide |
   | `generation_config.json` | Default settings for writing text |
   | `model.safetensors` | The weights: the half a billion numbers |
   | `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json` | How text gets cut into pieces |
   | `README.md` | The model card you just read |
   | `LICENSE` | What you're allowed to do with it |

2. Click **History** on that same page. Every change is a commit with a long hash, just like Git.

3. <https://huggingface.co/datasets/b-mc2/sql-create-context>. The page shows a preview table of the
   rows. Click around, and read some questions and answers.

### Revisions: pinning a model like a package

Someone could update a model repo tomorrow. To make sure you always get the same thing, you use the commit
hash, which is called a *revision*:

```yaml
model:
  name: Qwen/Qwen2.5-0.5B-Instruct
  revision: 7ae557604adf67be50417f59c2c2f167def9a775
```

It's the same idea as `transformers==5.22.1`. Your results can be reproduced later.

### Licences

Software and data have licences, which say what you can do with them. Qwen's is Apache 2.0 and the
dataset's is CC BY 4.0. Both allow this project, and CC BY requires crediting the source. That's why the
model card you publish later credits them. Check the licence every time you use someone's model or data.

## Make your account and token

**Build it.**

1. Sign up at <https://huggingface.co/join>.
2. Your **username** is the name in your profile URL: `huggingface.co/your-username`. It's what appears in
   repo names. **It isn't your email address.** The project never asks you to type it, because it works it
   out from your token.
3. Create a token at <https://huggingface.co/settings/tokens>. Click **Create new token**, choose the
   **Write** type, and name it `text-to-sql`. Copy it now, because it's only shown once.

A *token* is a long password that a program uses to act as you. A write token can create and delete repos
on your account. So treat it like your real password:

- Don't paste it into code, a notebook cell, a chat, or a screenshot.
- If it ever leaks, go to that page and delete it. Deleting is instant, and you can make a new one.

### Give the token to the terminal

**Build it.**

```bash
read -s HF_TOKEN
```

The cursor sits there and your typing is invisible. Paste the token and press Enter. `-s` means "silent",
and because you never typed the token as part of a command, it stays out of your shell history.

```bash
export HF_TOKEN
```

Now programs you start can read it. You'll repeat these two lines in any new terminal that needs it.

## Install the AI packages

Time to install everything from `requirements.txt`. On a laptop there's one trick. `torch` is a dependency
of several of these packages, and by default pip fetches a GPU build, which is several gigabytes. So install
the small CPU build first, and pip will then keep it.

**Build it.**

```bash
cd ~/text-to-sql-rebuild
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

This takes a few minutes and uses a couple of gigabytes. If `pip` fails, copy the whole error and send it to
Claude. A version clash here is a real finding, since this exact install hasn't been tried on your machine.

**Check it.**

```bash
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
```

You should see a torch version containing `+cpu`, then `5.22.1`, then `False`. `False` is right: there's
no GPU in this install.

## Talk to the Hub from Python

**Try it.** Make `labs/lab_hub_read.py`:

```python
import json

from huggingface_hub import HfApi, hf_hub_download

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

print("I am:", HfApi().whoami()["name"])

path = hf_hub_download(repo_id=NAME, filename="config.json", revision=REVISION)
print("Saved at:", path)
config = json.load(open(path, encoding="utf-8"))
for key in ["model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size"]:
    print(f"{key}: {config[key]}")

path = hf_hub_download(repo_id=NAME, filename="generation_config.json", revision=REVISION)
print(json.dumps(json.load(open(path, encoding="utf-8")), indent=2))
```

Run it with `python -m labs.lab_hub_read`.

What you should see:

- **`I am:`** your real username, worked out from the token. That's the same trick the project uses.
- **`Saved at:`** a path under `~/.cache/huggingface/`. That's the *cache*. Downloads land there once, and
  later requests reuse them.
- **The model's shape**, such as how many blocks it has (`num_hidden_layers`).
- **The generation settings.** Look for `do_sample` being true and a `repetition_penalty` above 1. Remember
  these. Chapter 18 explains why they would quietly ruin your exam if you left them on.

Have a look at how much the cache holds:

```bash
du -sh ~/.cache/huggingface/
```

`du -sh` shows a folder's total size. This folder will get bigger as you go. If you ever need the space
back, it's safe to delete, because it's only a cache.

## You're done when

- [ ] You can describe the "guess the next piece, in a loop" idea to someone else.
- [ ] You can explain why 0.5 billion weights at 4 bytes each takes about 2 GB.
- [ ] You can name the seven layer types, and say which are attention and which are MLP.
- [ ] You've browsed the model page, its files and its history, and you can say what `config.json` holds.
- [ ] You can explain what a revision is, and why this project pins one.
- [ ] Your token works: your lab printed your real username.
- [ ] Your token isn't in any file.

Next: [Chapter 14: Tokenizers and chat templates](14-tokenizers-and-templates.md)
