# Build It Yourself: Teach a Tiny Model a New Job

This tutorial takes you from "I have never used any of these tools" to "I rebuilt the whole
project with my own hands, and I understand every line."

You will start with an empty folder. By the end you will have:

- a small AI model that turns English questions into SQL
- a fair exam that measures how good it is
- a training pipeline that survives your free GPU disconnecting
- a public model page and a live demo on the internet
- a GitHub repo that tests itself on every push

Nothing here costs money.

## Read this first

**1. The two folders.** The finished project is the folder this tutorial sits in. Treat it as the
answer key and don't change it. You will build your own copy in a new folder,
`~/text-to-sql-rebuild`. After you write each file, you compare it with the answer key using one
command, so a typing mistake never stays hidden for long.

**2. Nobody has run this yet.** The project was written without being executed, and the labs in
this tutorial were too. That includes the tests. Your run is the first real run. So when something
fails, it could be your typing or it could be a real bug in the code. The tutorial gives you one
simple way to tell them apart:

> Run the `diff` command for that file. If `diff` shows your file differs, fix your typing.
> If `diff` shows no differences and it still fails, you found a bug in the original. Copy the
> error and send it to Claude. Finding those is part of the job.

Expected outputs in the labs were worked out by reading the code. Where a number depends on the
model or your machine, the chapter says so.

**3. Commands are for bash.** Your terminal opens a different shell, called fish. Chapter 2 explains
what that means. The short version is to type `bash` when you open a terminal.

## How each chapter works

Every chapter uses the same four labels:

| Label | What you do |
|---|---|
| **Try it** | Run something small to see how a tool behaves |
| **Build it** | Add real code to your project |
| **Break it** | Break something on purpose and watch what happens |
| **Check it** | Confirm your work before moving on |

Please type the code rather than pasting it, at least for the first few chapters. Your fingers
learn things your eyes skip. The exceptions are long test files and notebooks, which the chapter
tells you to copy and then read.

Each chapter ends with "You're done when", a short list of things you should now be able to do.
Don't move on until you can do them.

## What you need

| Thing | Notes |
|---|---|
| Your Linux laptop | 8 GB of RAM or more is comfortable. About 10 GB of free disk. |
| Python 3.11 or newer | Chapter 3 checks this. The project targets 3.13. |
| GitHub account | Free. Chapter 6. |
| Hugging Face account | Free. Chapter 13. |
| Google account | Free, for Colab. Chapter 16. |
| Kaggle account | Free, and optional. Chapter 16. |
| Weights & Biases account | Free. Chapter 30. |

You don't need a GPU on your laptop. The chapters that need one use Google's free GPU.

## The chapters

Times are rough guesses for a complete beginner.

### Part 1: Your workbench

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 1 | [The big picture](01-big-picture.md) | Reading | 30 min |
| 2 | [The terminal](02-terminal.md) | Laptop | 1-2 h |
| 3 | [Python: the language](03-python-language.md) | Laptop | 3-5 h |
| 4 | [Python: the standard library](04-python-standard-library.md) | Laptop | 2-3 h |
| 5 | [Virtual environments and packages](05-venv-and-packages.md) | Laptop | 1 h |
| 6 | [Git and GitHub](06-git-and-github.md) | Laptop | 2 h |

### Part 2: The judge (SQL scoring, no AI yet)

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 7 | [SQL and SQLite from zero](07-sql-and-sqlite.md) | Laptop | 2-3 h |
| 8 | [Regular expressions from zero](08-regex.md) | Laptop | 1-2 h |
| 9 | [`sql_eval.py` part 1: comparing text and rows](09-sql-eval-compare.md) | Laptop | 1-2 h |
| 10 | [`sql_eval.py` part 2: why empty tables lie](10-sql-eval-fake-data.md) | Laptop | 2 h |
| 11 | [`sql_eval.py` part 3: the safe sandbox](11-sql-eval-sandbox.md) | Laptop | 2 h |
| 12 | [Testing with pytest](12-pytest.md) | Laptop | 1-2 h |

### Part 3: Talking to the model

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 13 | [What an LLM is, and the Hugging Face Hub](13-llm-and-hub.md) | Laptop | 2 h |
| 14 | [Tokenizers and chat templates](14-tokenizers-and-templates.md) | Laptop | 2 h |
| 15 | [`prompts.py`](15-prompts.md) | Laptop | 1-2 h |
| 16 | [Notebooks, Colab and Kaggle](16-colab-and-kaggle.md) | Browser | 1-2 h |
| 17 | [PyTorch and GPUs](17-pytorch.md) | Colab | 2 h |
| 18 | [Transformers: running a real model](18-transformers.md) | Colab | 2 h |

### Part 4: The plumbing

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 19 | [YAML and `config.py`](19-yaml-and-config.md) | Laptop | 1-2 h |
| 20 | [`runtime.py`: setup, secrets and subprocesses](20-runtime.md) | Laptop | 2 h |
| 21 | [`huggingface_hub` and `hub.py`](21-hub.md) | Laptop | 1-2 h |

### Part 5: The data

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 22 | [`datasets` and `data.py` part 1: fair splits](22-data-splits.md) | Laptop | 2-3 h |
| 23 | [`data.py` part 2: token lengths and charts](23-data-lengths.md) | Laptop | 1-2 h |

### Part 6: The first exam

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 24 | [`generate.py`](24-generate.md) | Laptop | 1 h |
| 25 | [`evaluate.py` and your baseline score](25-evaluate.md) | Laptop, Colab | 2 h |

### Part 7: Training

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 26 | [How a model learns](26-how-models-learn.md) | Laptop | 2-3 h |
| 27 | [LoRA and PEFT](27-lora-and-peft.md) | Laptop | 2 h |
| 28 | [Fitting training on a small GPU](28-t4-tricks.md) | Colab | 2 h |
| 29 | [TRL, Accelerate and your first fine-tune](29-trl.md) | Colab | 2 h |
| 30 | [Weights & Biases](30-wandb.md) | Laptop | 1 h |
| 31 | [`train.py` part 1: the safety checks](31-train-setup.md) | Laptop | 2-3 h |
| 32 | [`train.py` part 2: surviving a disconnect](32-train-resume.md) | Laptop | 2 h |
| 33 | [Running the real training](33-run-training.md) | Colab | 1-2 h |

### Part 8: Shipping

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 34 | [`ship.py`: merge, model card, push](34-ship.md) | Laptop, Colab | 2 h |
| 35 | [Gradio and Hugging Face Spaces](35-gradio-and-spaces.md) | Laptop | 2-3 h |
| 36 | [`report.py` and the statistics](36-report-and-stats.md) | Laptop | 2 h |

### Part 9: Automation and the bonus

| # | Chapter | Runs on | Time |
|---|---|---|---|
| 37 | [`pipeline.py` and the Makefile](37-pipeline-and-make.md) | Laptop | 1-2 h |
| 38 | [Building the notebooks](38-notebooks.md) | Laptop, Colab | 1 h |
| 39 | [GitHub Actions and the publish script](39-ci-and-publish.md) | Laptop | 1 h |
| 40 | [QLoRA and bitsandbytes](40-qlora.md) | Colab, Kaggle | 1-3 h |
| 41 | [The final run and the debugging handbook](41-final-run.md) | Colab | 2 h |
| 42 | [Glossary](42-glossary.md) | Reference | Any time |

## When you get stuck

Send Claude these four things:

1. The chapter and step you were on.
2. The command you ran.
3. The full error message, copied as text, starting from the first line of the `Traceback`.
4. The output of the `diff` command for that file.

Never send your tokens or API keys. Chapter 13 explains what those are and how to keep them safe.
