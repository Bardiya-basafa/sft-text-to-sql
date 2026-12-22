# Chapter 1: The big picture

No commands in this chapter. You just need the whole story in your head, so that every later
chapter has somewhere to fit.

## The story, as if you were five

Imagine a very small kid. This kid has read a huge pile of books and can chat about almost
anything. But the kid has never had a job.

You want the kid to do one specific job: someone describes a filing cabinet and asks a question, and
the kid writes down the exact instructions for finding the answer in that cabinet.

The kid tries, and the results are messy. Sometimes they write a little essay instead of
instructions. Sometimes the instructions are nearly right but look in the wrong drawer.

So you do what you'd do with any new employee:

1. **Give an exam before training**, so you know how bad things are. This is the *baseline*.
2. **Gather practice problems with correct answers.** This is the *dataset*.
3. **Train the kid** on those problems. This is *fine-tuning*.
4. **Give the same exam again**, and compare. This is the *final evaluation*.
5. **Hire them out.** Publish the trained kid so that anyone can use them. This is *shipping*.

That is the whole project. Everything else is detail about how to do those five steps well, for
free, on a borrowed computer that can vanish at any moment.

Now the real words:

| In the story | Real name | In this project |
|---|---|---|
| The kid | A language model | Qwen2.5-0.5B-Instruct |
| Filing cabinet description | Database schema | `CREATE TABLE head (age INTEGER, name VARCHAR)` |
| The question | Natural-language question | "How many heads are older than 56?" |
| The instructions | A SQL query | `SELECT COUNT(*) FROM head WHERE age > 56` |
| Practice problems | Training dataset | `b-mc2/sql-create-context` |
| The exam | Evaluation | 200 test examples the model never trains on |
| Sticky notes | LoRA adapter | A small file of new weights |

## What goes in and what comes out

This is the only thing the finished model does.

**Input:**

```text
Schema:
CREATE TABLE head (age INTEGER, name VARCHAR)

Question: How many heads are older than 56?
```

**Output:**

```sql
SELECT COUNT(*) FROM head WHERE age > 56
```

## Why "fine-tuning" and why "tiny"

Building a language model from nothing costs millions of dollars. *Fine-tuning* takes a model
someone else already built and gives it a short course in one skill. That costs a few hours on a free
GPU.

The base model is tiny by modern standards. "0.5B" means about half a billion numbers inside
it. Those numbers are called *weights* or *parameters*. Half a billion sounds like a lot, but large
models have hundreds of billions. A small model fits on a free GPU, and it can even answer questions
on a laptop-grade CPU, which is why the demo can run for free.

## Sticky notes: what LoRA is

Normal fine-tuning changes all half a billion numbers. That is slow, and it needs a lot of memory.

LoRA does something cleverer. It freezes the original numbers, so they never change, and adds a
small number of new ones alongside them. Picture a thick textbook you aren't allowed to write in, so
you add sticky notes. Reading the book with the notes attached gives you the corrected version.

- The textbook is the base model. It never changes.
- The sticky notes are the *adapter*, about 2% of the size.
- At the end you can copy the notes into a new edition of the book. This is *merging*.

QLoRA, the bonus step, does the same thing to a bigger book that has been squeezed to take less
space.

## The whole pipeline on one page

```text
   b-mc2/sql-create-context  (about 78,000 rows on Hugging Face)
              |
              |  src/data.py: clean, split by schema, wrap as chat messages
              v
   train.jsonl (10,000)    val.jsonl (500)     test.jsonl (200)
        |                      |                    |
        |                      |                    +--> src/evaluate.py + base model
        |                      |                    |        = BASELINE SCORE
        v                      v                    |
   src/train.py + TRL + PEFT + TensorBoard          |
        |                                           |
        v                                           |
   best_adapter/  ("sticky notes")                  |
        |                                           |
        |  src/ship.py --action merge               |
        v                                           |
   merged model  ---------------------------------> +--> src/evaluate.py + merged model
        |                                                    = FINAL SCORE
        |                                                         |
        |                          src/report.py: results table <-+
        |
        +--> src/ship.py --action push:   model + model card on the Hub
        +--> src/ship.py --action space:  live Gradio demo on Spaces
```

`src/pipeline.py` runs all of that with one command. If the computer dies, you run the same
command again and it continues where it stopped.

## The three problems that make this interesting

Anyone can call a training function. These three problems are what make this a real engineering
project, and you will solve all of them.

### Problem 1: How do you grade SQL fairly?

The dataset has table definitions but no rows. The tables are empty, so almost any valid query
returns the same empty answer, and a totally wrong query looks correct. You will build a judge that
invents realistic fake rows so that wrong queries get caught. (Chapters 9-11.)

### Problem 2: Free GPUs vanish

Colab can disconnect you at any time and delete everything. So every heavy step saves its progress
to the cloud as it goes, and restores it on startup. (Chapters 21, 25, 32.)

### Problem 3: Cheating by accident

If an exam question also appears in the practice set, a high score proves nothing. This is called
*data leakage*. Here it's subtler than copied questions: the same table can appear with different
questions. So you will split the data by table, guaranteeing that the exam only uses tables the model
has never seen. (Chapter 22.)

## The cast: every tool and service

Don't memorize this. Come back to it whenever you forget why something exists.

### Tools on your computer

| Tool | What it is, in one line | Chapter |
|---|---|---|
| Terminal and bash | Typing commands instead of clicking | 2 |
| Python | The language all the code is written in | 3, 4 |
| venv | A private box of Python packages for one project | 5 |
| pip | The tool that downloads and installs Python packages | 5 |
| Git | A time machine for your code | 6 |
| gh | Controls GitHub from the terminal | 6 |
| Make | Gives short names to long commands | 37 |

### Languages and formats

| Thing | What it is | Chapter |
|---|---|---|
| SQL | The language for asking databases questions | 7 |
| Regular expressions | Tiny patterns for finding text | 8 |
| JSON and JSONL | Text formats for structured data | 4 |
| YAML | A friendly format for settings | 19 |
| Jinja | A template language, used for chat templates | 14 |
| Markdown | Simple text formatting, used in READMEs and model cards | 34 |
| safetensors | A safe file format for model weights | 27 |

### Python packages

| Package | Job in this project | Chapter |
|---|---|---|
| sqlite3 | A real database built into Python. Runs the SQL during scoring. | 7 |
| pytest | Runs the automatic tests | 12 |
| PyYAML | Reads the settings files | 19 |
| PyTorch (`torch`) | The maths engine underneath everything | 17 |
| transformers | Loads and runs language models | 13, 14, 18 |
| datasets | Downloads and handles datasets | 22 |
| huggingface_hub | Uploads and downloads from Hugging Face | 21 |
| peft | Adds LoRA sticky notes to a model | 27 |
| trl | Provides `SFTTrainer`, the training loop | 29 |
| accelerate | Handles GPU details inside the trainer | 29 |
| bitsandbytes | Squeezes models to 4 bits for QLoRA | 40 |
| tensorboard | Shows training charts in your browser | 30 |
| gradio | Builds the web demo | 35 |
| matplotlib | Draws the chart of token lengths | 23 |

### Online services

| Service | Job | Chapter |
|---|---|---|
| GitHub | Stores your code publicly | 6 |
| GitHub Actions | Runs your tests on every push | 39 |
| Hugging Face Hub | Stores models, datasets and checkpoints | 13, 21 |
| Hugging Face Spaces | Hosts the live demo for free | 35 |
| Google Colab | Lends you a free GPU in the browser | 16 |
| Kaggle | Another free GPU, and it keeps running with the browser closed | 16 |
| Google Drive | Optional extra backup, on Colab and Kaggle | 16 |

## The code on one page

The order below is the order you will write it. Each file only uses the ones above it.

```text
src/sql_eval.py   The judge. Knows nothing about AI. Standard library only.
src/prompts.py    The exact wording sent to the model, and how to read its reply.
src/config.py     Reads the YAML settings into typed Python objects.
src/runtime.py    Environment setup, secrets, GPU checks, running subprocesses.
src/drive.py      Keeps a Google Drive copy on Kaggle.
src/hub.py        Saves and restores files on Hugging Face.
src/data.py       Builds the fair data splits.         (uses config, hub, prompts, runtime, sql_eval)
src/generate.py   Loads a model and generates text.    (uses config, runtime)
src/evaluate.py   Gives the exam.                      (uses data, hub, prompts, runtime, sql_eval)
src/curves.py     Draws the loss curve.                (uses config, runtime)
src/train.py      Trains the sticky notes.             (uses almost everything)
src/ship.py       Merges, documents and publishes.     (uses config, data, hub, prompts, runtime)
src/report.py     Makes results tables and statistics. (uses config, hub, runtime)
src/pipeline.py   Runs all the steps in order.         (uses config, runtime)
```

Around those:

```text
configs/    Two YAML settings files, one per training run
tests/      Automatic checks, no GPU needed
notebooks/  Colab and Kaggle notebooks that drive it all from a browser
space/      The web demo
scripts/    Scripts for publishing to GitHub and Kaggle Drive setup
.github/    Instructions for GitHub Actions
```

## You're done when

- [ ] You can explain the five steps (baseline, data, train, final eval, ship) without looking.
- [ ] You can say why this project needs a judge that invents fake rows.
- [ ] You can say what a LoRA adapter is, using the sticky-notes picture.
- [ ] You know where to look when you forget what a tool is for: the cast tables above.

Next: [Chapter 2: The terminal](02-terminal.md)
