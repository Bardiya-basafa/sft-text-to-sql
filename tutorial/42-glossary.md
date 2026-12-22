# Chapter 42: Glossary

Every special word used in this tutorial, in plain language. The number in brackets is the chapter that explains it best, so go there for the long version.

To search this page from your terminal:

```bash
grep -i "checkpoint" tutorial/42-glossary.md
```

In your rebuild folder, use `answer-key/tutorial/42-glossary.md` as the path.

## A

**Accelerate.** A Hugging Face library that handles the details of running on a GPU, such as mixed precision. The trainer uses it for you. (29)

**Activation.** The numbers a layer produces while it works. Training has to keep them for `backward()`, which is why they use the most memory. (28)

**Adam, AdamW.** A popular optimizer, which adjusts each weight using a running memory of its past gradients. The project's setting is `optim: adamw_torch`. (26)

**Adapter.** The LoRA "sticky notes", saved separately from the base model. A small file. (27)

**`alpha` (LoRA).** Sets how strongly the notes affect the output. The strength is `alpha / r`. (27)

**API key.** A secret password that lets a program use a service. See *Token*. (13, 30)

**`argparse`.** Python's built-in library for reading command-line flags, like `--config`. (4)

**Artifact.** Anything the project generates: data splits, predictions, checkpoints, metrics. Kept in `artifacts/` and on the Hub, and not in Git. (20, 21)

**Assistant token.** A token in the part of a conversation written by the model. The loss is only computed on these. (31)

**Attention.** The part of a model where each word looks at the other words to decide what matters. `q_proj`, `k_proj`, `v_proj` and `o_proj` are its layers. (13, 27)

**Autocast.** `torch.autocast`: PyTorch picks, for each operation, whether 16 bits is safe. Gives you mixed precision. (28)

## B

**`backward()`.** Works out the gradient for every trainable weight. (26)

**Base model.** The model you start with, before training. Here it's Qwen2.5-0.5B-Instruct. (13)

**Baseline.** The score before you change anything. Without one, you can't say if you improved. (25)

**Bash.** A shell, the program that reads your terminal commands. The tutorial's commands are written for it. (2)

**Batch.** A group of examples processed together. Batch size is how many are in the group. (26)

**`bf16`.** A 16-bit number format, more stable than `fp16`. The T4 doesn't support it, so the project uses `fp16`. (17, 28)

**`best_adapter`.** The saved adapter from the moment validation loss was lowest. The one that gets shipped. (32)

**bitsandbytes.** The library that stores weights in 4 bits. (40)

**Branch.** A parallel line of work in Git. (6)

## C

**Cache.** Saved results kept around for reuse. Two meanings here: Hugging Face's downloaded files, and the model's memory of past tokens during generation (`use_cache`). (13, 28)

**Chat template.** The rule that turns a list of messages into the exact text a model expects, with its special markers. (14)

**Checkpoint.** A saved snapshot of training, enough to continue from later. (32)

**CI (continuous integration).** A robot that runs your tests on a clean machine at every push. (39)

**Clone.** To download a Git repo, with its history. (6)

**Colab.** Google's free online notebooks, with a GPU. (16)

**Commit.** A saved snapshot of your code in Git, with a message. (6)

**Compute dtype.** The precision bitsandbytes unpacks weights to when it calculates. Here, `float16`. (40)

**Confidence interval.** A range that probably contains the true score. "70% (95% CI 63-76)" means the true accuracy could reasonably be anywhere from 63% to 76%. (36)

**Config.** The settings for a run, kept in a YAML file rather than in the code. (19)

**Cosine schedule.** A learning rate that falls smoothly in a curve, slowly and then faster and then slowly. (26)

**`CREATE TABLE`.** The SQL statement that defines a table. In this dataset, it's the schema that the model reads. (7)

**CUDA.** NVIDIA's system for running calculations on a GPU. When code says `cuda`, it means "the GPU". (17)

## D

**Dataclass.** A Python class that mostly holds data. `@dataclass` writes the boring parts for you. (3, 19)

**Dataset (the data).** The examples you learn from. Here it's `b-mc2/sql-create-context`. (22)

**`datasets` (the library).** The Hugging Face library for loading datasets. (22)

**Decode.** To turn token numbers back into text. (14)

**`device_map`.** Tells Transformers which GPU gets which part of the model. `{"": 0}` means "everything on GPU 0". (18, 40)

**`diff`.** A command that shows how two files differ. Silence means they're the same. (2)

**Discordant pair.** A test question where exactly one of two models was right. McNemar's test uses only these. (36)

**Discriminative rate.** How often the fake data really exposes a wrong query. It checks that your test can tell queries apart. (11, 25)

**Double quantization.** Squeezing the scale values of 4-bit weights as well, to save a little more memory. (40)

**Dropout.** During training, randomly switching off some values so the model can't rely on any single one. (26, 27)

**dtype.** A tensor's number format, such as `float32`. (17)

## E

**Embedding.** A list of numbers representing a token. The embedding table holds one per token. (13)

**Encode.** To turn text into token numbers. (14)

**Environment variable.** A named setting that a program inherits from whatever started it, like `HF_TOKEN`. (2, 20)

**Epoch.** One complete pass through all the training data. (26)

**Eval, evaluation.** Measuring how well a model does on questions it hasn't trained on. (25)

**Exact match.** Scoring by comparing the SQL text, after tidying it. Strict, since two different queries can mean the same thing. (9)

**Execution accuracy.** Scoring by running the SQL and comparing the results. This project's main score. (9, 10, 11)

**Exit code.** The number a program returns when it ends. 0 means success, and anything else means failure. (2)

## F

**Fine-tuning.** Training an existing model further, to teach it a specific job. (1)

**Fingerprint.** A short hash that summarizes settings or data. If it changes, the saved work is out of date. (22, 25)

**Fish.** Your terminal's default shell. Its syntax differs from bash, so type `bash` first. (2)

**`float16`, `float32`.** Number formats, using 16 bits and 32 bits per value. More bits are more precise, and take more memory. (17)

**`fp16`.** Training with 16-bit calculations. In this project's naming, `fp16` is a trainer setting and `float16` is a PyTorch type. (28)

**Frozen.** A weight that doesn't change during training. (27)

## G

**`gate_proj`, `up_proj`, `down_proj`.** The layers of the model's MLP block, the part after attention. (13, 27)

**`generate`.** The method that makes a model write text, one token at a time. (18, 24)

**`gh`.** GitHub's command-line tool. (6)

**Git.** A tool that tracks every version of your code. (6)

**GitHub.** A website that hosts Git repos. (6)

**GitHub Actions.** GitHub's CI service. (39)

**Gold query.** The correct SQL answer in the dataset. "Gold" means "the reference we trust". (9)

**GPU.** A chip that does many calculations at once. It's what makes training practical. (17)

**Gradient.** For each weight, which direction and how much to change it to reduce the loss. (26)

**Gradient accumulation.** Adding up gradients over several small batches before updating, to act like one big batch on less memory. (26, 28)

**Gradient checkpointing.** Not keeping activations in memory, and recomputing them when needed. Trades time for memory. (28)

**Gradient clipping.** Limiting how big the gradients can be, so a single bad batch can't wreck training. `max_grad_norm`. (26)

**Gradio.** A Python library for building a web demo in a few lines. (35)

**Grad scaler.** The helper that stops very small `fp16` gradients from rounding to zero. It's why trainable weights must be `float32`. (28)

## H

**Hash.** A short fingerprint of some data. The same input always gives the same hash. The splits use this to stay stable. (4, 22)

**Held-out.** Data kept away from training, so testing on it is fair. (22)

**Hub, Hugging Face Hub.** A website for sharing models and datasets, and also this project's safe storage. (13)

**`huggingface_hub`.** The Python library for talking to the Hub. (21)

**Hyperparameter.** A setting you choose before training, such as the learning rate. The model doesn't learn it. (19, 26)

## I, J, K

**Idempotent.** Running it twice has the same effect as running it once. It's what makes "just run it again" safe. (22)

**Inference.** Using a trained model to produce answers, rather than training it. (18)

**`.ipynb`.** The notebook file format, which is really JSON. (38)

**JSON.** A text format for data, using `{}` and `[]`. (4)

**JSONL.** A text file with one JSON object per line. Easy to append to, which suits saving progress. (4)

**Kaggle.** Another free notebook service with GPUs. It can run with your browser closed. (16)

**Kernel.** The process that runs a notebook's code. (16)

**`k_proj`.** See *Attention*.

## L

**Label.** The answer the model should have produced. In training, a label of `-100` means "ignore this token". (29, 31)

**Learning rate.** How big each update step is. Too big, and it blows up. Too small, and it hardly learns. (26)

**Linear layer.** The basic building block: multiply by a table of weights. `nn.Linear` in PyTorch. (17, 27)

**Literal.** A fixed value written in a query, like `'Paris'` or `56`. The fake-data builder collects them. (10)

**LLM.** Large language model. A program that predicts the next token. (13)

**LoRA.** Low-rank adaptation. Instead of changing the huge weight tables, you train two tiny ones beside them, the "sticky notes". (27)

**Loss.** A single number for how wrong the model is. Training tries to make it smaller. (26)

## M

**Make, Makefile.** A tool and its file, which give long commands short names. (37)

**`max_length`.** The longest training example allowed, in tokens. Picked from the data. (23)

**McNemar's test.** A way to check if two models really differ, using only the questions where they disagree. (36)

**Merge.** Baking the LoRA notes into the base weights, so you get one plain model. (27, 34)

**Mixed precision.** Using 16 bits where it's safe and 32 bits where it isn't. (28)

**MLP.** The part of each model block that comes after attention. (13)

**Model card.** The README of a model page on the Hub. (34)

**Multiset.** A collection that ignores order but counts repeats. `Counter` in Python. Used to compare query results. (4, 9)

## N, O

**NF4.** Normal Float 4: a 4-bit format whose 16 levels fit a bell curve. (40)

**Normalization (SQL).** Tidying a query's text before comparing, such as ignoring case and spacing. (9)

**Notebook.** A document that mixes text with code you can run. (16, 38)

**`o_proj`.** See *Attention*.

**Optimizer.** The part that applies updates to weights. (26)

**Overfitting.** When a model memorizes its training data, and gets worse on new data. Training loss keeps falling while validation loss rises. (26)

## P

**Padding.** Adding filler tokens so all examples in a batch are the same length. For generating, it must go on the left. (14, 24)

**Parameter.** Another word for a weight. Also, separately, a function's input. (3, 13)

**`parametrize`.** A pytest feature that runs one test with many inputs. (12)

**PATH.** The list of folders your shell searches for commands. (2, 5)

**PEFT.** The Hugging Face library for LoRA and similar methods. (27)

**Pin.** To fix a package at an exact version. (5)

**`pip`.** Python's package installer. (5)

**Pipeline.** The whole job as a series of steps. Here, also `src/pipeline.py`. (37)

**Preflight.** A set of quick checks before a long run, named after pilots' checks before take-off. (20)

**Prompt.** The text you give a model. (14, 15)

**Pull.** To download new commits from GitHub. (6)

**Push.** To upload your commits to GitHub. (6)

**p-value.** How surprising your result would be if there were really no difference. Small means "probably not chance". (36)

**pytest.** Python's most popular testing tool. (12)

**PyTorch.** The library that does the tensor maths and the gradients. (17)

**PyYAML.** The library that reads YAML files in Python. (19)

## Q

**QLoRA.** LoRA on a model whose frozen weights are stored in 4 bits. (40)

**`q_proj`.** See *Attention*.

**Quantization.** Rounding values to a small set of allowed levels, to save memory. (40)

**Qwen.** A family of open language models. This project uses 0.5B and 1.5B. (13)

## R

**`r` (LoRA).** The size of the notes. Larger means more capacity and more memory. (27)

**Rate limit.** A service's cap on how many requests you can make. `429 Too Many Requests`. (21, 41)

**Regex (regular expression).** A small language for describing patterns in text. (8)

**Repo (repository).** A project folder tracked by Git, or a model or dataset's home on the Hub. (6, 13)

**`requires_grad`.** Whether PyTorch tracks gradients for a tensor. `True` means it's trainable. (17, 27)

**Resume.** To continue training from a checkpoint. (32)

**Revision.** One exact version of a model or dataset on the Hub, named by a long hash. (13)

**`run_name`.** The name for one training run, used to keep its files apart. (19)

## S

**Safetensors.** A safe and fast file format for weights. (13)

**Schema.** The definition of a database's tables and columns. (7)

**Secret.** A value like a token that must never be shown or committed. Colab and Kaggle have safe places for these. (13, 16, 20)

**Seed.** A starting number for randomness. The same seed gives the same random numbers. (17, 26)

**SFT.** Supervised fine-tuning: training on examples that come with the right answer. (29)

**`SFTConfig`, `SFTTrainer`.** TRL's settings object and training engine. (29)

**Shebang.** A script's first line, such as `#!/usr/bin/env bash`, saying which program reads it. (2, 39)

**Shell.** The program that reads what you type in a terminal. (2)

**Smoke test.** A tiny, quick run of everything, to check that nothing's on fire. (20, 33)

**Space, Hugging Face Space.** Free hosting for a demo app. (35)

**Special token.** A token with a job rather than a meaning, like `<|im_end|>`. (14)

**Split.** A separate part of the data: train, validation or test. (22)

**SQL.** The language for asking databases questions. (7)

**SQLite.** A small database that lives in a single file, or in memory. Built into Python. (7)

**`sqlite3`.** Python's built-in library for SQLite. (7)

**Standard library.** The modules that come with Python, needing no install. (4)

**Subprocess.** A separate program started by your program. (4, 20)

**System prompt.** The message that tells a model its role. (14, 15)

## T

**T4.** The NVIDIA GPU that Colab and Kaggle offer for free. About 15 GB of memory. (16, 17)

**Target modules.** Which layers get LoRA notes. (27)

**Tensor.** A grid of numbers, the basic data type in PyTorch. (17)

**TensorBoard.** A viewer that charts your training runs from log files. (30)

**Test set.** Data you only use at the end, for the final score. (22)

**Token (text).** A piece of text a model works with: a word, part of a word, or a symbol. (14)

**Token (security).** A secret key for an account, like `HF_TOKEN`. Same word, different thing. (13)

**Tokenizer.** The tool that splits text into tokens, and back. (14)

**Traceback.** Python's error report: the chain of calls leading to a failure. Read from the bottom. (3, 41)

**Training set.** The examples a model learns from. (22)

**Transformers.** The Hugging Face library for loading and running models. (18)

**TRL.** The Hugging Face library with the `SFTTrainer`. (29)

## V

**Validation set.** Data checked during training, to spot overfitting and to choose the best adapter. (22)

**`v_proj`.** See *Attention*.

**venv (virtual environment).** A private folder of packages, for one project. (5)

**VRAM.** A GPU's own memory. Allocated is what's in use, and reserved is what PyTorch is holding on to. (17, 28)

## W, Y

**Warmup.** Raising the learning rate slowly at the start. (26)

**Weight.** One of the numbers a model learned. (13)

**Weight decay.** Gently pulling weights towards zero, to discourage overfitting. It's 0 in this project. (19, 26)

**Wilson interval.** The formula this project uses for confidence intervals. It behaves well with small samples. (36)

**Workflow.** A GitHub Actions file, kept in `.github/workflows/`. (39)

**YAML.** A readable text format for settings. (19)
