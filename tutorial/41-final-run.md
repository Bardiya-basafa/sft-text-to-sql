# Chapter 41: The final run and the debugging handbook

**Runs on:** Laptop, then Colab with a T4.

You've built everything. This chapter proves that it all fits together, and gives you what you need to keep working without a guide: a way to debug, a table of errors, a way to talk about the project, and things to try next.

## Step 1: compare your whole project

So far, you've compared one file at a time. Now compare everything:

```bash
cd ~/text-to-sql-rebuild
source .venv/bin/activate
diff -r . answer-key --brief --exclude=.venv --exclude=.git --exclude=artifacts --exclude=labs --exclude=answer-key --exclude=__pycache__ --exclude=tutorial --exclude=.pytest_cache
```

| Flag | Meaning |
|---|---|
| `-r` | Recursive: go through every folder |
| `--brief` | Only say which files differ, not how |
| `--exclude=x` | Skip anything named `x`. These are generated folders, your labs, and the tutorial. |

You should see **only** the following:

| Line | Why it's fine |
|---|---|
| `Files ./README.md and answer-key/README.md differ` | Your name, and your real results |
| `Files ./notebooks/00_run_all.ipynb and ... differ` (and the other five) | Your repo URL, from `sed` |
| `Files ./src/__init__.py and answer-key/src/__init__.py differ` | Yours is empty, and the original has a line of text. It doesn't matter. |
| `Files ./configs/... differ` | Only if you added a `-v2` to the names (Chapter 21), or set `ship.private` |
| `Files ./scripts/publish_github.sh ... differ` | Only if you changed the `Co-Authored-By` line |

**Anything else needs a look.** For any file on the list, take away `--brief` and name it:

```bash
diff src/train.py answer-key/src/train.py
```

If you see `Only in answer-key: something`, then you've missed a file. If you see `Only in .: something`, it's an extra one of yours. It might belong in `labs/`, or it might be a stray file you don't want to publish.

Now the full test suite, one last time, followed by the state of your repo:

```bash
make test
git status
git log --oneline
```

Read your `git log` from the bottom up. It's the story of how you built this. That's worth a moment of pride.

## Step 2: the final run

Now you test the claim that was on the first page of this project: **you can run the same notebook again, and finished work gets skipped.**

**This run publishes.** It pushes your model again, and deploys your Space again. They're the same ones you've published already, so nothing new appears. But you should know it's happening before you press the button.

1. Make sure everything's pushed: `git status` should be clean, and `git push` should say `Everything up-to-date`.
2. Open `00_run_all` in Colab, using your README's link.
3. Set `SMOKE = False`. If your QLoRA run has finished, set `RUN_QLORA = True` too.
4. Turn on notebook access for your secrets.
5. Choose **Runtime > Run all**.

This session's machine has nothing on it, so each step has to find its work on the Hub:

| Step | What you should see |
|---|---|
| `preflight` | `Preflight passed.` |
| `data` | The splits are restored, and not rebuilt |
| `baseline` | Saved predictions restored, with no generating |
| `train` | `Training already finished`, followed by your final numbers |
| `merge` | **It does the merge again**, because the merged model isn't saved on the Hub (Chapter 34). This takes a few minutes. |
| `eval` | Saved predictions restored, since the adapter's fingerprint hasn't changed |
| `report` | The **same numbers** as before |
| `ship` | The model and card get pushed again |
| `space` | The Space gets deployed again |

**Here's what would be a bug:** training starting from step 0, the eval generating 200 answers all over again, or the numbers changing. If you see any of these, you've found something. Send Claude the whole output.

When it ends, you have your final `SEND THIS BACK` block. Save it somewhere. Then:

- Open your **model page** on the Hub, and read the card as a stranger would.
- Open your **Space**, and try a question.
- Open your **GitHub repo**, and check the green badge.

Then disconnect the runtime.

**That's it. You've built the whole project.** You went from "I've never used a terminal" to a working pipeline, a public model, a live demo, tested code and honest statistics. It's a lot of work, and you did it.

## How to debug anything

Tools change, and errors will come up that aren't in the table below. This method always works.

### 1. Read the error from the bottom up

A Python error (a *traceback*) reads like this:

```text
Traceback (most recent call last):
  File "/.../src/train.py", line 120, in load_training_model
    model = AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)
  File "/.../transformers/modeling_utils.py", line 4500, in from_pretrained
    ...
OSError: We couldn't connect to 'https://huggingface.co' ...
```

| Part | What to do with it |
|---|---|
| **The last line** | Read this first. It's the type of error and the message. |
| **The lines above it** | The chain of calls that led there. The most recent call is at the bottom. |
| **The lowest line in *your* code** | It's usually the most useful. Lines inside `transformers` or `torch` are rarely where the bug is. |

**In this project,** you'll also see `RuntimeError: Command failed with exit code 1`. That's not the real error. It just says that a step failed. The real one is above it in the output, or below `--- last output ---`.

### 2. Make it small

Don't debug a 40-minute run. A smoke run shows the same bug in a few minutes:

```bash
python -m src.pipeline --config configs/lora_qwen05b.yaml --smoke --steps train
```

Better still, make a little lab with only the broken part. You've done that in nearly every chapter.

### 3. Rule out your typing

```bash
diff src/whatever.py answer-key/src/whatever.py
```

If it's silent, your typing isn't the problem, and you can stop looking there.

### 4. Check the versions

Many mysterious errors are version mismatches. The preflight checks your pins:

```bash
python -m src.runtime --preflight --config configs/lora_qwen05b.yaml
pip show transformers
```

### 5. Print the shapes and types

Most tensor errors are about a shape, a device or a dtype. Put this right before the failing line:

```python
print(x.shape, x.dtype, x.device)
```

Then compare what you see with what you expected.

### 6. Change one thing at a time

If you change three things and it works, you don't know which one fixed it. If you change three things and it breaks in a new way, you don't know which one broke it.

### 7. Search for the message, then ask

Search for the error's exact text, leaving out your own file paths. If you ask Claude, send the four things from the tutorial's first page: the step, the command, the full error and the `diff` output. **Never send your tokens.** Check that the text you paste doesn't contain one.

## The error handbook

### Terminal and Python

| You see | What it means | What to do |
|---|---|---|
| `fish: ...` anything | You're in fish, and the command was written for bash | Type `bash` |
| `No module named 'src'` | You're in the wrong folder, or left off `-m` | `cd ~/text-to-sql-rebuild`, and use `python -m src.x` |
| `No module named 'torch'` (or another package) | Your venv isn't active | `source .venv/bin/activate` |
| `python: command not found` | The same | The same |
| `SyntaxError`, `IndentationError` | A typing mistake | The message gives the line. Run `diff`. |
| `cannot import name 'X' from 'src.y'` | `X` is missing from that file, or is misspelled | Run `diff` on `src/y.py` |
| `Unknown keys in 'train': [...]` | A typo in your YAML | Fix it. `config.py` is doing its job. |
| `Invalid 'train' section: ...` | You deleted or renamed a setting | `diff configs/... answer-key/configs/...` |

### Colab and Kaggle

| You see | What it means | What to do |
|---|---|---|
| `Missing secrets: [...]` | The notebook can't read your tokens | Key icon, then turn on notebook access. On Kaggle: Add-ons > Secrets, and tick the box. |
| `No GPU found` | No GPU attached | Colab: Runtime > Change runtime type. Kaggle: Accelerator > GPU T4 x2. |
| `Kaggle assigned a P100` | An older GPU that current PyTorch doesn't support | Choose GPU T4 x2 |
| `Package pins not satisfied` | The install didn't take | Run all again. If it still fails, Runtime > Restart session, then Run all. |
| `Not possible to fast-forward` | `git pull --ff-only` refused, because your repo's history changed | Runtime > Disconnect and delete runtime, and start fresh |
| Your fix doesn't seem to do anything | You didn't push, or the session holds an old `runtime.py` | `git push`, then Runtime > Restart session, then Run all |
| `You cannot currently connect to a GPU` | Your free Colab quota is used up for now | Wait, or use Kaggle |
| `No space left on device` | The session's disk is full | Run `!df -h` to check. Disconnect and delete the runtime, and start fresh. Your work is on the Hub. |
| `Command failed with exit code` | A step failed | The real error is in the `--- last output ---` section |
| Connection problems on Kaggle | Internet is turned off | Turn **Internet** on, in the settings panel |

### Training

| You see | What it means | What to do |
|---|---|---|
| `CUDA out of memory` while training | The batch doesn't fit | `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 4`. See Chapter 33. |
| `CUDA out of memory` straight after another run | Memory is still held by an earlier cell | Runtime > Restart session |
| `Attempting to unscale FP16 gradients` | Trainable weights are 16-bit, and the scaler refuses them | Chapter 28. Base weights must load as `float32` in the LoRA run. Check `load_training_model` with `diff`. |
| `Expected all tensors to be on the same device` | The model is on the GPU, and your data isn't (or the other way round) | Add `.to(device)` on the inputs. Print `x.device`. |
| `mat1 and mat2 shapes cannot be multiplied` | Mismatched layer sizes | Print both shapes. A wrong layer size or a missing transpose is usual. |
| `element 0 of tensors does not require grad` | Nothing is trainable, or the gradient chain broke | Check `print_trainable_parameters`. With checkpointing, inputs need gradients on (Chapter 28). |
| `loss` is `nan` | The numbers blew up, or there's nothing to compute | Check that `Verified labels` passed. A too-high learning rate is the other usual cause. |
| `loss` stays flat from the start | The model isn't learning | Check that trainable parameters is above 0, and that the log shows `grad_norm` above 0 |
| `eval_loss` rises while `loss` falls | Overfitting | Normal in small amounts. `best_adapter` keeps the best one. |
| `Labels are not limited to assistant tokens` | The label mask is wrong | Send Claude the message |
| `No training chat template ... matches` | Qwen's template differs from what's expected | Send Claude the message, as it prints the expected render |
| `SFTConfig no longer accepts` | The TRL version doesn't match | Check the pins |
| `Expected a checkpoint to resume from` | The resume test found nothing on the Hub | Check the checkpoint repo, then look for upload errors higher up in the log |
| `Training already finished` | A saved result exists for this run | **For a real run, this is correct,** and means work is being skipped. For a smoke run, run `make clean-smoke` first. |

**To really retrain a finished run,** give it a new `run_name` in the config. That's cleaner than deleting things, and it keeps your old results. There's no `--force` flag for training, on purpose.

### Results

| You see | What it means | What to do |
|---|---|---|
| Fine-tuned accuracy is below the baseline | Could be a bug or could be real | Check the `Merged and unmerged outputs agree` line. Read 10 wrong answers in `scored.jsonl`. Check that `best_step` isn't at the very start. |
| Execution accuracy is near 100% for both models | The test might not be telling queries apart | Check the discriminative rate in `SEND THIS BACK`, and reread Chapter 10 |
| The eval started over | The fingerprint changed: a new prompt, new test set or new adapter | Correct behaviour, if you changed one of those. Chapter 25. |
| A difference with p-value above 0.05 | Not enough evidence with 200 questions | Report it as it is. Chapter 36. |

### Hugging Face Hub

| You see | What it means | What to do |
|---|---|---|
| `401 Unauthorized` | Your token is missing or wrong | Check that `HF_TOKEN` is set. Make a new token if you need to. |
| `HF_TOKEN is read-only` | The wrong kind of token | Make a Write token, and update the secret |
| `403 Forbidden` | The token can't do that | Fine-grained tokens need write access to your own repos |
| `Repository Not Found` | A typo, the wrong account, or a private repo you can't see | Check the name. The Hub says this for private repos too, so it doesn't reveal them. |
| `429 Too Many Requests` | Too many requests in a short time | Wait a few minutes and run it again. Finished work is skipped. |
| `Revision not found` | A wrong commit hash in your config | `diff` your config |

### TensorBoard and Google Drive

| You see | What it means | What to do |
|---|---|---|
| `No dashboards are active` | Training hasn't logged anything yet | Wait for the first few steps, then press refresh |
| Old points are missing after resuming | The first session died before its first upload | Expected. Later points appear as normal. |
| `GDRIVE_RCLONE_CONF is missing` | `USE_DRIVE` is on, but the secret isn't set or ticked | Follow "Google Drive on Kaggle" in the project README, or set `USE_DRIVE = False` |
| `rclone ... failed` with `invalid_grant` | Your Drive login expired or was revoked | Publish your Google app if it's still in testing mode, then run the setup script again and update the secret |
| `WARNING: Drive sync incomplete` | One copy failed, often because a file was still being written | Normal once or twice, since it retries. If it repeats, read the reason it prints. |

### Hugging Face Spaces

| You see | What it means | What to do |
|---|---|---|
| `Build error` | A package failed to install | Open the **Logs** tab. Check `space/requirements.txt`. |
| `Runtime error`, with `Set the MODEL_ID Space variable` | The variable's missing | Settings > Variables, or rerun `--action space` |
| A model loading error in the logs | The model isn't public, or the name is wrong | Check that the model page exists, and that it isn't private |
| The Space says "Sleeping" | Free Spaces sleep when idle | Normal. It wakes up when someone visits. |
| The first answer is very slow | It's running on CPU and loading the model | Normal for free hardware |

### Git and GitHub

| You see | What it means | What to do |
|---|---|---|
| `! [rejected] ... (fetch first)` | GitHub has commits you don't | `git pull --rebase`, then `git push` |
| `refusing to allow an OAuth App ... workflow` | Your login can't change workflow files | `gh auth refresh -s workflow` |
| `Authentication failed` | You're not logged in | `gh auth login` |
| `not a git repository` | You're in the wrong folder | `cd ~/text-to-sql-rebuild` |
| CI fails, your laptop passes | Your laptop has something the robot lacks | Run the `~/ci-sim` commands from Chapter 39. Look for a heavy import or a file you forgot to commit (`git status`). |
| A token got committed | It's public now, even if you delete it | **Revoke the token on the website first,** and make a new one. Then deal with the file. |

### Make

| You see | What it means | What to do |
|---|---|---|
| `missing separator` | Spaces where a Tab should be | `cat -A Makefile`, and look for `^I` |
| `'test' is up to date` | There's a file with that name, and no `.PHONY` | Add it to `.PHONY` |
| `No rule to make target` | A typo, or the wrong folder | Run `make` to see the menu |
| `python: No such file or directory` | Your venv isn't active | Activate it, or use `make test PYTHON=python3` |

## Talking about your project

If you're showing this to an employer, here's a one-minute version. Fill it in with your real numbers.

> I fine-tuned a tiny open model, Qwen2.5 0.5B, to turn English questions into SQL, on a free GPU. I used LoRA, so it trained only about N parameters out of hundreds of millions, in about N minutes.
>
> The part I found most interesting was measuring it. The dataset has table definitions but no rows, and on empty tables almost any query looks right. So I built a scorer that generates test data from the literals in each query, and runs the SQL on three databases. Accuracy went from N% to N%, and I report confidence intervals and a McNemar test, because 200 test questions leave a lot of uncertainty.
>
> The free GPU can disconnect at any time, so every step saves to the Hugging Face Hub and resumes from there. I test that by deleting the checkpoints partway through training, and requiring it to recover.

### Questions you should be able to answer

| Question | Chapter |
|---|---|
| Why LoRA, and not full fine-tuning? | 27 |
| What do `r` and `alpha` do? | 27 |
| How do you know that the model got better? | 25, 36 |
| Why not just use exact string matching? | 9, 10 |
| Why split by schema, rather than randomly? | 22 |
| What happens when Colab disconnects? | 32 |
| Why did you compute the loss only on assistant tokens? | 31 |
| Why `float32` weights with `fp16` autocast? | 28 |
| Is it safe to run SQL written by a model? | 11 |
| What's QLoRA, and why not merge it? | 40 |
| Did the bigger model do better? Are you sure? | 40 |
| What are the project's weaknesses? | README, Limitations section |
| What would you do next? | The list below |

### Be honest about how you built it

Say that you rebuilt it from a guided tutorial, and that Claude wrote the original. Don't hide that. The strong version of the story is true: "I rebuilt it line by line, I can explain each piece, I ran it for the first time, and here's what I found and fixed." Interviewers can tell if you understand something, and now you do.

Everything you've measured is your own. Those numbers came from your runs.

## What to try next

These all make good additions to your repo. Work on a branch (Chapter 6), and don't change the answer key.

**Whenever you change a setting, also change `run_name`,** so your results don't get mixed up. And run smoke first.

| Idea | Where to change | What you'd learn |
|---|---|---|
| **Read your failures.** Go through 30 wrong answers in `scored.jsonl`, and sort them into groups. Which mistake is most common? | A new lab | Often the most valuable hour you can spend. It tells you what to try next. |
| **More epochs.** Try 1, or 3. | `train.num_train_epochs`, in both configs (the fairness test checks this) | Whether `best_step` moves, and when overfitting starts |
| **A different `r`.** Try 8 or 32. | `lora.r` | How accuracy and memory change with the number of notes |
| **Fewer target modules.** Attention only. | `lora.target_modules`. A test expects all seven, so change the test and think about why. | How much those layers matter |
| **A bigger test set.** Try 1,000 questions. | `data.test_size` | Watch your confidence intervals get narrower. The fingerprint will throw out the old predictions. |
| **NULLs in the fake rows.** The README admits `COUNT(*)` and `COUNT(col)` score the same. Fix that. | `src/sql_eval.py`. Write the failing test first. | A real improvement to your judge |
| **Harder questions.** Measure accuracy on queries with `JOIN` separately. | A new lab, reading `scored.jsonl` | Where the model is weak. Many of the dataset's questions are simple. |
| **A different dataset.** Train on Spider, which has more joins. | `data.dataset`, `src/data.py` | How much of your pipeline is reusable |
| **A different base model.** Try another small one. | `model.name`, `revision`. Expect the template check and `target_modules` to need attention. | How much depends on Qwen |
| **Other SQL dialects.** PostgreSQL, say. | `src/sql_eval.py` is built around SQLite, so this is a big one | Why the Limitations section says what it says |
| **A better system prompt.** | `src/prompts.py`. The drift test will fail until `space/app.py` matches. | How much the prompt matters, and why drift tests exist |

When you make a change, write down what you expected first. Then run it, and write down what happened. That habit is the difference between trying things and doing experiments.

## You're done when

- [ ] `diff -r` shows only the differences you expected.
- [ ] The final run skipped finished work, and reported the same numbers.
- [ ] Your model page, Space and GitHub repo are all live and look right.
- [ ] You've got your final `SEND THIS BACK` block saved.
- [ ] You can give the one-minute description in your own words, with your real numbers.
- [ ] You can answer the questions in the table above without looking anything up.
- [ ] You've picked at least one item from "What to try next".

That's the end of the tutorial. Well done.

The last chapter is a reference to keep handy: [Chapter 42: Glossary](42-glossary.md)
