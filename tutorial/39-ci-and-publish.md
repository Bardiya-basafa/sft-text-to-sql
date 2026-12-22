# Chapter 39: GitHub Actions and the publish script

**Runs on:** Laptop (with GitHub running things for you).

You have a good test suite. There's only one weak spot: **a person has to remember to run it**. People forget, especially for "a tiny change that can't break anything".

This chapter fixes that, and then explains the last script in the project.

## What CI is

**CI** stands for *continuous integration*. The name is old and odd. All it means in practice is this: **every time you push, a robot runs your tests on a clean computer and tells you whether they passed.**

**Think of it like this:** you've been marking your own homework at home, on your own desk, with your own books. CI hands the homework to a teacher at a totally empty desk. If your work only passed because of a book that happens to be on your desk, the teacher will notice.

That "empty desk" part matters more than it sounds like it should. On your laptop, a test might pass because of a package you installed months ago or a file you forgot to commit. The robot has none of that. It only has what's in your repo.

**GitHub Actions** is GitHub's own CI service. It's free for public repos. You describe what you want in a YAML file, using the format you learned in Chapter 19.

## Build it: the workflow file

The location is exact. GitHub looks for files in `.github/workflows/`:

```bash
mkdir -p .github/workflows
```

Make `.github/workflows/ci.yml`:

```yaml
name: CI

on:
  push:
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - name: Install test dependencies
        run: pip install pytest==9.2.0 PyYAML==6.0.3
      - name: Check that all Python compiles
        run: python -m compileall -q src space tests
      - name: Run CPU tests
        run: python -m pytest
```

Check it:

```bash
diff .github/workflows/ci.yml answer-key/.github/workflows/ci.yml
```

### Line by line

| Line | Meaning |
|---|---|
| `name: CI` | The name you see on GitHub, and on the badge |
| `on:` | **When** should this run? |
| `push:` | On every push, to any branch |
| `pull_request:` | On every pull request too |
| `jobs:` | The work to do. A workflow can have several jobs. This one has one. |
| `test:` | The job's name. You choose it. |
| `runs-on: ubuntu-latest` | Rent a fresh Linux machine for this job. It's deleted afterwards. |
| `steps:` | A list of things to do, in order. If one fails, the job stops. |
| `uses: actions/checkout@v4` | Use a ready-made step, written by GitHub, that downloads your repo. `@v4` is its version. |
| `uses: actions/setup-python@v5` | Another ready-made step, which installs Python |
| `with:` | Settings for that ready-made step |
| `python-version: "3.13"` | Which Python. See the note below about the quotes. |
| `name: Install test dependencies` | A label, to show on the results page |
| `run: pip install ...` | Run this ordinary shell command |
| `run: python -m compileall -q src space tests` | Check that every `.py` file is valid Python. `-q` means quiet. |
| `run: python -m pytest` | Run the tests. A failing test makes this step fail, and that makes the whole job fail. |

**Those quotes around `"3.13"` matter.** It's a classic YAML trap. Without quotes, YAML reads a number. That's harmless for `3.13`, but `3.10` would become the number `3.1`, and you'd be asking for Python 3.1. Always quote version numbers.

**What about `compileall`?** Why have it, when pytest imports the code anyway? Because pytest only imports the files that tests touch. `space/app.py` and parts of `src/` don't get imported in these tests, since they need heavy packages. `compileall` still catches a syntax error in any of them.

### Why it installs only two packages

Look closely at the install line. There's no `torch`, no `transformers`, no `peft`: only `pytest` and `PyYAML`.

There are two reasons:

1. **Speed.** PyTorch is gigabytes. The tests take seconds, so waiting minutes to install packages they don't use would be silly.
2. **It enforces a rule.** Back in Chapter 20, you learned that files should import heavy things inside functions, and that `runtime.py` has to work before anything's installed. A rule like that is easy to forget. Here, a robot enforces it. If someone adds `import torch` to the top of `src/config.py`, then CI fails right away, even though everything still works on their laptop.

You'll see exactly that in a few minutes.

## Try it: be the robot yourself

Before you push, you can do what the robot does, on your own machine. It needs a fresh venv with only those two packages:

```bash
python3 -m venv ~/ci-sim
~/ci-sim/bin/pip install pytest==9.2.0 PyYAML==6.0.3
~/ci-sim/bin/python -m compileall -q src space tests
~/ci-sim/bin/python -m pytest
```

Using a program by its full path, like `~/ci-sim/bin/python`, doesn't need activating. Your normal `.venv` stays as it is.

Everything should pass here too. If a test fails here but passes in `.venv`, then you've caught something that only the empty desk reveals.

## Try it: your first CI run

```bash
git add .github/workflows/ci.yml
git commit -m "Run the tests on every push"
git push
```

That push started the robot. Watch it from your terminal, with the `gh` tool from Chapter 6:

```bash
gh run list
gh run watch
```

`gh run list` shows recent runs. `gh run watch` follows one live, and may ask you to pick which run. It should take a minute or two. If it says there are no runs yet, wait a few seconds and try again, since GitHub needs a moment to notice your push.

**If your push is refused** with `refusing to allow an OAuth App to create or update workflow`, your `gh` login doesn't have permission to change workflow files. This fixes it:

```bash
gh auth refresh -s workflow
git push
```

Now look in your browser:

```bash
gh repo view --web
```

Click the **Actions** tab, and then your run. Click the `test` job, and you'll see each step you wrote, with its label. Click a step to read its full output, including pytest's.

Go back to your repo's main page. There's now a small green tick beside your latest commit. Click it, and you'll see the checks.

### The badge

Look at the top of your README, which came from the answer key:

```markdown
[![CI](https://github.com/YOUR-USERNAME/text-to-sql-rebuild/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-USERNAME/text-to-sql-rebuild/actions/workflows/ci.yml)
```

It has two parts: an image inside a link. The image address, ending in `badge.svg`, is a little picture that GitHub draws on demand, showing the workflow's latest result. So it's always up to date. On your GitHub page, it should now say **CI passing**.

It's a small thing, but people notice. A green badge on a portfolio project tells them that the tests exist and that they're really run.

## Break it: a broken function

You're going to break things on purpose, and it's best not to do that on `main`. Use a **branch**, as you practised in Chapter 6.

```bash
git switch -c break-ci
```

Now break the normalizer from Chapter 9, by joining tokens without a space:

```bash
sed -i 's/return " ".join(tokens)/return "".join(tokens)/' src/sql_eval.py
git diff
```

Commit it and push the branch. Since `on: push` covers every branch, CI runs:

```bash
git add src/sql_eval.py
git commit -m "Break the SQL normalizer on purpose"
git push -u origin break-ci
gh run watch
```

The job fails, with a red cross. Now find out why:

```bash
gh run view --log-failed
```

If it asks which run you mean, pick the newest. This prints only the output of the step that failed. You'll see the same pytest output you've learned to read. Check your email too: GitHub normally sends you a message when a run fails.

Your `main` branch and its badge are unaffected, because all this happened on a branch.

## Break it: "but it works on my machine"

This is the failure that CI exists for. Undo the first break:

```bash
git restore --source=main src/sql_eval.py
```

Now add a heavy import at the very top of `src/config.py`, right after the `from __future__` line:

```python
import torch
```

Test it on your laptop:

```bash
python -m pytest
```

**Everything passes.** Your `.venv` has PyTorch, so nothing looks wrong. If you stopped here, you'd be sure the change was safe.

Now push it:

```bash
git add src/config.py src/sql_eval.py
git commit -m "Add a heavy import to the config"
git push
gh run watch
gh run view --log-failed
```

It fails, with something like:

```text
ModuleNotFoundError: No module named 'torch'
```

So who's right? **CI is.** That import would really hurt you, in two ways:

- `src/pipeline.py` imports `src.config` before it calls `configure_process_env`. So PyTorch would load before the environment settings that are meant to come first (Chapter 20).
- The README promises that `make readme` needs only `huggingface_hub` and `PyYAML`. With this import, it would stop working on a machine without PyTorch.

Your laptop couldn't show you either problem. The empty desk could.

### Clean up

Go back to `main`, and delete the branch in both places:

```bash
git switch main
git branch -D break-ci
git push origin --delete break-ci
```

Check that nothing's left behind:

```bash
git status
diff src/sql_eval.py answer-key/src/sql_eval.py
diff src/config.py answer-key/src/config.py
gh run list
```

The `diff` commands should print nothing. `gh run list` still shows your failed runs, as a record of what happened, and that's fine.

## The publish script

The last file in the project is `scripts/publish_github.sh`. It's a **shell script**: a text file full of terminal commands, run in order. It's what took the original project from a folder to a GitHub repo.

You already created your repo by hand in Chapter 6, so you won't need to run this. But you'll understand it completely, as bash scripting is a useful skill by itself.

### Try it: bash scripting from zero

Go to your playground:

```bash
cd ~/playground
```

Make `hello.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

NAME="${1:-world}"
echo "Hello, $NAME"
echo "This script is at: $0"
echo "Its folder is: $(dirname "$0")"

if [ -d /tmp ]; then
  echo "/tmp is a folder"
fi

if [ ! -d /nope ]; then
  echo "/nope isn't a folder"
fi

if git --version >/dev/null 2>&1; then
  echo "git works"
fi

false
echo "You will never see this line"
```

Run it these ways:

```bash
bash hello.sh
bash hello.sh friend
```

Expected, for the second one:

```text
Hello, friend
This script is at: hello.sh
Its folder is: .
/tmp is a folder
/nope isn't a folder
git works
```

The last line never prints. Let's go through what each part does:

| Syntax | Meaning |
|---|---|
| `#!/usr/bin/env bash` | The **shebang**. If this file is run directly, it says which program should read it. |
| `set -e` | Stop at the first command that fails. **Without this, a bash script carries on after errors.** |
| `set -u` | Using a variable that doesn't exist is an error, instead of quietly being empty |
| `set -o pipefail` | In `a \| b`, fail if **either** command fails, not only the last one |
| `$1` | The first argument after the script's name |
| `${1:-world}` | The first argument, or `world` if there isn't one |
| `$0` | The script's own path |
| `$(command)` | Run this command, and put its output here |
| `"$NAME"` | Always quote variables, or a value with a space turns into two words |
| `[ -d path ]` | Is this path a folder? |
| `[ ! -d path ]` | The `!` means "not" |
| `if command; then` | Runs the command, and goes in if it **succeeded** (exit code 0) |
| `>/dev/null 2>&1` | Throw away the normal output and the errors |
| `false` | A command that always fails. It's handy for testing. |

**Break it.** Delete the `set -euo pipefail` line, and run it again. Now `You will never see this line` prints. In a script that pushes code, carrying on after a failed step is dangerous. Put the line back.

**Try it: making a script runnable.** A file needs permission to run directly:

```bash
./hello.sh
```

```text
bash: ./hello.sh: Permission denied
```

```bash
chmod +x hello.sh
./hello.sh
```

Now it works, and this is when the shebang gets used. `chmod +x` adds the "executable" permission.

### Build it: the real script

Back to the project:

```bash
cd ~/text-to-sql-rebuild
mkdir -p scripts
```

Make `scripts/publish_github.sh`:

```bash
#!/usr/bin/env bash
# First-time setup: create the public GitHub repo the notebooks clone from, then push.
# Later runs commit and push any new changes.
# Usage: bash scripts/publish_github.sh [repo-name]
set -euo pipefail
cd "$(dirname "$0")/.."

REPO_NAME="${1:-sft-text-to-sql}"

if [ ! -d .git ]; then
  git init -b main
fi

git add -A
if ! git diff --cached --quiet; then
  git commit \
    -m "Build text-to-SQL fine-tuning pipeline" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
fi

if git remote get-url origin >/dev/null 2>&1; then
  git push -u origin main
else
  gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
fi

echo "Done. CI runs the CPU tests on every push. Notebooks clone from this repo."
```

```bash
diff scripts/publish_github.sh answer-key/scripts/publish_github.sh
```

### Line by line

| Code | What it does |
|---|---|
| `set -euo pipefail` | If anything fails, stop. A half-finished publish is worse than none. |
| `cd "$(dirname "$0")/.."` | Go to the project's root folder, wherever you ran this from. `dirname` gives `scripts`, and `/..` goes up one level. |
| `REPO_NAME="${1:-sft-text-to-sql}"` | The repo name you passed, or a default |
| `if [ ! -d .git ]` | Not a git repo yet? |
| `git init -b main` | Then make one, with `main` as the branch's name |
| `git add -A` | Stage **everything** that `.gitignore` doesn't hide. That's why getting `.gitignore` right in Chapter 5 mattered. |
| `git diff --cached --quiet` | Is anything staged? This prints nothing, and succeeds if there's **no** difference. |
| `if ! git diff ...` | So `!` means "if there **is** something staged". This avoids a `nothing to commit` failure, which `set -e` would treat as fatal. |
| `git commit -m "..." -m "..."` | Two `-m` flags make two paragraphs: a title, and a body |
| `\` at the end of a line | The command continues on the next line |
| `git remote get-url origin` | Does this repo already have a remote? |
| `git push -u origin main` | Yes: just push |
| `gh repo create ... --public --source=. --remote=origin --push` | No: create it on GitHub, connect it and push. You ran this same command in Chapter 6. |

**It's safe to run twice.** On a second run, `.git` exists, so there's no `init`. If nothing has changed, there's no commit. The remote exists, so there's a plain push. It's idempotent, like everything else in this project.

**The `Co-Authored-By` line** is a Git convention: GitHub shows that person as a co-author of the commit. It's in the original because Claude wrote that code. This is your script now. You typed your version yourself, so whether to keep that line is your choice. If you remove it, `diff` will show that one difference, and that's fine.

**Why doesn't the file have `chmod +x`?** The Makefile runs it as `bash scripts/publish_github.sh`, which reads the file without needing the permission. The answer key's copy isn't marked executable either.

**Don't run it in this project.** You already have your repo, and your own commit history with good messages. It would sweep everything into a single commit with that generic message. `make publish` is the same thing. It's for someone starting from the finished code.

Commit:

```bash
git add scripts/publish_github.sh
git commit -m "Add the GitHub publish script"
git push
```

## Finish your README

Your README still has two placeholders at the top, for your Hugging Face name:

```bash
grep -n "hf-username" README.md
```

Fill them in:

```bash
sed -i 's#<hf-username>#YOUR-HF-NAME#g' README.md
```

Your README also mentions a `tutorial/` folder, which your repo doesn't have. Open `README.md`, and delete the `tutorial/` line under **Repo layout** and the whole **Learn to build it** section.

Now read your README from top to bottom, as a stranger would. Check you can explain each section:

| README section | Where you learned it |
|---|---|
| Results tables | Chapters 25, 36 |
| How execution accuracy is measured | Chapters 9, 10, 11 |
| Setup, secrets, GPU | Chapters 13, 16, 20, 30 |
| How to run, and the notebooks | Chapters 37, 38 |
| After a disconnect | Chapters 25, 32, 33 |
| Automation | Most of the book |
| Repo layout | Chapter 1, and then each file's own chapter |
| Configuration highlights | Chapters 19, 27, 28, and the next chapter |
| Limitations | Chapters 10, 36 |

**Limitations** deserves a second look. It's the section that says what the project *can't* do. Beginners often leave that out, afraid it makes the work look weak. It does the opposite. It shows that you understand your own results.

```bash
git add README.md
git commit -m "Fill in the Hugging Face links"
git push
```

Then check that the badge is green.

## You're done when

- [ ] `diff` is silent for `ci.yml`, and for `publish_github.sh` except for any line you chose to change.
- [ ] Your repo shows a green **CI passing** badge.
- [ ] You can explain each line of `ci.yml`.
- [ ] You can explain why CI installs only two packages.
- [ ] You've seen a test pass on your laptop and fail on CI, and you can explain why CI was right.
- [ ] You've read a failure with `gh run view --log-failed`.
- [ ] You can write a small bash script, and you can explain `set -euo pipefail`, `$1` and `$(...)`.

Next: [Chapter 40: QLoRA and bitsandbytes](40-qlora.md)
