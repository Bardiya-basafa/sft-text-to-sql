# Chapter 6: Git and GitHub

**Runs on:** your laptop.

## Git: a time machine for your code

Everyone has done this: `essay.doc`, `essay_final.doc`, `essay_final_REALLY.doc`.

**Git** solves that properly. It takes snapshots of your whole project, and you can look at any
snapshot, compare two of them, or go back to one. Each snapshot is called a *commit*.

**GitHub** is a website that stores Git projects online. Git is the time machine, and it lives on
your laptop. GitHub is the cloud storage and sharing site for what the time machine records.

This project needs GitHub for a practical reason: the Colab notebooks start by downloading your code
from there.

## First-time setup

**Try it.**

```bash
git --version
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global init.defaultBranch main
```

Your name and email get written into each commit, and on a public repo anyone can read them. If you'd
like to keep your real email private, GitHub gives you a private no-reply address at
<https://github.com/settings/emails>. Use that.

## The three places your work lives

```text
Working folder  --git add-->  Staging area  --git commit-->  History
(files you edit)              (the next snapshot)            (saved snapshots)
```

**Think of it like this:** taking a class photo. Your folder is everyone on the playground. `git add`
is calling kids to stand in front of the camera. `git commit` is pressing the button. You choose who's
in the photo before you take it.

## Your first repository

**Build it.** A *repository* (repo) is a project tracked by Git.

```bash
cd ~/text-to-sql-rebuild
git init
git status
```

`git status` is the command you'll run most. It tells you what has changed. You should see your files
listed as "untracked". You should *not* see `.venv`, because `.gitignore` hides it.

You will see `answer-key` and `labs` though, and they shouldn't go in your repo. There's a private
ignore list that isn't shared with anyone, at `.git/info/exclude`:

```bash
echo "answer-key" >> .git/info/exclude
echo "labs/" >> .git/info/exclude
git status
```

Both should have gone from the list. (`labs/` is also empty right now, and Git ignores empty folders
anyway.)

Now take the first snapshot:

```bash
git add requirements.txt .gitignore pyproject.toml src/__init__.py
git status
git commit -m "Add project skeleton"
git log
```

Press `q` if `git log` opens in a scrolling view. Each commit has a long ID called a *hash* (Chapter 4
explained those), your name, the date and the message.

## See what changed

**Try it.**

```bash
echo "# a test comment" >> requirements.txt
git status
git diff
```

`git diff` shows the changes that haven't been staged. `+` is a line added, and `-` is a line removed.

Now throw that change away:

```bash
git restore requirements.txt
git status
```

`git restore` puts the file back to how it was in the last commit. Your unsaved edit is gone for good,
so only use it when you mean it.

## A useful habit: commit often

**Try it.** Make two more commits, then look at your history.

```bash
echo "first" > labs/ignored.txt
echo "demo" > demo.txt
git add demo.txt
git commit -m "Add demo file"
git rm demo.txt
git commit -m "Remove demo file"
git log --oneline
```

`labs/ignored.txt` was never included, because the folder is excluded. `git log --oneline` gives you a
short list. Look at any old version with `git show`:

```bash
git show HEAD~1 --stat
```

`HEAD` means "the latest commit", and `HEAD~1` means "one before that".

A good commit message says what changed, in a short sentence. For example, "Add exact-match scoring".

## A quick word on branches

A *branch* is a parallel line of work, so you can try something without touching the main line.

```bash
git switch -c experiment        # make a branch and move to it
echo "try" > idea.txt
git add idea.txt
git commit -m "Try an idea"
git switch main                 # back to main. idea.txt disappears!
ls
git switch experiment           # and it's back
ls
git switch main
git branch -D experiment        # delete the experiment
```

In this tutorial you will work directly on `main`.

## GitHub

**Build it.** Make an account at <https://github.com> if you don't have one. Then install the GitHub
command-line tool, `gh`:

```bash
gh --version
```

If it isn't found, follow <https://cli.github.com>. On Ubuntu, `sudo apt install gh` usually works.

Log in:

```bash
gh auth login
```

Choose GitHub.com, then HTTPS, then log in with a web browser. It will show a one-time code to paste
into the browser. Afterwards, check it:

```bash
gh auth status
```

### Create the online repo and upload

```bash
gh repo create text-to-sql-rebuild --public --source=. --remote=origin --push
```

Every part of this means something:

| Part | Meaning |
|---|---|
| `text-to-sql-rebuild` | The name on GitHub |
| `--public` | Anyone can read it. Colab needs this to download it without logging in. |
| `--source=.` | Use this folder |
| `--remote=origin` | Remember the GitHub address under the nickname `origin` |
| `--push` | Upload everything now |

Public means *public*. Never commit a password or token, because deleting it later doesn't remove it
from history. If that ever happens, treat the token as stolen and revoke it right away.

Now look at your repo in a browser:

```bash
gh repo view --web
```

### The daily loop

From now on, the end of each chapter looks like this:

```bash
git add -A
git status
git commit -m "Describe what you did"
git push
```

`git add -A` stages everything that isn't ignored. Always read `git status` before committing, to be
sure nothing unexpected is in there.

`git push` sends your commits to GitHub.

## Download a repo: clone and pull

**Try it.** This is what the notebooks do on Colab.

```bash
cd ~/playground
git clone --depth 1 https://github.com/YOUR-USERNAME/text-to-sql-rebuild.git clone-test
ls -a clone-test
```

- `git clone` downloads a repo.
- `--depth 1` downloads only the latest snapshot and skips the history, which is much quicker.

Change something in your real project, push it, and then update the clone:

```bash
cd ~/text-to-sql-rebuild
echo "" >> pyproject.toml
git add -A
git commit -m "Test a pull"
git push

cd ~/playground/clone-test
git -C ~/playground/clone-test pull --ff-only
cat pyproject.toml | wc -l
```

- `git pull` fetches new commits and applies them.
- `--ff-only` ("fast-forward only") refuses to do anything complicated. If histories have diverged,
  it stops with an error rather than creating a surprise merge. On Colab that's what you want.
- `-C folder` runs Git as if you were inside that folder.

Undo the test commit's change, so your file still matches the answer key:

```bash
cd ~/text-to-sql-rebuild
git restore --source=HEAD~1 pyproject.toml
diff pyproject.toml answer-key/pyproject.toml
git add -A
git commit -m "Undo the pull test"
git push
rm -rf ~/playground/clone-test
```

## Key words you'll hear

| Word | Meaning |
|---|---|
| Repo | A project tracked by Git |
| Commit | A snapshot |
| Staging | Choosing what goes into the next commit |
| Remote | An online copy, usually called `origin` |
| Push | Upload commits |
| Pull | Download commits |
| Clone | Download a whole repo for the first time |
| Branch | A parallel line of work |

## You're done when

- [ ] You can stage, commit and push without looking anything up.
- [ ] You can see the difference between two versions of a file with `git diff`.
- [ ] Your repo is visible on GitHub, and `.venv` isn't in it.
- [ ] You can explain why this repo needs to be public, and why secrets must never go in it.
- [ ] `diff pyproject.toml answer-key/pyproject.toml` prints nothing.

Next: [Chapter 7: SQL and SQLite from zero](07-sql-and-sqlite.md)
