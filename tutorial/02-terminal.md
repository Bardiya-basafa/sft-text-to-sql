# Chapter 2: The terminal

**Runs on:** your laptop.

Every tool in this project is driven by typed commands. So this is the first skill.

## What a terminal is

Normally you use a computer by pointing and clicking. A terminal is the other way: you type a
sentence, press Enter, and the computer does it and prints a reply.

**Think of it like this:** clicking is pointing at pictures on a menu. The terminal is telling the
waiter exactly what you want. It takes longer to learn, but you can ask for things that aren't
on the menu, and you can write the order down and repeat it later.

Three words people mix up:

- **Terminal:** the window you type in.
- **Shell:** the program inside the window that reads your commands.
- **Command:** one thing you ask for.

## Fish or bash

Your computer's default shell is **fish**. Most tutorials on the internet, and all the commands in
this one, are written for a different shell called **bash**. They are almost the same, but a few
things differ, and those differences cause confusing errors.

The fix takes one word. Whenever you open a terminal, type:

```bash
bash
```

Your prompt will change a little. You are now in bash, inside fish. Type `exit` to leave. If you
ever see an error mentioning `Unsupported use of '='` or `fish:`, you forgot this step.

## Your first commands

**Try it.** Open a terminal, type `bash`, then type each line and press Enter.

```bash
pwd
```

`pwd` means "print working directory". The shell is always "standing" inside one folder, and this
tells you which one. A *directory* is just another word for a folder.

```bash
ls
ls -l
ls -a
ls -la
```

`ls` lists files. The part after the dash is a *flag*, an option that changes the behaviour.

- `-l` shows the long form, with sizes and dates.
- `-a` shows all files, including hidden ones. Hidden files start with a dot, like `.gitignore`.
- You can combine them: `-la`.

```bash
mkdir ~/playground
cd ~/playground
pwd
```

`mkdir` makes a directory. `cd` means "change directory", so you walk into it. `~` is shorthand
for your home folder, so `~/playground` is the same as `/home/bardiya/playground`.

## Paths: how to name a location

A *path* is an address for a file. There are two kinds.

- **Absolute** paths start with `/` and work from anywhere: `/home/bardiya/playground`
- **Relative** paths start from where you are standing: `notes/day1.txt`

Special names:

| Name | Means |
|---|---|
| `~` | Your home folder |
| `.` | The folder you're in |
| `..` | The folder one level up |

**Try it.**

```bash
mkdir -p a/b/c
cd a/b/c
pwd
cd ..
pwd
cd ../..
pwd
```

The `-p` flag means "make the parent folders too, and don't complain if they exist". You'll
meet this same idea in Python as `parents=True, exist_ok=True`.

Use the Tab key. Type `cd a/` and press Tab, and the shell finishes the word for you. This prevents
most typing mistakes. Press the Up arrow to bring back your last command.

## Making and looking at files

**Try it.**

```bash
cd ~/playground
echo "hello" > note.txt
cat note.txt
echo "second line" >> note.txt
cat note.txt
wc -l note.txt
```

- `echo` prints text.
- `>` sends the output into a file and **replaces** what was there.
- `>>` sends the output to the **end** of the file.
- `cat` prints a file.
- `wc -l` counts its lines. You should see `2 note.txt`.

Be careful with `>`: it destroys the old contents without asking.

Other commands for looking at files:

```bash
head -n 1 note.txt      # the first line
tail -n 1 note.txt      # the last line
less note.txt           # scroll through it, press q to quit
```

Everything after a `#` is a *comment*. The shell ignores it.

## Copying, moving, deleting

```bash
cp note.txt copy.txt        # copy
mv copy.txt renamed.txt     # move or rename
rm renamed.txt              # delete
ls
```

`rm` doesn't use a trash can. A deleted file is gone. `rm -r folder` deletes a folder and everything
inside it, so read those commands twice before you press Enter.

## Searching

```bash
echo "SELECT name FROM t" > q.sql
echo "SELECT age FROM t" >> q.sql
grep name q.sql
grep -n SELECT q.sql
find ~/playground -name "*.sql"
```

- `grep` finds lines containing some text. `-n` adds line numbers.
- `find` finds files by name. `*` means "anything".

## Pipes: joining commands together

The `|` symbol, called a *pipe*, feeds the output of one command into the next.

**Think of it like this:** a row of kids passing a bucket. Each one does a small job, then passes it
on.

```bash
ls -la | wc -l
cat q.sql | grep age
```

The first counts the lines in a directory listing. The second prints only the matching lines.

## Environment variables

An *environment variable* is a named note that a program can read. Your project uses these for
secrets like `HF_TOKEN`, and for settings like `CUDA_VISIBLE_DEVICES`.

**Try it.**

```bash
export GREETING="hi there"
echo $GREETING
env | grep GREETING
bash -c 'echo "child sees: $GREETING"'
```

`export` creates the variable and passes it to any program you start from this shell. Those programs
are called *child processes*. The last line starts a new bash, which still sees the note.

Now see what happens without `export`:

```bash
PRIVATE="just me"
echo $PRIVATE
bash -c 'echo "child sees: $PRIVATE"'
```

The child prints nothing after the colon. This matters later: the project copies secrets into
exported variables so that the programs it starts can read them.

You can set a variable for one command only:

```bash
GREETING="just this once" bash -c 'echo $GREETING'
echo $GREETING
```

Variables disappear when you close the terminal.

## Exit codes: how programs report failure

Every command finishes with a number. Zero means success. Anything else means failure. `$?` holds
the last one.

**Try it.**

```bash
ls ~/playground
echo $?
ls /no/such/folder
echo $?
```

You should see `0` the first time and a non-zero number the second time (`2` on most Linux systems).

This matters because of how scripts decide whether to continue:

```bash
mkdir -p demo && cd demo && echo "all good"
cd ..
ls /no/such/folder && echo "this never prints"
```

`&&` means "only do the next thing if the last one succeeded". The whole project depends on exit
codes: `src/runtime.py` checks them, Make checks them, and GitHub Actions marks a run red because of
them.

## Quotes

Spaces separate words in the shell, so text with spaces needs quotes.

```bash
mkdir "my folder"       # one folder called: my folder
ls
rm -r "my folder"
echo "home is $HOME"    # double quotes: variables get filled in
echo 'home is $HOME'    # single quotes: exactly what you typed
```

## Scripts

A *script* is a text file full of commands.

**Try it.**

```bash
cat > hello.sh << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "running in: $(pwd)"
echo "first argument: ${1:-nothing given}"
EOF
bash hello.sh
bash hello.sh banana
```

New pieces here, and you will see all of them again in `scripts/publish_github.sh`:

- `cat > hello.sh << 'EOF'` writes everything up to the line `EOF` into a file.
- `#!/usr/bin/env bash` is called a *shebang*. It tells the system which program runs this file.
- `set -euo pipefail` makes the script strict. `-e` stops at the first failure. `-u` treats an unset
  variable as an error. `-o pipefail` makes a pipe fail if any part of it fails. Without this line, a
  bash script keeps going after an error, and that's dangerous.
- `$(pwd)` runs a command and pastes its output in.
- `$1` is the first argument. `${1:-nothing given}` means "use a default if it's missing".

To run a script directly as a program, mark it executable:

```bash
chmod +x hello.sh
./hello.sh
```

## Stopping things

- `Ctrl+C` stops the running command. You will use this a lot.
- `q` quits `less`.

**Break it.** Run a command that never ends, then stop it.

```bash
sleep 1000
```

Press `Ctrl+C`. Check the exit code with `echo $?`. It won't be zero, because the command was
interrupted.

## An editor

You need a program for editing text files. [VS Code](https://code.visualstudio.com/) is free and
the most common choice. Open a folder from the terminal with:

```bash
code ~/playground
```

If `code` isn't found and you don't want to install anything right now, `nano note.txt` works inside
the terminal. `Ctrl+O` saves, and `Ctrl+X` exits.

## One more: the `sed` find-and-replace

You will use this once in Chapter 38.

```bash
echo "the cat sat" > s.txt
sed -i 's/cat/dog/g' s.txt
cat s.txt
```

`s/cat/dog/g` means "substitute cat with dog, globally". `-i` edits the file in place.

## You're done when

- [ ] You can make a folder, walk into it, make a file, and delete it, without looking anything up.
- [ ] You can explain the difference between `>` and `>>`.
- [ ] You can explain what `|` does.
- [ ] You can set an environment variable and show that a child process can see it.
- [ ] You can check the exit code of a command, and you know what 0 means.
- [ ] You remember to type `bash` when you open a terminal.

Next: [Chapter 3: Python, the language](03-python-language.md)
