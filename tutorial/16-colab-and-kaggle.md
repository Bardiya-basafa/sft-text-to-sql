# Chapter 16: Notebooks, Colab and Kaggle

**Runs on:** your browser.

Training needs a GPU. Your laptop doesn't have a suitable one, and renting one costs money. Google and Kaggle both lend
them out for free, with limits. Learning those limits is half of this chapter, because the whole project is designed around
them.

## What a GPU is

A *CPU* is the main chip in a computer: a few very smart workers. A *GPU* is a graphics chip: thousands of simple workers,
all doing maths at the same time. Training a model is mostly multiplying huge tables of numbers, so it runs far faster on a
GPU.

**Think of it like this:** a CPU is four professors. A GPU is a stadium full of kids who can each do one simple sum. If you
need a million sums done, take the stadium.

A GPU has its own separate memory, called **VRAM**. Your model and data must fit inside it. The free GPU here is an NVIDIA
**T4**, with about 15 GB of VRAM. **CUDA** is NVIDIA's system for running general maths on its GPUs. You'll see it in names
like `torch.cuda` and `CUDA_VISIBLE_DEVICES`.

## What a notebook is

A *notebook* is a document that mixes text with code you can run. It's made of *cells*:

- **Code cells** run, and show their output underneath.
- **Text cells** are for explanations, written in Markdown.

A running notebook has a *kernel*: one Python process that stays alive between cells, so variables from one cell are still there
in the next. The file itself ends in `.ipynb` ("IPython notebook"), and it's really JSON. Chapter 38 looks inside.

*Jupyter* is the original notebook software. **Colab** is Google's hosted version of it.

## Google Colab

**Try it.**

1. Go to <https://colab.research.google.com> and sign in.
2. Click **New notebook**.
3. In the menu, choose **Runtime > Change runtime type**, select **T4 GPU**, and save.
4. In the first cell, type this, then press `Shift+Enter` to run it:

```python
print("hello from Google's computer")
```

The first run takes a moment, because Google is assigning you a machine. That's your *runtime*.

### Shell commands in a notebook

A `!` at the start of a line runs it in a terminal rather than in Python. Put these in new cells:

```python
!nvidia-smi
```

`nvidia-smi` shows your GPU: its name (it should say Tesla T4), its memory, and what's using it. It's the first thing to run when
you wonder what the GPU is doing.

```python
!python --version
!pip list | grep -i -E "torch|transformers|peft|trl"
!df -h /content
```

This shows the Python version, which AI packages come pre-installed, and how much disk you have.

`%cd` is one of a few special notebook commands. A plain `!cd` runs in a temporary shell and has no lasting effect, so moving
around needs `%cd`:

```python
!mkdir -p demo
%cd demo
!pwd
%cd ..
```

### Everything vanishes

This is the most important lesson about Colab.

**Break it.**

```python
!echo "important results" > /content/my_results.txt
!cat /content/my_results.txt
```

Now choose **Runtime > Disconnect and delete runtime**. Then connect again and run:

```python
!cat /content/my_results.txt
```

`No such file or directory`. It's gone. So are your variables and any packages you installed. Colab gave you a borrowed computer,
and you handed it back.

This can also happen **without you asking**. Colab may disconnect you for idling or for using too many GPU hours, and these limits
aren't published and can change. You must plan for it.

So this project follows one rule: **anything that took real time gets saved to the cloud as soon as it's finished, and every step
starts by checking the cloud for existing work.**

### Secrets

You must not paste tokens into a notebook. A notebook is a document, and documents get shared.

**Build it.**

1. Click the **key icon** in the left sidebar.
2. Add a secret named `HF_TOKEN`, and paste your token as its value.
3. Turn on **Notebook access** for it.

Now read it from code:

```python
from google.colab import userdata
import os

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

from huggingface_hub import HfApi
print("I am:", HfApi().whoami()["name"])
```

You should see your username, without the token appearing anywhere in the notebook.

Why copy it into `os.environ`? The project runs its steps as separate programs, and `userdata` only works inside the notebook's
kernel. Environment variables pass down to child processes, as you saw in Chapter 2. So you read the secret once in the kernel, and
hand it down.

### Google Drive

Colab can attach your Google Drive as a folder, and it survives a disconnect.

```python
from google.colab import drive
drive.mount("/content/drive")
!ls /content/drive/MyDrive
```

It asks for permission the first time. In this project Drive is an optional extra backup (`USE_DRIVE = True`). The main store is
the Hugging Face Hub.

This `drive.mount` only exists on Colab. On Kaggle the project copies files to the same Drive folder instead, after a one-time setup that
the project README describes. Chapter 20 has the code.

### Opening a notebook from GitHub

A notebook in a public GitHub repo can be opened in Colab with this URL pattern:

```text
https://colab.research.google.com/github/USER/REPO/blob/main/notebooks/NAME.ipynb
```

That's what the "Open in Colab" badges are. Your changes in Colab don't go back to GitHub unless you save them there on purpose.

### Other useful things

- **Run all:** Runtime > Run all. It stops at the first error, as long as the code raises one.
- **Restart session:** Runtime > Restart session. It clears variables and keeps files. You need this after upgrading a package that's
  already been imported.

## Kaggle

**Kaggle** is a data science website owned by Google. It also offers free notebooks with GPUs, and it has two advantages:

- About 30 GPU hours per week, with a clear quota.
- **Save Version > Save & Run All** runs your notebook in the background, on their machines, with your browser closed. That's perfect for
  a job taking hours.

**Try it.**

1. Sign up at <https://www.kaggle.com>, and verify your phone number in your account settings. Internet access and GPUs require it.
2. Choose **Create > New Notebook**.
3. In the right-hand panel, under **Session options** or **Settings**: set **Accelerator** to **GPU T4 x2**, and turn **Internet** on.
4. Run a cell:

```python
!nvidia-smi
```

You should see **two** T4s. That's a trap. If the training code sees two GPUs, it may try to split work between them in a way that's
slower here and can cause errors. The project sets `CUDA_VISIBLE_DEVICES=0`, which hides the second GPU. You'll write that line in Chapter
20.

Kaggle sometimes offers an older GPU called the **P100**, which the current PyTorch doesn't support. Choosing **T4 x2** avoids it, and the
project stops with a clear error if it detects one.

### Secrets on Kaggle

1. Go to **Add-ons > Secrets** in the notebook menu.
2. Add `HF_TOKEN`, and tick the box to attach it to this notebook.

```python
from kaggle_secrets import UserSecretsClient
import os

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

### Files on Kaggle

Your working folder is `/kaggle/working`. Files there are kept as output when you save a version, and otherwise they vanish, as on Colab.

## Colab and Kaggle compared

| | Colab | Kaggle |
|---|---|---|
| GPU | T4 | T4 x2 |
| Quota | Varies, not published | About 30 hours per week |
| Close your browser? | Usually disconnects you | Fine, with Save & Run All |
| Work folder | `/content` | `/kaggle/working` |
| Secrets | `google.colab.userdata` | `kaggle_secrets` |
| Best for | Quick interactive work | Long unattended runs |

## The session recipe

Here's what you do at the start of any Colab session in this tutorial. Later, Chapter 38 turns this into proper notebooks. For now, keep this
somewhere handy.

**Cell 1: get the code and packages.**

```python
!git clone --depth 1 https://github.com/YOUR-USERNAME/text-to-sql-rebuild.git
%cd text-to-sql-rebuild
!pip install -q -r requirements.txt
```

`-q` means quiet. Colab may warn about package conflicts during install. Warnings are normal. Errors aren't.

**Cell 2: secrets.**

```python
from google.colab import userdata
import os

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

**To pick up your newest code later in the same session:**

```python
!git pull --ff-only
```

**Build it.** Add the `HF_TOKEN` secret now, if you haven't. Without it, `userdata.get` raises an error about a missing secret.

## You're done when

- [ ] You can open a Colab notebook with a T4 attached, and show it with `nvidia-smi`.
- [ ] You've seen a file disappear when the runtime was deleted.
- [ ] You can read a secret without showing it in the notebook.
- [ ] You can explain why secrets get copied into `os.environ`.
- [ ] You can explain why Kaggle's two GPUs are a trap, and how the project avoids it.
- [ ] You can say when you'd pick Kaggle over Colab.

Next: [Chapter 17: PyTorch and GPUs](17-pytorch.md)
