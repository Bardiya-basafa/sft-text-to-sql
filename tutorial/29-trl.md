# Chapter 29: TRL, Accelerate and your first fine-tune

**Runs on:** Colab with a T4.

So far you've written training loops by hand. Real training has many more details: batching, mixed precision, accumulation, schedules, checkpoints, logging. Libraries handle all that.

## The layers

```text
  your code (src/train.py)
        |
  TRL: SFTTrainer            knows about chat messages and fine-tuning
        |
  Transformers: Trainer      the general training loop
        |
  Accelerate                 mixed precision, devices, accumulation
        |
  PyTorch                    the maths
```

| Library | What it does |
|---|---|
| **Accelerate** | Handles hardware details: moving things to the GPU, autocast and the grad scaler, gradient accumulation. You never call it directly. `Trainer` uses it, and so does `device_map`. |
| **Transformers `Trainer`** | The loop from Chapter 26, plus evaluation, checkpoints, logging, resuming and callbacks. |
| **TRL** (Transformer Reinforcement Learning) | Adds language-model fine-tuning on top. Despite its name, it's the standard library for fine-tuning. |

**SFT** stands for *Supervised Fine-Tuning*: fine-tuning from examples with known right answers. `SFTTrainer` is the class, and `SFTConfig` holds its settings.

What `SFTTrainer` adds over the plain `Trainer`:

- It accepts your dataset in `messages` format, and applies the chat template and tokenizes for you.
- It builds the labels, including the `-100` masking.
- It accepts `max_length`, `assistant_only_loss` and similar settings.

## The `{% generation %}` tags, finished

Chapter 15 left a question open. Here's the whole mechanism:

1. Your chat template wraps the assistant's answer in `{% generation %}` ... `{% endgeneration %}`.
2. With `assistant_only_loss=True`, TRL asks the tokenizer to report which tokens fall inside those tags. That comes back as a list of 1s and 0s, an *assistant mask*.
3. When building a batch, the *data collator* copies `input_ids` to `labels`, and sets `-100` wherever the mask is 0.
4. So the loss only covers the answer and `<|im_end|>`.

The exact internals could vary between TRL versions, so `train.py` doesn't simply trust them. It checks the result directly. You'll do the same in this lab.

A *data collator* is the function that takes several examples and forms them into one batch: padding them, and building labels.

## Your first fine-tune

You're going to train on a tiny dataset for a couple of minutes. The result won't be useful, but you'll have seen the whole thing work. And you'll see how much the project adds around this core.

**Try it.** New Colab notebook on a T4. Use the session recipe, so you have your code and the pinned packages.

**Cell 1:**

```python
!git clone --depth 1 https://github.com/YOUR-USERNAME/text-to-sql-rebuild.git
%cd text-to-sql-rebuild
!pip install -q -r requirements.txt
```

If Colab says a package was already imported, choose **Runtime > Restart session**, and in a new cell run `%cd /content/text-to-sql-rebuild`.

**Cell 2:** the data. Each example is a chat.

```python
from datasets import Dataset

from src.prompts import TRAINING_CHAT_TEMPLATE, build_chat_messages

examples = [
    ("CREATE TABLE head (age INTEGER)", "How many heads are older than 56?",
     "SELECT COUNT(*) FROM head WHERE age > 56"),
    ("CREATE TABLE city (name VARCHAR, population INTEGER)", "What is the largest population?",
     "SELECT MAX(population) FROM city"),
    ("CREATE TABLE film (title VARCHAR, year INTEGER)", "List the titles of films from 1999.",
     "SELECT title FROM film WHERE year = 1999"),
    ("CREATE TABLE pet (name VARCHAR, kind VARCHAR)", "How many pets are dogs?",
     'SELECT COUNT(*) FROM pet WHERE kind = "dog"'),
]
rows = [{"messages": build_chat_messages(*example)} for example in examples] * 6
dataset = Dataset.from_list(rows)
print(dataset)
print(dataset[0]["messages"][-1])
```

The only column you need is `messages`. TRL handles everything else.

**Cell 3:** the model, with LoRA.

```python
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

tokenizer = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
tokenizer.padding_side = "right"
tokenizer.chat_template = TRAINING_CHAT_TEMPLATE

model = AutoModelForCausalLM.from_pretrained(
    NAME, revision=REVISION, dtype=torch.float32, attn_implementation="sdpa"
)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
))
model.print_trainable_parameters()
```

Every line comes from the last few chapters. Right padding for training. The template with generation tags. `float32` weights. No cache.

**Cell 4:** the trainer.

```python
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir="toy-run",
    max_steps=40,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=1,
    learning_rate=0.0002,
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    assistant_only_loss=True,
    max_length=256,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
)
trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
)
print(trainer.train_dataset[0].keys())
```

`processing_class` is the current name for "the tokenizer". Older tutorials say `tokenizer=`, and that's gone. `report_to="none"` skips the chart logging for this test.

**Cell 5:** look at a real batch **before training**. Always do this.

```python
batch = trainer.data_collator([trainer.train_dataset[i] for i in range(2)])
print({key: value.shape for key, value in batch.items()})

ids = batch["input_ids"][0]
labels = batch["labels"][0]
print("--- the whole input")
print(tokenizer.decode(ids))
print("--- what's graded")
print(tokenizer.decode(labels[labels != -100]))
```

You should see the complete chat in the first section, and in the second **only the SQL followed by `<|im_end|>`.** That's the mask working. This is what `verify_label_mask` automates.

**Break it.** Do this once you've finished the rest of the lab, or in a separate run. Remove `assistant_only_loss=True` and rebuild the trainer. Now "what's graded" shows everything, including the system prompt. The model would spend most of its effort on text it's never supposed to write.

**Cell 6:** train.

```python
result = trainer.train()
print(result.metrics)
```

Watch the loss printed every 5 steps. On this tiny, repeated dataset, it should fall quickly toward zero, because the model can simply memorize four examples. That's overfitting on purpose, and it proves that the machinery is working.

**Cell 7:** ask it something.

```python
from src.generate import generate_texts
from src.prompts import build_prompt_messages

model.eval()
model.config.use_cache = True
tokenizer.padding_side = "left"

questions = [
    ("CREATE TABLE head (age INTEGER)", "How many heads are older than 56?"),    # it saw this
    ("CREATE TABLE car (make VARCHAR, price INTEGER)", "What is the highest price?"),    # it did not
]
prompts = [build_prompt_messages(*question) for question in questions]
for output in generate_texts(model, tokenizer, prompts, 64):
    print(repr(output))
```

Compare this to Chapter 18's untrained output. The style should already have changed: plain SQL with no chatter and no markdown. It may do well on the question it memorized, and do who-knows-what on the new one. Four examples can't teach a skill. That's why you have 10,000.

**Cell 8:** see what got saved.

```python
model.save_pretrained("toy-adapter")
!ls -la toy-adapter
```

## What this toy skips

The project's `train.py` is about 485 lines, and the core you just ran is about 60. Here's what the rest is for:

| The toy | The project |
|---|---|
| Trusts the template | Proves that it renders identically to the official one |
| You read the labels by eye | Checks them, and refuses to start if wrong |
| Hopes the right weights are trainable | Checks them, and their dtype |
| Saves nothing until the end | Saves to the Hub every 125 steps |
| A disconnect loses everything | Resumes from the newest checkpoint |
| No validation | Tracks validation loss, and keeps the best adapter |
| Prints to the screen | Logs to TensorBoard, and the charts continue after a disconnect |
| Forgets the numbers | Records metrics, peak VRAM and versions |

**That table is the difference between a demo and a pipeline.**

Disconnect your runtime.

## You're done when

- [ ] You can describe what each of TRL, Trainer and Accelerate is responsible for.
- [ ] You trained a model, and saw the loss fall.
- [ ] You looked at a batch's labels, and saw only the answer being graded.
- [ ] You saw the difference `assistant_only_loss` makes.
- [ ] You can explain what a data collator does.
- [ ] You can say what `train.py` adds over this toy, in your own words.

Next: [Chapter 30: TensorBoard](30-tensorboard.md)
