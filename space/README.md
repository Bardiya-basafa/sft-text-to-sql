---
title: Text to SQL Demo
emoji: 🗄️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Turn a question plus a table schema into SQLite.
---

# Text to SQL Demo

Paste `CREATE TABLE` statements and a question to get one SQLite query from a fine-tuned
Qwen2.5-0.5B model. Runs on the free CPU tier.

The app reads the model repo from the `MODEL_ID` Space variable. `python -m src.ship --action space`
sets it when it deploys. To deploy by hand, add `MODEL_ID` under Settings > Variables.

Generated queries are checked against empty in-memory tables with reads only. They never run on
real data, so review them before use.
