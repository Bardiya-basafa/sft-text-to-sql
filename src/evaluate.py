"""Step 1 and 4: score the base or fine-tuned model on the held-out test split.

Predictions are appended per batch and mirrored to the Hub, so a disconnect loses at most
one sync interval. A fingerprint discards stale predictions if the prompt, the test set
or the model changes. Scoring always reruns from the saved predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from src.config import ProjectConfig, load_config
from src.data import load_split, read_jsonl, write_jsonl
from src.hub import restore_artifacts, sync_artifacts
from src.prompts import SYSTEM_PROMPT, build_prompt_messages, extract_sql
from src.runtime import (
    artifacts_dir,
    configure_process_env,
    file_sha256,
    package_versions,
)
from src.sql_eval import compare_queries, comparison_to_dict, summarize_scores

WHICH = ("base", "finetuned")


def _adapter_dir(cfg: ProjectConfig) -> Path:
    return artifacts_dir() / cfg.run_subdir / "best_adapter"


def _fingerprint(cfg: ProjectConfig, which: str, rows: list[dict[str, Any]]) -> str:
    parts = [
        SYSTEM_PROMPT,
        which,
        cfg.model.name,
        cfg.model.revision,
        str(cfg.eval.max_new_tokens),
        str(cfg.model.load_in_4bit),
        *sorted(row["id"] for row in rows),
    ]
    if which == "finetuned":
        weights = _adapter_dir(cfg) / "adapter_model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found. Run the training step first.")
        parts.append(file_sha256(weights))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _load_model(cfg: ProjectConfig, which: str) -> tuple[Any, Any]:
    from src.generate import load_inference_model

    if which == "base":
        return load_inference_model(cfg)
    if cfg.ship.merge:
        merged = artifacts_dir() / cfg.run_subdir / "merged"
        if not (merged / "config.json").exists():
            raise FileNotFoundError(f"{merged} not found. Run: python -m src.ship --action merge")
        return load_inference_model(cfg, model_path=merged)
    return load_inference_model(cfg, adapter_path=_adapter_dir(cfg))


def _generate_pending(
    cfg: ProjectConfig,
    which: str,
    pending: list[dict[str, Any]],
    predictions_path: Path,
    meta: dict[str, Any],
    meta_path: Path,
) -> None:
    from src.generate import generate_texts
    from src.runtime import peak_vram_gb, require_gpu

    meta.update(require_gpu())
    subdir = cfg.eval_subdir(which)
    model, tokenizer = _load_model(cfg, which)
    since_sync = 0
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with open(predictions_path, "a", encoding="utf-8") as handle:
        for start in range(0, len(pending), cfg.eval.batch_size):
            batch = pending[start : start + cfg.eval.batch_size]
            prompts = [build_prompt_messages(row["context"], row["question"]) for row in batch]
            started = time.monotonic()
            outputs = generate_texts(model, tokenizer, prompts, cfg.eval.max_new_tokens)
            meta["generation_seconds"] += time.monotonic() - started
            for row, output in zip(batch, outputs, strict=True):
                record = {"id": row["id"], "raw_output": output, "pred_sql": extract_sql(output)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

            for key, value in peak_vram_gb().items():
                meta[key] = max(meta.get(key, 0.0), value)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            done = start + len(batch)
            since_sync += len(batch)
            print(f"[{which}] generated {done}/{len(pending)}", flush=True)
            if since_sync >= cfg.eval.sync_every:
                sync_artifacts(subdir)
                since_sync = 0


def run_eval(cfg: ProjectConfig, which: str, *, force: bool = False) -> dict[str, Any]:
    subdir = cfg.eval_subdir(which)
    restore_artifacts(subdir)
    if which == "finetuned":
        restore_artifacts(cfg.run_subdir)

    out_dir = artifacts_dir() / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "meta.json"

    rows = load_split(cfg, "test")
    fingerprint = _fingerprint(cfg, which, rows)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    done: dict[str, dict[str, Any]] = {}
    if force or meta.get("fingerprint") != fingerprint:
        predictions_path.unlink(missing_ok=True)
        meta = {"fingerprint": fingerprint, "generation_seconds": 0.0}
    elif predictions_path.exists():
        done = {record["id"]: record for record in read_jsonl(predictions_path)}
        write_jsonl(predictions_path, done.values())

    pending = [row for row in rows if row["id"] not in done]
    if pending:
        print(f"[{which}] {len(done)} predictions restored, {len(pending)} to generate.")
        _generate_pending(cfg, which, pending, predictions_path, meta, meta_path)
        done = {record["id"]: record for record in read_jsonl(predictions_path)}
    else:
        print(f"[{which}] all {len(rows)} predictions already exist; rescoring.")

    scored = []
    for row in rows:
        record = done[row["id"]]
        comparison = compare_queries(
            record["pred_sql"],
            row["answer"],
            row["context"],
            num_databases=cfg.eval.num_databases,
            rows_per_table=cfg.eval.rows_per_table,
            seed=cfg.seed,
        )
        scored.append(
            {
                "id": row["id"],
                "question": row["question"],
                "context": row["context"],
                "gold_sql": row["answer"],
                "pred_sql": record["pred_sql"],
                "raw_output": record["raw_output"],
                **comparison_to_dict(comparison),
            }
        )
    write_jsonl(out_dir / "scored.jsonl", scored)

    metrics = {
        "eval_name": cfg.eval_name(which),
        "which": which,
        "model": cfg.model.name,
        "quantization": "4-bit NF4" if cfg.model.load_in_4bit else "none",
        **summarize_scores(scored),
        "num_databases": cfg.eval.num_databases,
        "rows_per_table": cfg.eval.rows_per_table,
        "generation_seconds": round(meta.get("generation_seconds", 0.0), 1),
        "seconds_per_example": round(meta.get("generation_seconds", 0.0) / max(len(rows), 1), 3),
        "peak_vram_allocated_gb": meta.get("peak_vram_allocated_gb", 0.0),
        "peak_vram_reserved_gb": meta.get("peak_vram_reserved_gb", 0.0),
        "gpu_name": meta.get("gpu_name"),
        "versions": package_versions(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sync_artifacts(subdir)
    printable = {key: value for key, value in metrics.items() if key != "versions"}
    print(json.dumps(printable, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--which", choices=WHICH, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true", help="Discard saved predictions.")
    args = parser.parse_args()
    configure_process_env()
    run_eval(load_config(args.config, smoke=args.smoke), args.which, force=args.force)


if __name__ == "__main__":
    main()
