"""Run the whole pipeline with one command. Rerun after a disconnect to continue.

Every step is idempotent and each runs in its own process, so GPU memory is fully released
between steps and finished work is skipped. --smoke runs everything on a tiny subset and
tests a real Hub resume: it stops training partway, deletes local checkpoints, then requires
training to continue from the Hub.

    python -m src.pipeline --config configs/lora_qwen05b.yaml --smoke
    python -m src.pipeline --config configs/lora_qwen05b.yaml
    python -m src.pipeline --config configs/qlora_qwen15b.yaml --compare configs/lora_qwen05b.yaml
"""

from __future__ import annotations

import argparse

from src.config import ProjectConfig, load_config
from src.hub import hub_enabled
from src.runtime import configure_process_env, run_module

STEPS = (
    "preflight", "data", "baseline", "train", "merge", "eval", "report", "ship", "space",
)  # fmt: skip


def build_plan(
    cfg: ProjectConfig, config_path: str, *, compare: str | None = None, use_hub: bool = True
) -> dict[str, list[tuple[str, list[str]]]]:
    """Map each step to the modules it runs. Steps that do not apply get an empty list."""
    flags = ["--config", config_path] + (["--smoke"] if cfg.smoke else [])
    compare_flags = ["--compare", compare] if compare else []
    if cfg.smoke:
        # Without the Hub, the local checkpoint is the only one there is to resume from.
        wipe = ["--wipe-local-checkpoints"] if use_hub else []
        train_commands = [
            ("src.train", [*flags, "--stop-after-steps", "2"]),
            ("src.train", [*flags, *wipe, "--require-resume"]),
        ]
    else:
        train_commands = [("src.train", flags)]
    return {
        "preflight": [("src.runtime", ["--preflight", *flags])],
        "data": [("src.data", flags)],
        "baseline": [("src.evaluate", ["--which", "base", *flags])],
        "train": train_commands,
        "merge": [("src.ship", ["--action", "merge", *flags])] if cfg.ship.merge else [],
        "eval": [("src.evaluate", ["--which", "finetuned", *flags])],
        "report": [("src.report", [*flags, *compare_flags, "--summary"])],
        "ship": [("src.ship", ["--action", "push", *flags])],
        "space": [("src.ship", ["--action", "space", *flags])] if cfg.ship.space_repo else [],
    }


def select_steps(requested: str | None) -> list[str]:
    if not requested:
        return list(STEPS)
    steps = [step.strip() for step in requested.split(",") if step.strip()]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise ValueError(f"Unknown steps {unknown}. Choose from {list(STEPS)}.")
    return [step for step in STEPS if step in steps]


def run_with_retries(module: str, args: list[str], retries: int) -> None:
    for attempt in range(retries + 1):
        try:
            run_module(module, *args)
            return
        except RuntimeError as exc:
            if attempt == retries:
                raise
            print(f"Retrying {module} after failure ({attempt + 1}/{retries}): {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", help=f"Comma-separated subset of: {','.join(STEPS)}")
    parser.add_argument("--compare", help="LoRA config to compare against in the report step.")
    parser.add_argument("--retries", type=int, default=1, help="Retries per command.")
    parser.add_argument(
        "--clean-smoke", action="store_true", help="Delete smoke state and -smoke repos, then exit."
    )
    args = parser.parse_args()

    configure_process_env()
    cfg = load_config(args.config, smoke=args.smoke or args.clean_smoke)

    if cfg.smoke:
        from src.hub import clean_smoke_state

        print("Clearing earlier smoke state (only paths and repos named *-smoke*).")
        clean_smoke_state(cfg)
        if args.clean_smoke:
            return

    plan = build_plan(cfg, args.config, compare=args.compare, use_hub=hub_enabled())
    for step in select_steps(args.steps):
        commands = plan[step]
        if not commands:
            print(f"\n=== {step}: not applicable to this config, skipping ===")
            continue
        print(f"\n=== {step} ===", flush=True)
        for module, module_args in commands:
            # A retry after the simulated disconnect would hide a resume failure.
            retries = 0 if cfg.smoke else args.retries
            run_with_retries(module, module_args, retries)
    print(f"\nPipeline finished: {cfg.run_name}")


if __name__ == "__main__":
    main()
