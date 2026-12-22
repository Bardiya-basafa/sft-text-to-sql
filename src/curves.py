"""Loss curves drawn from the Trainer's own log, for sessions where TensorBoard cannot open."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import ProjectConfig
from src.runtime import artifacts_dir

LOSS_CURVE_NAME = "loss_curve.png"

# Reference palette, light mode: first two categorical slots.
_SURFACE = "#fcfcfb"
_TRAIN = "#257de0"
_VALIDATION = "#f47230"
_TEXT = "#0b0b0b"
_TEXT_MUTED = "#52514e"
_GRID = "#e8e7e3"


def loss_series(
    log_history: list[dict[str, Any]],
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Split the log into (step, loss) points for training and validation, one per step."""
    train = {entry["step"]: float(entry["loss"]) for entry in log_history if "loss" in entry}
    validation = {
        entry["step"]: float(entry["eval_loss"]) for entry in log_history if "eval_loss" in entry
    }
    return sorted(train.items()), sorted(validation.items())


def plot_loss_curve(log_history: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train, validation = loss_series(log_history)
    figure, axis = plt.subplots(figsize=(8, 4.2), facecolor=_SURFACE)
    axis.set_facecolor(_SURFACE)
    for label, points, color, marker in (
        ("Training", train, _TRAIN, None),
        ("Validation", validation, _VALIDATION, "o"),
    ):
        if points:
            steps, losses = zip(*points, strict=True)
            axis.plot(
                steps, losses, color=color, linewidth=2, marker=marker, markersize=8,
                markeredgecolor=_SURFACE, markeredgewidth=2, label=label,
            )  # fmt: skip
    axis.set_title("Training and validation loss", loc="left", color=_TEXT)
    axis.set_xlabel("Optimizer step", color=_TEXT_MUTED)
    axis.set_ylabel("Loss", color=_TEXT_MUTED)
    axis.set_ylim(bottom=0)
    axis.tick_params(colors=_TEXT_MUTED, length=0)
    axis.grid(axis="y", color=_GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(_GRID)
    if train or validation:
        axis.legend(frameon=False, labelcolor=_TEXT)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(figure)


def show_loss_curve(cfg: ProjectConfig) -> None:
    """Display a finished run's loss curve in a notebook."""
    path = artifacts_dir() / cfg.run_subdir / LOSS_CURVE_NAME
    if not path.exists():
        print(f"No loss curve at {path}. It is written when training finishes.")
        return
    from IPython.display import Image, display

    display(Image(filename=str(path)))
