"""Loss curve data extracted from the Trainer's log."""

from __future__ import annotations

from src.curves import loss_series


def test_splits_training_and_validation_and_ignores_other_entries():
    history = [
        {"step": 10, "loss": 2.0, "learning_rate": 0.1},
        {"step": 20, "loss": 1.0},
        {"step": 20, "eval_loss": 1.5},
        {"step": 20, "train_loss": 1.4},
        {"step": 20, "peak_vram_allocated_gb": 3.0},
    ]
    assert loss_series(history) == ([(10, 2.0), (20, 1.0)], [(20, 1.5)])


def test_keeps_one_point_per_step():
    history = [{"step": 4, "eval_loss": 1.0}, {"step": 4, "eval_loss": 0.9}]
    assert loss_series(history) == ([], [(4, 0.9)])
