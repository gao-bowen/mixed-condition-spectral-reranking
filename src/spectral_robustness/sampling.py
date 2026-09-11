from __future__ import annotations

from typing import Any

import numpy as np
from spectral_robustness.randomness import stable_numpy_rng


def sample_training_batch(
    sample_count: int,
    views: list[dict[str, Any]],
    protocol: dict[str, Any],
    strategy: str,
    epoch_index: int,
    step_index: int,
    warmup_epochs: int,
    global_batch_size: int,
    rank: int,
    world_size: int,
) -> dict[str, np.ndarray]:
    if global_batch_size < world_size or global_batch_size % world_size:
        raise ValueError("Global batch size must be a positive multiple of world size")
    if strategy not in ("clean", "mixed"):
        raise ValueError("Training strategy must be clean or mixed")
    stage = "warmup" if epoch_index < warmup_epochs else "mixed"
    weights = protocol["sampling"][stage]
    probabilities = np.zeros(len(views), dtype=float)
    for index, view in enumerate(views):
        if strategy == "clean":
            probabilities[index] = float(view["family"] == "clean")
        else:
            bucket_size = sum(item["bucket"] == view["bucket"] for item in views)
            probabilities[index] = weights[view["bucket"]] / bucket_size
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or probabilities.sum() <= 0
    ):
        raise ValueError(
            "Sampling weights must be finite, nonnegative and have positive total"
        )
    probabilities /= probabilities.sum()
    rng = stable_numpy_rng(
        payload={"seed": protocol["seed"], "epoch": epoch_index, "step": step_index}
    )
    view_indices = rng.choice(len(views), size=global_batch_size, p=probabilities)
    sample_indices = rng.integers(sample_count, size=global_batch_size)
    local_size = global_batch_size // world_size
    selected = slice(rank * local_size, (rank + 1) * local_size)
    return {
        "sample_indices": sample_indices[selected],
        "view_indices": view_indices[selected],
    }
