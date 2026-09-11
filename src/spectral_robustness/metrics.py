from __future__ import annotations

from typing import Any

import numpy as np
import torch


def ranking_observations(
    scores: torch.Tensor, valid: torch.Tensor, targets: torch.Tensor
) -> dict[str, torch.Tensor]:
    if not torch.all(valid.gather(1, targets[:, None])):
        raise ValueError("The correct candidate must be valid")
    masked_scores = scores.masked_fill(~valid, float("-inf"))
    correct_scores = scores.gather(1, targets[:, None])
    ranks = 1 + ((scores > correct_scores) & valid).sum(dim=1)
    probabilities = torch.softmax(masked_scores, dim=1)
    return {"rank": ranks, "confidence": probabilities.max(dim=1).values}


def summarize_observations(
    ranks: np.ndarray, confidence: np.ndarray, config: dict[str, Any]
) -> dict[str, float]:
    if len(ranks) == 0:
        raise ValueError("Metrics require at least one sample")
    if (
        np.any(ranks < 1)
        or not np.isfinite(confidence).all()
        or np.any((confidence < 0) | (confidence > 1))
    ):
        raise ValueError("Invalid ranks or confidences")
    metrics = {"mrr": float(np.mean(1.0 / ranks))}
    for cutoff in config["recall_cutoffs"]:
        metrics[f"recall_at_{cutoff}"] = float(np.mean(ranks <= cutoff))
    bins = config["calibration_bins"]
    assignments = np.minimum((confidence * bins).astype(int), bins - 1)
    counts = np.bincount(assignments, minlength=bins)
    confidence_sums = np.bincount(assignments, weights=confidence, minlength=bins)
    correct_sums = np.bincount(assignments, weights=(ranks == 1), minlength=bins)
    metrics["expected_calibration_error"] = float(
        np.abs(correct_sums - confidence_sums).sum() / counts.sum()
    )
    return metrics


def paired_bootstrap(
    contributions: np.ndarray, resamples: int, seed: int
) -> dict[str, np.ndarray]:
    if (
        contributions.ndim != 3
        or contributions.shape[1] == 0
        or contributions.shape[2] != 30
    ):
        raise ValueError("Contributions must have shape [models, samples, 30 views]")
    if resamples < 1 or not np.isfinite(contributions).all():
        raise ValueError(
            "Bootstrap requires finite contributions and positive resamples"
        )
    sample_means = contributions.mean(axis=2)
    rng = np.random.default_rng(seed)
    estimates = np.empty((resamples, contributions.shape[0]), dtype=float)
    for index in range(resamples):
        selected = rng.integers(contributions.shape[1], size=contributions.shape[1])
        estimates[index] = sample_means[:, selected].mean(axis=1)
    return {
        "estimate": sample_means.mean(axis=1),
        "resamples": estimates,
        "interval": np.quantile(estimates, [0.025, 0.975], axis=0),
    }
