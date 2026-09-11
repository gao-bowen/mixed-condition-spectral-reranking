from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from spectral_robustness.distributed import progress, reduce_sum
from spectral_robustness.metrics import ranking_observations, summarize_observations
from spectral_robustness.synthetic import make_batch
from torch import nn


@torch.no_grad()
def evaluate(
    model: nn.Module,
    samples: list[dict[str, Any]],
    donor_pools: list[dict[str, list[int]]],
    views: list[dict[str, Any]],
    config: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    indices = np.arange(context["rank"], len(samples), context["world_size"])
    device = context["device"]
    metric_config = config["protocol"]["evaluation"]
    batch_size = config["run"]["evaluation_batch_size"]
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    rows = []
    for view_index in progress(
        values=range(len(views)),
        total=len(views),
        description="Evaluate views",
        is_main=context["is_main"],
    ):
        # Each sample has one owner; zeros on other ranks make the reduction exact.
        observations = torch.zeros(
            (2, len(samples)), device=device, dtype=torch.float64
        )
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            batch = make_batch(
                sample_indices=selected,
                view_indices=np.full(len(selected), view_index),
                samples=samples,
                views=views,
                donor_pools=donor_pools,
                protocol=config["protocol"],
                data_config=config["data"],
                device=device,
            )
            outputs = model(batch)
            measured = ranking_observations(
                scores=outputs["candidate_scores"],
                valid=batch["candidate_is_valid"],
                targets=batch["target_candidate_index"],
            )
            observations[0, selected] = measured["rank"].double()
            observations[1, selected] = measured["confidence"].double()
        combined = reduce_sum(value=observations).cpu().numpy()
        metrics = summarize_observations(
            ranks=combined[0], confidence=combined[1], config=metric_config
        )
        rows.append(
            {
                "view": views[view_index]["name"],
                "family": views[view_index]["family"],
                "sample_count": len(samples),
                **metrics,
            }
        )
    metric_names = [
        name for name in rows[0] if name not in ("view", "family", "sample_count")
    ]
    summary = {
        name: float(np.mean([row[name] for row in rows])) for name in metric_names
    }
    return {"per_view": rows, "overall": summary}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
