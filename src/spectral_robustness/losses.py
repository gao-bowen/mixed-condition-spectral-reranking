from __future__ import annotations

from typing import Any

import torch
from spectral_robustness.distributed import global_mean, reduce_sum
from spectral_robustness.load_balance import compute_top_k_expert_selection_count
from torch.nn import functional as functional


def probability_binary_loss(
    probability: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    with torch.autocast(device_type=probability.device.type, enabled=False):
        epsilon = torch.finfo(torch.float32).eps
        probability = probability.float().clamp(min=epsilon, max=1.0 - epsilon)
        return functional.binary_cross_entropy(
            input=probability, target=target.float(), reduction="none"
        )


def compute_losses(
    batch: dict[str, Any], outputs: dict[str, Any], weights: dict[str, float]
) -> dict[str, torch.Tensor]:
    valid = batch["candidate_is_valid"]
    targets = batch["target_candidate_index"]
    if not torch.all(valid.gather(1, targets[:, None])):
        raise ValueError("The correct candidate must be valid")
    scores = outputs["candidate_scores"].masked_fill(~valid, float("-inf"))
    ranking = functional.cross_entropy(input=scores, target=targets, reduction="none")
    losses = {"reranking": global_mean(values=ranking, mask=torch.ones_like(ranking))}
    for name in ("fingerprint", "functional_group"):
        values = functional.binary_cross_entropy_with_logits(
            input=outputs["structure_aux_logits"][name],
            target=batch["targets"][name],
            reduction="none",
        )
        losses[name] = global_mean(values=values, mask=torch.ones_like(values))
    probabilities = {
        "sample_conflict": outputs["conflict_scores"]["sample_conflict_probability"],
        "slot_conflict": outputs["conflict_scores"]["slot_conflict_probability"],
        "reliability": outputs["modality_reliability_scores"],
    }
    for name, probability in probabilities.items():
        values = probability_binary_loss(
            probability=probability, target=batch["targets"][name]
        )
        mask = (
            torch.ones_like(values)
            if name == "sample_conflict"
            else batch["modality_mask"]
        )
        losses[name] = global_mean(values=values, mask=mask)
    if "moe_router_probabilities" in outputs:
        probabilities = outputs["moe_router_probabilities"].float()
        expert_count = probabilities.shape[1]
        selections = compute_top_k_expert_selection_count(
            top_k_expert_indices=outputs["moe_top_k_expert_indices"],
            num_experts=expert_count,
        )
        global_selections = reduce_sum(value=selections)
        fractions = global_selections / global_selections.sum()
        per_sample = expert_count * (probabilities * fractions).sum(dim=1)
        losses["moe_load_balance"] = global_mean(
            values=per_sample, mask=torch.ones_like(per_sample)
        )
    else:
        losses["moe_load_balance"] = scores.new_zeros(())
    losses["total"] = sum(losses[name] * weights[name] for name in losses)
    return losses
