from __future__ import annotations

import torch


def compute_top_k_expert_selection_count(
    top_k_expert_indices: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    return torch.bincount(
        top_k_expert_indices.reshape(-1),
        minlength=num_experts,
    ).to(dtype=torch.float32)


def compute_expert_selection_fraction(
    expert_selection_count: torch.Tensor,
) -> torch.Tensor:
    return expert_selection_count / expert_selection_count.sum()


def compute_switch_top_k_load_balance_loss(
    router_probabilities: torch.Tensor,
    expert_selection_count: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    with torch.autocast(device_type=router_probabilities.device.type, enabled=False):
        mean_router_probability = router_probabilities.to(dtype=torch.float32).mean(
            dim=0
        )
        expert_selection_fraction = compute_expert_selection_fraction(
            expert_selection_count=expert_selection_count.to(dtype=torch.float32),
        )
        return compute_switch_load_balance_loss_from_statistics(
            mean_router_probability=mean_router_probability,
            expert_selection_fraction=expert_selection_fraction,
            num_experts=num_experts,
        )


def compute_switch_load_balance_loss_from_statistics(
    mean_router_probability: torch.Tensor,
    expert_selection_fraction: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    return float(num_experts) * torch.dot(
        expert_selection_fraction.detach(),
        mean_router_probability,
    )
