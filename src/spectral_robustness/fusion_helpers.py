from __future__ import annotations

import torch
from torch import nn


def validate_slot_inputs(
    slot_embeddings: torch.Tensor,
    modality_mask: torch.Tensor,
    num_slots: int,
    hidden_size: int,
) -> torch.Tensor:
    if slot_embeddings.ndim != 3:
        raise ValueError("slot_embeddings must have shape [batch, slots, hidden]")
    if slot_embeddings.shape[1] != num_slots:
        raise ValueError("slot_embeddings slot dimension must match num_slots")
    if slot_embeddings.shape[2] != hidden_size:
        raise ValueError("slot_embeddings hidden dimension must match hidden_size")
    if modality_mask.shape != slot_embeddings.shape[:2]:
        raise ValueError("modality_mask must have shape [batch, slots]")
    return modality_mask.to(dtype=torch.bool, device=slot_embeddings.device)


def apply_slot_mask(
    slot_embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    numeric_mask = mask.unsqueeze(dim=-1).to(dtype=slot_embeddings.dtype)
    return slot_embeddings * numeric_mask


def masked_slot_mean(
    slot_embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    masked_embeddings = apply_slot_mask(slot_embeddings=slot_embeddings, mask=mask)
    mask_counts = (
        mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=slot_embeddings.dtype)
    )
    return masked_embeddings.sum(dim=1) / mask_counts


def uniform_available_slot_weights(
    mask: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    mask_counts = mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=dtype)
    return mask.to(dtype=dtype) / mask_counts


def mask_aware_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    masked_logits = logits.masked_fill(mask.logical_not(), float("-inf"))
    weights = torch.softmax(masked_logits, dim=-1)
    return torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)


def masked_gate_weights(
    gate_projection: nn.Module,
    slot_embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    gate_logits = gate_projection(slot_embeddings).squeeze(dim=-1)
    return mask_aware_softmax(logits=gate_logits, mask=mask)


def weighted_slot_sum(
    slot_weights: torch.Tensor,
    slot_embeddings: torch.Tensor,
) -> torch.Tensor:
    return torch.einsum("bs,bsh->bh", slot_weights, slot_embeddings)


def zero_moe_load_balance_loss(reference_tensor: torch.Tensor) -> torch.Tensor:
    return reference_tensor.new_zeros(())


def validate_top_k(num_experts: int, top_k: int) -> None:
    if num_experts < 1:
        raise ValueError("num_experts must be positive")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if top_k > num_experts:
        raise ValueError("top_k must be less than or equal to num_experts")
