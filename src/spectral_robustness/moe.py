from __future__ import annotations

import torch
from spectral_robustness.fusion_helpers import (
    masked_gate_weights,
    masked_slot_mean,
    validate_slot_inputs,
    validate_top_k,
    weighted_slot_sum,
)
from spectral_robustness.load_balance import (
    compute_switch_top_k_load_balance_loss,
    compute_top_k_expert_selection_count,
)
from torch import nn


class MoEGatedFusionExpert(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate_projection = nn.Linear(
            in_features=hidden_size,
            out_features=1,
            bias=True,
        )

    def forward(
        self,
        slot_embeddings: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        slot_weights = masked_gate_weights(
            gate_projection=self.gate_projection,
            slot_embeddings=slot_embeddings,
            mask=mask,
        )
        expert_embedding = weighted_slot_sum(
            slot_weights=slot_weights,
            slot_embeddings=slot_embeddings,
        )
        output_dtype = slot_embeddings.dtype
        return {
            "expert_embedding": expert_embedding.to(dtype=output_dtype),
            "expert_slot_weights": slot_weights.to(dtype=output_dtype),
        }


class MoEFusion(nn.Module):
    def __init__(
        self,
        num_slots: int,
        hidden_size: int,
        dropout_probability: float,
        num_experts: int,
        top_k: int,
        router_hidden_size: int,
    ) -> None:
        super().__init__()
        validate_top_k(num_experts=num_experts, top_k=top_k)
        self.num_slots = num_slots
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Sequential(
            nn.LayerNorm(
                normalized_shape=hidden_size + num_slots,
                eps=1e-5,
                elementwise_affine=True,
                bias=True,
                device=None,
                dtype=None,
            ),
            nn.Linear(
                in_features=hidden_size + num_slots,
                out_features=router_hidden_size,
                bias=True,
            ),
            nn.GELU(approximate="none"),
            nn.Dropout(p=dropout_probability, inplace=False),
            nn.Linear(
                in_features=router_hidden_size,
                out_features=num_experts,
                bias=True,
            ),
        )
        self.experts = nn.ModuleList(
            [MoEGatedFusionExpert(hidden_size=hidden_size) for _ in range(num_experts)]
        )

    def forward(
        self,
        slot_embeddings: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        mask = validate_slot_inputs(
            slot_embeddings=slot_embeddings,
            modality_mask=modality_mask,
            num_slots=self.num_slots,
            hidden_size=self.hidden_size,
        )
        router_logits = self._compute_router_logits(
            slot_embeddings=slot_embeddings,
            mask=mask,
        )
        router_probabilities = torch.softmax(router_logits, dim=-1)
        router_weights, top_k_expert_indices = self._compute_top_k_router_weights(
            router_logits=router_logits,
        )
        expert_embeddings, expert_slot_weights = self._compute_expert_outputs(
            slot_embeddings=slot_embeddings,
            mask=mask,
            top_k_expert_indices=top_k_expert_indices,
        )
        raw_fused_embedding = torch.einsum(
            "be,beh->bh", router_weights, expert_embeddings
        )
        modality_fusion_weights = torch.einsum(
            "be,bes->bs", router_weights, expert_slot_weights
        )
        expert_selection_count = compute_top_k_expert_selection_count(
            top_k_expert_indices=top_k_expert_indices,
            num_experts=self.num_experts,
        )
        load_balance_loss = compute_switch_top_k_load_balance_loss(
            router_probabilities=router_probabilities,
            expert_selection_count=expert_selection_count,
            num_experts=self.num_experts,
        )
        return {
            "raw_fused_embedding": raw_fused_embedding,
            "modality_fusion_weights": modality_fusion_weights,
            "moe_router_probabilities": router_probabilities,
            "moe_router_weights": router_weights,
            "moe_top_k_expert_indices": top_k_expert_indices,
            "moe_expert_slot_weights": expert_slot_weights,
            "fusion_auxiliary_losses": {
                "moe_load_balance": load_balance_loss,
            },
        }

    def _compute_router_logits(
        self,
        slot_embeddings: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        slot_summary = masked_slot_mean(slot_embeddings=slot_embeddings, mask=mask)
        router_features = torch.cat(
            [slot_summary, mask.to(dtype=slot_embeddings.dtype)],
            dim=-1,
        )
        return self.router(router_features)

    def _compute_top_k_router_weights(
        self,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_k_logits, top_k_expert_indices = torch.topk(
            input=router_logits,
            k=self.top_k,
            dim=-1,
            largest=True,
            sorted=True,
        )
        top_k_weights = torch.softmax(top_k_logits, dim=-1)
        router_weights = top_k_weights.new_zeros(size=router_logits.shape)
        router_weights.scatter_(
            dim=1,
            index=top_k_expert_indices,
            src=top_k_weights,
        )
        return router_weights, top_k_expert_indices

    def _compute_expert_outputs(
        self,
        slot_embeddings: torch.Tensor,
        mask: torch.Tensor,
        top_k_expert_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(slot_embeddings.shape[0])
        expert_embeddings = slot_embeddings.new_zeros(
            (batch_size, self.num_experts, self.hidden_size)
        )
        expert_slot_weights = slot_embeddings.new_zeros(
            (batch_size, self.num_experts, self.num_slots)
        )
        for expert_index, expert in enumerate(self.experts):
            active_sample_mask = (top_k_expert_indices == expert_index).any(dim=1)
            expert_outputs = expert(
                slot_embeddings=slot_embeddings[active_sample_mask],
                mask=mask[active_sample_mask],
            )
            expert_embeddings[active_sample_mask, expert_index, :] = expert_outputs[
                "expert_embedding"
            ]
            expert_slot_weights[active_sample_mask, expert_index, :] = expert_outputs[
                "expert_slot_weights"
            ]
        return expert_embeddings, expert_slot_weights
