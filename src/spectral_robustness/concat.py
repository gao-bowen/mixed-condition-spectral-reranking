from __future__ import annotations

import torch
from spectral_robustness.fusion_helpers import (
    apply_slot_mask,
    uniform_available_slot_weights,
    validate_slot_inputs,
    zero_moe_load_balance_loss,
)
from torch import nn


class NaiveConcatFusion(nn.Module):
    def __init__(
        self,
        num_slots: int,
        hidden_size: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.hidden_size = hidden_size
        self.concat_projection = nn.Sequential(
            nn.LayerNorm(
                normalized_shape=num_slots * hidden_size,
                eps=1e-5,
                elementwise_affine=True,
                bias=True,
                device=None,
                dtype=None,
            ),
            nn.Linear(
                in_features=num_slots * hidden_size,
                out_features=hidden_size,
                bias=True,
            ),
            nn.GELU(approximate="none"),
            nn.Dropout(p=dropout_probability, inplace=False),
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
        masked_embeddings = apply_slot_mask(slot_embeddings=slot_embeddings, mask=mask)
        raw_fused_embedding = self.concat_projection(
            masked_embeddings.flatten(start_dim=1, end_dim=2)
        )
        modality_fusion_weights = uniform_available_slot_weights(
            mask=mask,
            dtype=slot_embeddings.dtype,
        )
        return {
            "raw_fused_embedding": raw_fused_embedding,
            "modality_fusion_weights": modality_fusion_weights,
            "fusion_auxiliary_losses": {
                "moe_load_balance": zero_moe_load_balance_loss(
                    reference_tensor=raw_fused_embedding
                )
            },
        }
