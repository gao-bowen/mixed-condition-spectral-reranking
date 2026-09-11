from __future__ import annotations

import math

import torch
from torch import nn


class ProjectionHead(nn.Module):
    def __init__(
        self, input_size: int, output_size: int, dropout_probability: float
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(
                normalized_shape=input_size,
                eps=1e-5,
                elementwise_affine=True,
                bias=True,
                device=None,
                dtype=None,
            ),
            nn.Linear(
                in_features=input_size,
                out_features=output_size,
                bias=True,
            ),
            nn.GELU(approximate="none"),
            nn.Dropout(p=dropout_probability, inplace=False),
            nn.Linear(
                in_features=output_size,
                out_features=output_size,
                bias=True,
            ),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


def scale_dot_product_scores(
    query_embeddings: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    score_temperature: float,
) -> torch.Tensor:
    scaled_query = query_embeddings / math.sqrt(query_embeddings.shape[-1])
    raw_scores = torch.einsum("bh,bkh->bk", scaled_query, candidate_embeddings)
    return raw_scores * score_temperature


class ReliabilityAndConflictHeads(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.reliability_head = nn.Linear(
            in_features=hidden_size,
            out_features=1,
            bias=True,
        )
        self.slot_conflict_head = nn.Linear(
            in_features=hidden_size,
            out_features=1,
            bias=True,
        )
        self.sample_conflict_head = nn.Linear(
            in_features=hidden_size,
            out_features=1,
            bias=True,
        )

    def forward(
        self,
        slot_embeddings: torch.Tensor,
        fused_embedding: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mask = modality_mask.to(dtype=torch.bool, device=slot_embeddings.device)
        reliability_scores = torch.sigmoid(
            self.reliability_head(slot_embeddings).squeeze(dim=-1)
        )
        slot_conflict_probability = torch.sigmoid(
            self.slot_conflict_head(slot_embeddings).squeeze(dim=-1)
        )
        reliability_scores = reliability_scores * mask.to(
            dtype=reliability_scores.dtype
        )
        slot_conflict_probability = slot_conflict_probability * mask.to(
            dtype=slot_conflict_probability.dtype
        )
        sample_conflict_probability = torch.sigmoid(
            self.sample_conflict_head(fused_embedding).squeeze(dim=-1)
        )
        return {
            "modality_reliability_scores": reliability_scores,
            "conflict_scores": {
                "sample_conflict_probability": sample_conflict_probability,
                "slot_conflict_probability": slot_conflict_probability,
            },
        }
