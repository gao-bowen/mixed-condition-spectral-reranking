from __future__ import annotations

from typing import Any

import torch
from spectral_robustness.components import (
    ProjectionHead,
    ReliabilityAndConflictHeads,
    scale_dot_product_scores,
)
from spectral_robustness.concat import NaiveConcatFusion
from spectral_robustness.moe import MoEFusion
from torch import nn


class CandidateReranker(nn.Module):
    def __init__(
        self,
        model_config: dict[str, Any],
        fusion_config: dict[str, Any],
        slot_count: int,
    ) -> None:
        super().__init__()
        hidden = model_config["hidden_size"]
        dropout = model_config["dropout_probability"]
        if fusion_config["name"] == "concat":
            self.fusion = NaiveConcatFusion(
                num_slots=slot_count, hidden_size=hidden, dropout_probability=dropout
            )
        elif fusion_config["name"] == "moe":
            self.fusion = MoEFusion(
                num_slots=slot_count,
                hidden_size=hidden,
                dropout_probability=dropout,
                num_experts=fusion_config["num_experts"],
                top_k=fusion_config["top_k"],
                router_hidden_size=fusion_config["router_hidden_size"],
            )
        else:
            raise ValueError("Fusion must be concat or moe")
        self.output_norm = nn.LayerNorm(hidden, eps=model_config["output_norm_epsilon"])
        self.query_projection = ProjectionHead(
            input_size=hidden, output_size=hidden, dropout_probability=dropout
        )
        self.evidence_heads = ReliabilityAndConflictHeads(hidden_size=hidden)
        self.fingerprint_head = nn.Linear(
            hidden, model_config["fingerprint_size"], bias=True
        )
        self.functional_group_head = nn.Linear(
            hidden, model_config["functional_group_size"], bias=True
        )
        self.score_temperature = model_config["score_temperature"]

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        embeddings = batch["slot_embeddings"]
        mask = batch["modality_mask"]
        if not torch.all(mask.any(dim=1)):
            raise ValueError("Each query must have at least one available channel")
        outputs = self.fusion(slot_embeddings=embeddings, modality_mask=mask)
        fused = self.output_norm(outputs.pop("raw_fused_embedding"))
        query = self.query_projection(fused)
        outputs["candidate_scores"] = scale_dot_product_scores(
            query_embeddings=query,
            candidate_embeddings=batch["candidate_embeddings"],
            score_temperature=self.score_temperature,
        )
        outputs["structure_aux_logits"] = {
            "fingerprint": self.fingerprint_head(fused),
            "functional_group": self.functional_group_head(fused),
        }
        outputs.update(
            self.evidence_heads(
                slot_embeddings=embeddings, fused_embedding=fused, modality_mask=mask
            )
        )
        return outputs
