from __future__ import annotations

from copy import deepcopy

import torch
from spectral_robustness.configuration import load_config
from spectral_robustness.distributed import finish, initialize
from spectral_robustness.losses import compute_losses
from spectral_robustness.model import CandidateReranker
from torch.nn.parallel import DistributedDataParallel


def check_gradients(context: dict, fusion: str) -> None:
    config = load_config(
        overrides=[
            f"experiment={fusion}_mixed",
            "protocol.model.hidden_size=16",
            "protocol.model.dropout_probability=0",
        ]
    )
    torch.manual_seed(11)
    reference = CandidateReranker(
        model_config=config["protocol"]["model"],
        fusion_config=config["fusion"],
        slot_count=5,
    )
    distributed_model = DistributedDataParallel(deepcopy(reference))
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 1, 1],
            [1, 0, 1, 1, 0],
        ],
        dtype=torch.bool,
    )
    batch = {
        "slot_embeddings": torch.randn(5, 5, 16),
        "modality_mask": mask,
        "candidate_embeddings": torch.randn(5, 8, 16),
        "candidate_is_valid": torch.ones(5, 8, dtype=torch.bool),
        "target_candidate_index": torch.zeros(5, dtype=torch.long),
        "targets": {
            "fingerprint": torch.randint(0, 2, (5, 2048)).float(),
            "functional_group": torch.randint(0, 2, (5, 19)).float(),
            "sample_conflict": torch.tensor([1, 0, 0, 1, 0]).float(),
            "slot_conflict": torch.zeros(5, 5),
            "reliability": mask.float(),
        },
    }
    selected = slice(context["rank"], None, context["world_size"])
    local = {key: value[selected] for key, value in batch.items() if key != "targets"}
    local["targets"] = {key: value[selected] for key, value in batch["targets"].items()}
    local_losses = compute_losses(
        batch=local,
        outputs=distributed_model(local),
        weights=config["protocol"]["loss_weights"],
    )
    local_losses["total"].backward()
    reference_losses = compute_losses(
        batch=batch,
        outputs=reference(batch),
        weights=config["protocol"]["loss_weights"],
    )
    reference_losses["total"].backward()
    for key in local_losses:
        torch.testing.assert_close(
            local_losses[key], reference_losses[key], atol=1e-6, rtol=1e-5
        )
    for local_parameter, reference_parameter in zip(
        distributed_model.module.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(
            local_parameter.grad, reference_parameter.grad, atol=1e-6, rtol=1e-4
        )
    if context["is_main"]:
        print(f"{fusion}: distributed losses and gradients match the full batch")


def main() -> None:
    torch.set_num_threads(1)
    context = initialize(device_name="cpu")
    if context["world_size"] != 2:
        raise ValueError("Run this check with two torchrun processes")
    try:
        for fusion in ("concat", "moe"):
            check_gradients(context=context, fusion=fusion)
    finally:
        finish()


if __name__ == "__main__":
    main()
