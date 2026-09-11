from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from spectral_robustness.configuration import load_config
from spectral_robustness.conflicts import build_donor_pools
from spectral_robustness.losses import compute_losses
from spectral_robustness.metrics import (
    paired_bootstrap,
    ranking_observations,
    summarize_observations,
)
from spectral_robustness.synthetic import (
    SyntheticExampleModel,
    generate_samples,
    make_batch,
)
from spectral_robustness.views import build_views


@pytest.mark.parametrize(
    "experiment", ["concat_clean", "concat_mixed", "moe_clean", "moe_mixed"]
)
def test_four_models_finite_gradients_and_padding(experiment: str) -> None:
    torch.set_num_threads(1)
    config = load_config(overrides=[f"experiment={experiment}", "data.train_samples=4"])
    views = build_views(protocol=config["protocol"])
    samples = generate_samples(
        config=config["data"], protocol=config["protocol"], split="train"
    )
    pools = build_donor_pools(samples=samples, top_k=8, seed=1)
    indices = np.arange(4)
    batch = make_batch(
        sample_indices=indices,
        view_indices=np.asarray([0, 1, 9, 13]),
        samples=samples,
        views=views,
        donor_pools=pools,
        protocol=config["protocol"],
        data_config=config["data"],
        device=torch.device("cpu"),
    )
    assert list(batch["spectral_features"]) == config["protocol"]["slot_names"]
    expected_sizes = {
        "ir": 68,
        "h_nmr": 10004,
        "c_nmr": 10004,
        "msms_pos": 68,
        "msms_neg": 68,
    }
    for slot, feature_size in expected_sizes.items():
        assert batch["spectral_features"][slot].shape == (4, feature_size)
    for slot in ("h_nmr", "c_nmr"):
        np.testing.assert_array_equal(
            batch["spectral_features"][slot][0, :10000].numpy(),
            samples[0]["spectra"][slot]["dense"],
        )
    model = SyntheticExampleModel(config=config).eval()
    outputs = model(batch)
    losses = compute_losses(
        batch=batch, outputs=outputs, weights=config["protocol"]["loss_weights"]
    )
    losses["total"].backward()
    assert all(torch.isfinite(loss) for loss in losses.values())
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert sum(parameter.grad.abs().sum() for parameter in model.parameters()) > 0
    changed = dict(outputs)
    changed["candidate_scores"] = (
        outputs["candidate_scores"]
        .detach()
        .masked_fill(~batch["candidate_is_valid"], 1e9)
    )
    repeated = compute_losses(
        batch=batch, outputs=changed, weights=config["protocol"]["loss_weights"]
    )
    torch.testing.assert_close(losses["reranking"], repeated["reranking"])
    if config["fusion"]["name"] == "moe":
        weights = outputs["moe_router_weights"]
        assert torch.all((weights > 0).sum(dim=1) == 2)
        channel_weights = outputs["modality_fusion_weights"]
        assert torch.all(channel_weights[~batch["modality_mask"]] == 0)
        torch.testing.assert_close(channel_weights.sum(dim=1), torch.ones(4))


def test_exact_ties_padding_and_calibration(config: dict) -> None:
    scores = torch.tensor([[2.0, 2.0, 99.0], [3.0, 4.0, 2.0]])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    targets = torch.tensor([0, 0])
    measured = ranking_observations(scores=scores, valid=valid, targets=targets)
    torch.testing.assert_close(measured["rank"], torch.tensor([1, 2]))
    result = summarize_observations(
        ranks=np.asarray([1, 2]),
        confidence=np.asarray([1.0, 0.0]),
        config=config["protocol"]["evaluation"],
    )
    assert result["mrr"] == 0.75
    assert result["recall_at_1"] == 0.5
    assert result["expected_calibration_error"] == 0


def test_bootstrap_preserves_pairing() -> None:
    rng = np.random.default_rng(4)
    first = rng.uniform(0.1, 0.5, size=(20, 30))
    contributions = np.stack([first, first + 0.25])
    result = paired_bootstrap(contributions=contributions, resamples=100, seed=7)
    np.testing.assert_allclose(
        result["resamples"][:, 1] - result["resamples"][:, 0], 0.25
    )
