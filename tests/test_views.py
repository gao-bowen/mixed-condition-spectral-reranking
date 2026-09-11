from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from spectral_robustness.conflicts import build_donor_pools, select_donor
from spectral_robustness.perturbations import (
    broaden_1d,
    perturb_msms_array,
    perturb_nmr,
)
from spectral_robustness.randomness import stable_numpy_rng
from spectral_robustness.sampling import sample_training_batch
from spectral_robustness.synthetic import generate_samples
from spectral_robustness.views import apply_view, build_views


def test_thirty_views_and_paired_sources(config: dict) -> None:
    protocol = config["protocol"]
    views = build_views(protocol=protocol)
    samples = generate_samples(config=config["data"], protocol=protocol, split="train")
    original = deepcopy(samples)
    pools = build_donor_pools(
        samples=samples, top_k=protocol["conflict"]["top_k"], seed=protocol["seed"]
    )
    assert len(views) == 30
    for view in views:
        first = apply_view(
            sample_index=0,
            samples=samples,
            view=view,
            protocol=protocol,
            donor_pools=pools,
        )
        second = apply_view(
            sample_index=0,
            samples=samples,
            view=view,
            protocol=protocol,
            donor_pools=pools,
        )
        np.testing.assert_array_equal(first["modality_mask"], second["modality_mask"])
        assert first["modality_mask"].any()
        expected_conflict = int(view["family"] == "conflict")
        expected_noise = int(view["family"] == "noisy")
        assert first["slot_is_conflict"].sum() == expected_conflict
        assert first["slot_is_noisy"].sum() == expected_noise
        for slot_index, slot in enumerate(protocol["slot_names"]):
            for field, values in first["spectra"][slot].items():
                np.testing.assert_array_equal(values, second["spectra"][slot][field])
                if slot != view["slot"]:
                    np.testing.assert_array_equal(
                        values, samples[0]["spectra"][slot][field]
                    )
            if first["slot_is_conflict"][slot_index]:
                assert (
                    first["source_molecule_ids"][slot_index]
                    != samples[0]["molecule_id"]
                )
        np.testing.assert_array_equal(
            first["slot_is_reliable"],
            first["modality_mask"]
            & ~first["slot_is_noisy"]
            & ~first["slot_is_conflict"],
        )
    for before, after in zip(original, samples, strict=True):
        for slot in protocol["slot_names"]:
            for field, values in before["spectra"][slot].items():
                np.testing.assert_array_equal(values, after["spectra"][slot][field])


def test_empty_dropout_masks_are_resampled(config: dict) -> None:
    protocol = deepcopy(config["protocol"])
    protocol["dropout_probability"] = 0.99
    samples = generate_samples(config=config["data"], protocol=protocol, split="train")
    view = next(
        view
        for view in build_views(protocol=protocol)
        if view["name"] == "random_dropout"
    )
    result = apply_view(
        sample_index=0, samples=samples, view=view, protocol=protocol, donor_pools=[]
    )
    assert result["modality_mask"].any()


def test_msms_retains_strongest_peak(config: dict) -> None:
    level = deepcopy(config["protocol"]["noise_levels"]["high"]["msms"])
    level.update(
        mz_jitter_ppm_std=0.0,
        intensity_lognormal_sigma=0.0,
        peak_dropout_probability=1.0,
    )
    values = np.asarray([[200.0, 0.2], [100.0, 0.9]], dtype=np.float32)
    result = perturb_msms_array(
        values=values, level_config=level, seed_payload={"seed": 1}
    )
    np.testing.assert_array_equal(result, [[100.0, np.float32(0.9)]])


def test_nmr_peak_shift_and_annotation_alignment(config: dict) -> None:
    level = deepcopy(config["protocol"]["noise_levels"]["high"]["nmr"])
    payload = {
        "dense": np.ones(7, dtype=np.float32),
        "peaks": np.column_stack([np.linspace(1, 9, 100), np.arange(100)]).astype(
            np.float32
        ),
        "peak_categories": np.arange(100),
    }
    seed = {"seed": 9}
    result = perturb_nmr(
        payload=payload, level_config=level, ppm_span=12.0, seed_payload=seed
    )
    expected_shift = stable_numpy_rng(
        payload={**seed, "component": "nmr_state"}
    ).normal(0, level["ppm_shift_std"])
    retained = result["peak_categories"]
    np.testing.assert_allclose(
        result["peaks"][:, 0], payload["peaks"][retained, 0] + expected_shift, atol=1e-6
    )
    np.testing.assert_array_equal(result["peaks"][:, 1], retained)
    assert len(result["dense"]) == len(payload["dense"])
    assert len(broaden_1d(values=np.ones(3, dtype=np.float32), sigma_bins=4.0)) == 3


def test_conflict_unavailable_type_uses_order(config: dict) -> None:
    settings = deepcopy(config["protocol"]["conflict"])
    settings["source_weights"] = {
        name: float(name == "same_formula") for name in settings["source_order"]
    }
    pools = {name: [] for name in settings["source_order"]}
    pools["same_scaffold"] = [2]
    pools["random"] = [3]
    assert select_donor(pools=pools, config=settings, seed_payload={"seed": 3}) == {
        "sample_index": 2,
        "source_type": "same_scaffold",
    }
    pools["same_scaffold"] = []
    pools["random"] = []
    with pytest.raises(ValueError, match="No conflict"):
        select_donor(pools=pools, config=settings, seed_payload={"seed": 3})


def test_donors_exclude_other_splits_and_self(config: dict) -> None:
    samples = generate_samples(
        config=config["data"], protocol=config["protocol"], split="train"
    )
    samples += generate_samples(
        config=config["data"], protocol=config["protocol"], split="test"
    )
    pools = build_donor_pools(samples=samples, top_k=8, seed=1)
    for query, sources in zip(samples, pools, strict=True):
        for indices in sources.values():
            for index in indices:
                assert samples[index]["split"] == query["split"]
                assert samples[index]["molecule_id"] != query["molecule_id"]


@pytest.mark.parametrize("stage", [0, 6])
def test_sampling_probabilities_and_rank_partition(config: dict, stage: int) -> None:
    views = build_views(protocol=config["protocol"])
    arguments = dict(
        sample_count=100,
        views=views,
        protocol=config["protocol"],
        strategy="mixed",
        epoch_index=stage,
        step_index=0,
        warmup_epochs=6,
        global_batch_size=40000,
    )
    global_batch = sample_training_batch(**arguments, rank=0, world_size=1)
    parts = [
        sample_training_batch(**arguments, rank=rank, world_size=2) for rank in range(2)
    ]
    for field in global_batch:
        np.testing.assert_array_equal(
            global_batch[field], np.concatenate([part[field] for part in parts])
        )
    weights = config["protocol"]["sampling"]["warmup" if stage == 0 else "mixed"]
    selected = [views[index]["bucket"] for index in global_batch["view_indices"]]
    for name, weight in weights.items():
        assert (
            abs(selected.count(name) / len(selected) - weight / sum(weights.values()))
            < 0.01
        )
    arguments["strategy"] = "clean"
    clean = sample_training_batch(**arguments, rank=0, world_size=1)
    assert all(views[index]["family"] == "clean" for index in clean["view_indices"])
