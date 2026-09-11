from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from spectral_robustness.perturbations import perturb_nmr, shift_array_zero_fill_1d


@pytest.mark.parametrize("slot", ["h_nmr", "c_nmr"])
def test_nmr_dense_and_peak_displacements_agree(
    config: dict, slot: str, nmr_payload: dict
) -> None:
    protocol = config["protocol"]
    level = deepcopy(protocol["noise_levels"]["high"]["nmr"])
    level.update(
        gaussian_broadening_sigma_bins=0.0,
        intensity_scale_low=1.0,
        intensity_scale_high=1.0,
        peak_dropout_probability=0.0,
    )
    original = deepcopy(nmr_payload)
    result = perturb_nmr(
        payload=nmr_payload,
        level_config=level,
        ppm_span=protocol["ppm_spans"][slot],
        seed_payload={"seed": 9},
    )
    assert len(result["dense"]) == 10000
    bin_width = protocol["ppm_spans"][slot] / len(result["dense"])
    dense_shift = int(result["dense"].argmax() - original["dense"].argmax())
    peak_shift = float(result["peaks"][0, 0] - original["peaks"][0, 0])
    assert dense_shift != 0
    assert abs(dense_shift * bin_width - peak_shift) <= bin_width / 2 + 2e-5
    assert np.count_nonzero(result["dense"]) == 1
    for field, values in original.items():
        np.testing.assert_array_equal(nmr_payload[field], values)
    np.testing.assert_array_equal(
        result["peak_categories"], original["peak_categories"]
    )


@pytest.mark.parametrize("slot", ["h_nmr", "c_nmr"])
@pytest.mark.parametrize(
    "severity,sigma_bins", [("low", 1), ("medium", 2), ("high", 4)]
)
def test_nmr_broadening_matches_physical_scale(
    config: dict, slot: str, severity: str, sigma_bins: int, nmr_payload: dict
) -> None:
    protocol = config["protocol"]
    level = deepcopy(protocol["noise_levels"][severity]["nmr"])
    level.update(
        ppm_shift_std=0.0,
        intensity_scale_low=1.0,
        intensity_scale_high=1.0,
        peak_dropout_probability=0.0,
    )
    result = perturb_nmr(
        payload=nmr_payload,
        level_config=level,
        ppm_span=protocol["ppm_spans"][slot],
        seed_payload={"seed": 9},
    )
    assert len(result["dense"]) == 10000
    bin_width = protocol["ppm_spans"][slot] / 10000
    coordinates = np.arange(len(result["dense"]), dtype=float) * bin_width
    weights = result["dense"].astype(float)
    weights /= weights.sum()
    center = np.sum(coordinates * weights)
    variance = np.sum((coordinates - center) ** 2 * weights)
    observed_sigma = float(np.sqrt(variance))
    assert observed_sigma == pytest.approx(sigma_bins * bin_width, rel=0.02)
    np.testing.assert_array_equal(result["peaks"], nmr_payload["peaks"])


@pytest.mark.parametrize("shift_bins", [-2, 2])
def test_nmr_boundary_shifts_do_not_wrap(config: dict, shift_bins: int) -> None:
    values = np.zeros(config["protocol"]["nmr_spectrum_bins"], dtype=np.float32)
    edge = 0 if shift_bins < 0 else len(values) - 1
    values[edge] = 1.0
    shifted = shift_array_zero_fill_1d(values=values, shift_bins=shift_bins)
    assert shifted.shape == values.shape
    assert np.count_nonzero(shifted) == 0
    assert values[edge] == 1.0
