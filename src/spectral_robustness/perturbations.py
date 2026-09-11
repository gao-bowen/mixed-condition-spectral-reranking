from __future__ import annotations

from typing import Any

import numpy as np
from spectral_robustness.randomness import stable_numpy_rng


def shift_array_zero_fill_1d(values: np.ndarray, shift_bins: int) -> np.ndarray:
    shifted = np.zeros_like(values)
    if values.size == 0 or shift_bins == 0:
        if shift_bins == 0:
            shifted[...] = values
        return shifted
    if abs(shift_bins) >= int(values.shape[0]):
        return shifted
    if shift_bins > 0:
        shifted[shift_bins:] = values[:-shift_bins]
    else:
        shifted[:shift_bins] = values[-shift_bins:]
    return shifted


def gaussian_kernel_1d(sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0.0:
        return np.asarray([1.0], dtype=np.float32)
    radius = max(1, int(np.ceil(3.0 * sigma_bins)))
    positions = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (positions / float(sigma_bins)) ** 2)
    return (kernel / kernel.sum()).astype(np.float32)


def broaden_1d(values: np.ndarray, sigma_bins: float) -> np.ndarray:
    if values.size == 0:
        return values
    kernel = gaussian_kernel_1d(sigma_bins=sigma_bins)
    if kernel.size == 1:
        return values
    radius = kernel.size // 2
    padded = np.pad(values, (radius, radius), mode="constant", constant_values=0)
    return np.convolve(padded, kernel, mode="valid").astype(values.dtype, copy=False)


def perturb_nmr(
    payload: dict[str, np.ndarray],
    level_config: dict[str, Any],
    ppm_span: float,
    seed_payload: dict[str, Any],
) -> dict[str, np.ndarray]:
    state_rng = stable_numpy_rng(payload={**seed_payload, "component": "nmr_state"})
    ppm_shift = float(state_rng.normal(0.0, float(level_config["ppm_shift_std"])))
    dense = payload["dense"]
    shift_bins = int(round(ppm_shift / ppm_span * dense.shape[0]))
    shifted = shift_array_zero_fill_1d(values=dense, shift_bins=shift_bins)
    broadened = broaden_1d(
        values=shifted.astype(np.float32, copy=False),
        sigma_bins=float(level_config["gaussian_broadening_sigma_bins"]),
    )
    dense_rng = stable_numpy_rng(payload={**seed_payload, "component": "nmr_dense"})
    scale = dense_rng.uniform(
        float(level_config["intensity_scale_low"]),
        float(level_config["intensity_scale_high"]),
    )
    dense_keep = (
        dense_rng.random(broadened.shape) >= level_config["peak_dropout_probability"]
    )
    peaks = payload["peaks"].astype(np.float32, copy=True)
    peak_rng = stable_numpy_rng(payload={**seed_payload, "component": "nmr_peaks"})
    peak_keep = (
        peak_rng.random(peaks.shape[0]) >= level_config["peak_dropout_probability"]
    )
    peaks[:, 0] += ppm_shift
    return {
        "dense": np.where(dense_keep, broadened * scale, 0.0).astype(
            dense.dtype, copy=False
        ),
        "peaks": peaks[peak_keep].astype(payload["peaks"].dtype, copy=False),
        "peak_categories": payload["peak_categories"][peak_keep].copy(),
    }


def perturb_ir_array(
    values: np.ndarray,
    level_config: dict[str, Any],
    seed_payload: dict[str, Any],
) -> np.ndarray:
    rng = stable_numpy_rng(payload={**seed_payload, "component": "ir"})
    values_float = values.astype(np.float32, copy=True)
    scale = rng.uniform(
        float(level_config["intensity_scale_low"]),
        float(level_config["intensity_scale_high"]),
    )
    baseline_amplitude = float(level_config["baseline_amplitude"])
    baseline_direction = rng.uniform(-1.0, 1.0)
    baseline = np.linspace(
        -baseline_amplitude,
        baseline_amplitude,
        values_float.size,
        dtype=np.float32,
    ).reshape(values_float.shape)
    noise = rng.normal(
        0.0,
        float(level_config["gaussian_std"]),
        size=values_float.shape,
    ).astype(np.float32)
    keep_mask = rng.random(values_float.shape) >= float(
        level_config["dropout_probability"]
    )
    perturbed = (
        (values_float * float(scale)) + (baseline * float(baseline_direction)) + noise
    )
    perturbed = np.where(keep_mask, perturbed, 0.0)
    return perturbed.astype(values.dtype, copy=False)


def perturb_msms_array(
    values: np.ndarray,
    level_config: dict[str, Any],
    seed_payload: dict[str, Any],
) -> np.ndarray:
    rng = stable_numpy_rng(payload={**seed_payload, "component": "msms"})
    values_float = values.astype(np.float32, copy=True)
    if values_float.shape[0] == 0:
        return values_float.astype(values.dtype, copy=False)
    mz_jitter = rng.normal(
        0.0,
        float(level_config["mz_jitter_ppm_std"]) * 1e-6,
        size=int(values_float.shape[0]),
    ).astype(np.float32)
    intensity_scale = rng.lognormal(
        mean=0.0,
        sigma=float(level_config["intensity_lognormal_sigma"]),
        size=int(values_float.shape[0]),
    ).astype(np.float32)
    values_float[:, 0] = values_float[:, 0] * (1.0 + mz_jitter)
    values_float[:, 1] = values_float[:, 1] * intensity_scale
    keep_mask = rng.random(int(values_float.shape[0])) >= float(
        level_config["peak_dropout_probability"]
    )
    keep_mask = keep_mask & (
        values_float[:, 1] >= float(level_config["low_intensity_removal_threshold"])
    )
    if not bool(np.any(keep_mask)):
        keep_index = int(np.argmax(values_float[:, 1]))
        keep_mask[keep_index] = True
    filtered = values_float[keep_mask]
    sort_indices = np.argsort(filtered[:, 0], kind="stable")
    return filtered[sort_indices].astype(values.dtype, copy=False)
