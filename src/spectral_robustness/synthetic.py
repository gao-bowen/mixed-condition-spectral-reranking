from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from spectral_robustness.model import CandidateReranker
from spectral_robustness.randomness import stable_numpy_rng
from spectral_robustness.synthetic_helpers import (
    PEAK_STATISTIC_COUNT,
    spectrum_bin_count,
)
from spectral_robustness.views import apply_view


def generate_samples(
    config: dict[str, Any], protocol: dict[str, Any], split: str
) -> list[dict[str, Any]]:
    if config["name"] != "synthetic":
        raise ValueError("The example data source must be synthetic")
    count = config[f"{split}_samples"]
    if (
        count < 2
        or config["candidate_count"] < 2
        or config["spectrum_bins"] < 2
        or protocol["nmr_spectrum_bins"] < 2
        or config["peak_count"] < 1
    ):
        raise ValueError(
            "Synthetic data requires positive dimensions and at least two samples and candidates"
        )
    rng = stable_numpy_rng(payload={"seed": config["seed"], "split": split})
    basis_rng = stable_numpy_rng(
        payload={"seed": config["seed"], "role": "shared_basis"}
    )
    latent_size = config["latent_size"]
    slots = protocol["slot_names"]
    basis = {}
    for slot in slots:
        bin_count = spectrum_bin_count(slot=slot, data_config=config, protocol=protocol)
        basis[slot] = basis_rng.normal(size=(latent_size, bin_count))
    fingerprint_basis = basis_rng.normal(
        size=(latent_size, protocol["model"]["fingerprint_size"])
    )
    group_basis = basis_rng.normal(
        size=(latent_size, protocol["model"]["functional_group_size"])
    )
    samples = []
    for index in range(count):
        latent = rng.normal(size=latent_size).astype(np.float32)
        fingerprint = (latent @ fingerprint_basis > 0).astype(np.float32)
        groups = (latent @ group_basis > 0).astype(np.float32)
        spectra = {}
        for slot in slots:
            values = latent @ basis[slot]
            values = np.exp(values - values.max()).astype(np.float32)
            if slot.startswith("msms_"):
                coordinate = np.sort(
                    rng.uniform(20.0, config["msms_max_mz"], config["peak_count"])
                )
                intensity = np.interp(
                    coordinate / config["msms_max_mz"],
                    np.linspace(0, 1, len(values)),
                    values,
                )
                intensity = intensity / intensity.max()
                spectra[slot] = {
                    "peaks": np.column_stack([coordinate, intensity]).astype(np.float32)
                }
            elif slot == "ir":
                spectra[slot] = {"dense": values}
            else:
                coordinate = np.sort(
                    rng.uniform(0, protocol["ppm_spans"][slot], config["peak_count"])
                )
                intensity = np.interp(
                    coordinate / protocol["ppm_spans"][slot],
                    np.linspace(0, 1, len(values)),
                    values,
                )
                spectra[slot] = {
                    "dense": values,
                    "peaks": np.column_stack([coordinate, intensity]).astype(
                        np.float32
                    ),
                    "peak_categories": rng.integers(0, 4, size=config["peak_count"]),
                }
        candidates = rng.normal(size=(config["candidate_count"], latent_size)).astype(
            np.float32
        )
        target = int(rng.integers(config["candidate_count"]))
        candidates[target] = latent
        valid = np.ones(config["candidate_count"], dtype=bool)
        if index % 3 == 0:
            valid[(target + 1) % config["candidate_count"]] = False
        samples.append(
            {
                "sample_id": f"{split}_{index}",
                "molecule_id": f"{split}_{index}",
                "split": split,
                "formula": f"formula_group_{index // 2}",
                "scaffold": f"scaffold_group_{index // 4}",
                "fingerprint": fingerprint,
                "functional_groups": groups,
                "spectra": spectra,
                "candidate_vectors": candidates,
                "candidate_is_valid": valid,
                "target_candidate_index": target,
            }
        )
    return samples


def spectrum_features(
    payload: dict[str, np.ndarray],
    slot: str,
    data_config: dict[str, Any],
    protocol: dict[str, Any],
) -> np.ndarray:
    statistics = np.zeros(PEAK_STATISTIC_COUNT, dtype=np.float32)
    if slot == "ir":
        dense = payload["dense"]
    else:
        peaks = payload["peaks"]
        scale = (
            data_config["msms_max_mz"]
            if slot.startswith("msms_")
            else protocol["ppm_spans"][slot]
        )
        if len(peaks):
            statistics[:] = [
                peaks[:, 0].mean() / scale,
                peaks[:, 0].std() / scale,
                peaks[:, 1].mean(),
                peaks[:, 1].max(),
            ]
        if slot.startswith("msms_"):
            bin_count = spectrum_bin_count(
                slot=slot, data_config=data_config, protocol=protocol
            )
            dense = np.histogram(
                peaks[:, 0],
                bins=bin_count,
                range=(0, scale),
                weights=peaks[:, 1],
            )[0]
        else:
            dense = payload["dense"]
    return np.concatenate([dense, statistics]).astype(np.float32)


def make_batch(
    sample_indices: np.ndarray,
    view_indices: np.ndarray,
    samples: list[dict[str, Any]],
    views: list[dict[str, Any]],
    donor_pools: list[dict[str, list[int]]],
    protocol: dict[str, Any],
    data_config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    selected = [samples[int(index)] for index in sample_indices]
    transformed = [
        apply_view(
            sample_index=int(index),
            samples=samples,
            view=views[int(view_index)],
            protocol=protocol,
            donor_pools=donor_pools,
        )
        for index, view_index in zip(sample_indices, view_indices, strict=True)
    ]

    def tensor(values: list[Any] | np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

    features = {}
    for slot in protocol["slot_names"]:
        slot_features = [
            spectrum_features(
                payload=sample["spectra"][slot],
                slot=slot,
                data_config=data_config,
                protocol=protocol,
            )
            for sample in transformed
        ]
        features[slot] = tensor(values=slot_features, dtype=torch.float32)

    return {
        "sample_ids": [sample["sample_id"] for sample in selected],
        "spectral_features": features,
        "modality_mask": tensor(
            values=[sample["modality_mask"] for sample in transformed], dtype=torch.bool
        ),
        "candidate_vectors": tensor(
            values=[sample["candidate_vectors"] for sample in selected],
            dtype=torch.float32,
        ),
        "candidate_is_valid": tensor(
            values=[sample["candidate_is_valid"] for sample in selected],
            dtype=torch.bool,
        ),
        "target_candidate_index": tensor(
            values=[sample["target_candidate_index"] for sample in selected],
            dtype=torch.long,
        ),
        "targets": {
            "fingerprint": tensor(
                values=[sample["fingerprint"] for sample in selected],
                dtype=torch.float32,
            ),
            "functional_group": tensor(
                values=[sample["functional_groups"] for sample in selected],
                dtype=torch.float32,
            ),
            "sample_conflict": tensor(
                values=[sample["sample_has_conflict"] for sample in transformed],
                dtype=torch.float32,
            ),
            "slot_conflict": tensor(
                values=[sample["slot_is_conflict"] for sample in transformed],
                dtype=torch.float32,
            ),
            "reliability": tensor(
                values=[sample["slot_is_reliable"] for sample in transformed],
                dtype=torch.float32,
            ),
        },
    }


class SyntheticExampleModel(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        protocol = config["protocol"]
        hidden = protocol["model"]["hidden_size"]
        encoders = {}
        for slot in protocol["slot_names"]:
            bin_count = spectrum_bin_count(
                slot=slot, data_config=config["data"], protocol=protocol
            )
            encoders[slot] = nn.Sequential(
                nn.Linear(bin_count + PEAK_STATISTIC_COUNT, hidden, bias=True),
                nn.GELU(),
            )
        self.spectral_encoders = nn.ModuleDict(encoders)
        self.candidate_encoder = nn.Linear(
            config["data"]["latent_size"], hidden, bias=True
        )
        self.reranker = CandidateReranker(
            model_config=protocol["model"],
            fusion_config=config["fusion"],
            slot_count=len(protocol["slot_names"]),
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        embeddings = torch.stack(
            [
                encoder(batch["spectral_features"][slot])
                for slot, encoder in self.spectral_encoders.items()
            ],
            dim=1,
        )
        embeddings = embeddings * batch["modality_mask"][:, :, None]
        encoded = dict(batch)
        encoded["slot_embeddings"] = embeddings
        encoded["candidate_embeddings"] = self.candidate_encoder(
            batch["candidate_vectors"]
        )
        return self.reranker(encoded)
