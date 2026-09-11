from __future__ import annotations

from typing import Any

import numpy as np
from spectral_robustness.conflicts import select_donor
from spectral_robustness.perturbations import (
    perturb_ir_array,
    perturb_msms_array,
    perturb_nmr,
)
from spectral_robustness.randomness import stable_numpy_rng


def build_views(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    views = []
    slots = protocol["slot_names"]
    for name, mask in protocol["fixed_masks"].items():
        family = "clean" if name == "clean" else "missing"
        views.append(
            {
                "name": name,
                "family": family,
                "bucket": family,
                "mask": mask,
                "slot": None,
                "severity": None,
            }
        )
    views.append(
        {
            "name": "random_dropout",
            "family": "random_dropout",
            "bucket": "random_dropout",
            "mask": None,
            "slot": None,
            "severity": None,
        }
    )
    for slot in slots:
        for severity in protocol["noise_levels"]:
            views.append(
                {
                    "name": f"noisy_{slot}_{severity}",
                    "family": "noisy",
                    "bucket": f"noisy_{severity}",
                    "mask": protocol["fixed_masks"]["clean"],
                    "slot": slot,
                    "severity": severity,
                }
            )
        views.append(
            {
                "name": f"conflict_{slot}",
                "family": "conflict",
                "bucket": "conflict",
                "mask": protocol["fixed_masks"]["clean"],
                "slot": slot,
                "severity": None,
            }
        )
    counts = {
        family: sum(view["family"] == family for view in views)
        for family in ("clean", "missing", "random_dropout", "noisy", "conflict")
    }
    if counts != {
        "clean": 1,
        "missing": 8,
        "random_dropout": 1,
        "noisy": 15,
        "conflict": 5,
    }:
        raise ValueError("The protocol must define exactly thirty views")
    if len({view["name"] for view in views}) != 30:
        raise ValueError("View names must be unique")
    for mask in protocol["fixed_masks"].values():
        if (
            len(mask) != len(slots)
            or not any(mask)
            or any(value not in (0, 1) for value in mask)
        ):
            raise ValueError(
                "Fixed masks must contain five binary values with a present channel"
            )
    return views


def apply_view(
    sample_index: int,
    samples: list[dict[str, Any]],
    view: dict[str, Any],
    protocol: dict[str, Any],
    donor_pools: list[dict[str, list[int]]],
) -> dict[str, Any]:
    sample = samples[sample_index]
    slots = protocol["slot_names"]
    seed_payload = {
        "seed": protocol["seed"],
        "sample_id": sample["sample_id"],
        "view": view["name"],
    }
    spectra = dict(sample["spectra"])
    noisy = np.zeros(len(slots), dtype=bool)
    conflict = np.zeros(len(slots), dtype=bool)
    sources = [sample["molecule_id"] for slot in slots]
    source_type = None
    if view["family"] == "random_dropout":
        probability = protocol["dropout_probability"]
        if not 0 <= probability < 1:
            raise ValueError("Dropout probability must be in [0, 1)")
        rng = stable_numpy_rng(payload=seed_payload)
        mask = np.zeros(len(slots), dtype=bool)
        while not mask.any():
            mask = rng.random(len(slots)) >= probability
    else:
        mask = np.asarray(view["mask"], dtype=bool)
    if view["family"] == "noisy":
        slot = view["slot"]
        level = protocol["noise_levels"][view["severity"]]
        payload = sample["spectra"][slot]
        if slot == "ir":
            spectra[slot] = {
                "dense": perturb_ir_array(
                    values=payload["dense"],
                    level_config=level["ir"],
                    seed_payload=seed_payload,
                )
            }
        elif slot in protocol["ppm_spans"]:
            spectra[slot] = perturb_nmr(
                payload=payload,
                level_config=level["nmr"],
                ppm_span=protocol["ppm_spans"][slot],
                seed_payload=seed_payload,
            )
        else:
            spectra[slot] = {
                "peaks": perturb_msms_array(
                    values=payload["peaks"],
                    level_config=level["msms"],
                    seed_payload=seed_payload,
                )
            }
        noisy[slots.index(slot)] = True
    elif view["family"] == "conflict":
        donor = select_donor(
            pools=donor_pools[sample_index],
            config=protocol["conflict"],
            seed_payload=seed_payload,
        )
        replacement = samples[donor["sample_index"]]
        if (
            replacement["split"] != sample["split"]
            or replacement["molecule_id"] == sample["molecule_id"]
        ):
            raise ValueError(
                "Conflict donor must be a different molecule in the same split"
            )
        slot = view["slot"]
        spectra[slot] = replacement["spectra"][slot]
        conflict[slots.index(slot)] = True
        sources[slots.index(slot)] = replacement["molecule_id"]
        source_type = donor["source_type"]
    return {
        "sample_id": sample["sample_id"],
        "spectra": spectra,
        "modality_mask": mask,
        "source_molecule_ids": sources,
        "source_type": source_type,
        "slot_is_noisy": noisy,
        "slot_is_conflict": conflict,
        "slot_is_reliable": mask & ~noisy & ~conflict,
        "sample_has_conflict": bool(conflict.any()),
    }
