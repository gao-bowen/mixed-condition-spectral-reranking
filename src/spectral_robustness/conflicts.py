from __future__ import annotations

from typing import Any

import numpy as np
from spectral_robustness.randomness import stable_numpy_rng


def binary_similarity(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    intersection = np.logical_and(candidates, query).sum(axis=1)
    union = np.logical_or(candidates, query).sum(axis=1)
    return np.divide(
        intersection,
        union,
        out=np.zeros(len(candidates), dtype=np.float64),
        where=union > 0,
    )


def build_donor_pools(
    samples: list[dict[str, Any]], top_k: int, seed: int
) -> list[dict[str, list[int]]]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    fingerprints = np.stack([sample["fingerprint"] for sample in samples])
    groups = np.stack([sample["functional_groups"] for sample in samples])
    pools = []
    for query in samples:
        eligible = [
            index
            for index, sample in enumerate(samples)
            if sample["split"] == query["split"]
            and sample["molecule_id"] != query["molecule_id"]
        ]
        if not eligible:
            raise ValueError(
                "Conflict views require another molecule in the same split"
            )
        tanimoto = binary_similarity(
            query=query["fingerprint"], candidates=fingerprints
        )
        group_similarity = binary_similarity(
            query=query["functional_groups"], candidates=groups
        )
        ranked = sorted(
            eligible,
            key=lambda index: (-tanimoto[index], samples[index]["molecule_id"]),
        )
        ranked_groups = sorted(
            eligible,
            key=lambda index: (-group_similarity[index], samples[index]["molecule_id"]),
        )
        rng = stable_numpy_rng(
            payload={
                "seed": seed,
                "molecule_id": query["molecule_id"],
                "role": "donors",
            }
        )
        random_pool = rng.permutation(eligible)[:top_k].tolist()
        pools.append(
            {
                "same_formula": [
                    index
                    for index in ranked
                    if samples[index]["formula"] == query["formula"]
                ][:top_k],
                "same_scaffold": [
                    index
                    for index in ranked
                    if query["scaffold"]
                    and samples[index]["scaffold"] == query["scaffold"]
                ][:top_k],
                "high_tanimoto": [index for index in ranked if tanimoto[index] > 0][
                    :top_k
                ],
                "similar_functional_groups": [
                    index for index in ranked_groups if group_similarity[index] > 0
                ][:top_k],
                "random": random_pool,
            }
        )
    return pools


def select_donor(
    pools: dict[str, list[int]], config: dict[str, Any], seed_payload: dict[str, Any]
) -> dict[str, Any]:
    order = config["source_order"]
    weights = np.asarray(
        [config["source_weights"][name] for name in order], dtype=float
    )
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("Conflict source weights must be nonnegative and sum to one")
    rng = stable_numpy_rng(payload=seed_payload)
    selected = order[int(rng.choice(len(order), p=weights))]
    if not pools[selected]:
        available = [name for name in order if pools[name]]
        if not available:
            raise ValueError("No conflict replacement source is available")
        selected = available[0]
    candidates = pools[selected][: config["top_k"]]
    return {
        "sample_index": candidates[int(rng.integers(len(candidates)))],
        "source_type": selected,
    }
