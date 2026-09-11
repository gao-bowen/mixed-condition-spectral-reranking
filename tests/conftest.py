from __future__ import annotations

import numpy as np
import pytest
import torch

from spectral_robustness.configuration import load_config


@pytest.fixture
def config() -> dict:
    torch.set_num_threads(1)
    return load_config(
        overrides=[
            "data.train_samples=12",
            "data.validation_samples=4",
            "data.test_samples=4",
        ]
    )


@pytest.fixture
def nmr_payload(config: dict, slot: str) -> dict:
    protocol = config["protocol"]
    dense = np.zeros(protocol["nmr_spectrum_bins"], dtype=np.float32)
    center = len(dense) // 2
    dense[center] = 1.0
    coordinate = center * protocol["ppm_spans"][slot] / len(dense)
    return {
        "dense": dense,
        "peaks": np.asarray([[coordinate, 1.0]], dtype=np.float32),
        "peak_categories": np.asarray([2]),
    }
