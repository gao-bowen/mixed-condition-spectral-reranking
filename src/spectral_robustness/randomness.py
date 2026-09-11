from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def stable_seed(payload: dict[str, Any]) -> int:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return int(hashlib.sha256(encoded).hexdigest()[:16], 16)


def stable_numpy_rng(payload: dict[str, Any]) -> np.random.Generator:
    return np.random.default_rng(stable_seed(payload=payload) % (2**32))
