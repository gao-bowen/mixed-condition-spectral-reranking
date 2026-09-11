from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def load_config(overrides: list[str]) -> dict[str, Any]:
    directory = Path(__file__).resolve().parent / "configs"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(config_name="config", overrides=overrides)
        return OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
