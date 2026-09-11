from __future__ import annotations

from typing import Any

PEAK_STATISTIC_COUNT = 4


def spectrum_bin_count(
    slot: str, data_config: dict[str, Any], protocol: dict[str, Any]
) -> int:
    if slot in protocol["ppm_spans"]:
        return protocol["nmr_spectrum_bins"]
    return data_config["spectrum_bins"]
