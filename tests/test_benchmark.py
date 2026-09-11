from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from spectral_robustness.configuration import load_config
from spectral_robustness.views import build_views


def test_benchmark_tables_match_thirty_view_means() -> None:
    directory = Path(__file__).resolve().parents[1] / "results"
    with (directory / "benchmark_per_view.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (directory / "benchmark_summary.csv").open(newline="") as stream:
        summaries = list(csv.DictReader(stream))
    config = load_config(overrides=[])
    expected_names = {view["name"] for view in build_views(protocol=config["protocol"])}
    assert len(rows) == 120
    for summary in summaries:
        selected = [row for row in rows if row["model"] == summary["model"]]
        assert {row["view_id"] for row in selected} == expected_names
        if summary["scope"] != "overall":
            selected = [
                row for row in selected if row["evaluation_family"] == summary["scope"]
            ]
        assert len(selected) == int(summary["view_count"])
        for metric in ("mrr", "recall_at_1", "recall_at_5", "recall_at_10"):
            np.testing.assert_allclose(
                np.mean([float(row[metric]) for row in selected]),
                float(summary[metric]),
                atol=1e-12,
            )
