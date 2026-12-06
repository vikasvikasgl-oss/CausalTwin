"""Unit tests for the SQLite persistence layer."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.database import CausalTwinDB


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "temperature": 72.5,
                "vibration": 3.1,
                "pressure": 7.8,
                "motor_speed": 1820.0,
                "operating_hours": 2400.0,
                "lubrication_quality": 86.0,
                "cooling_efficiency": 88.0,
                "machine_failure": 0,
            },
            {
                "timestamp": "2026-01-01T00:05:00Z",
                "temperature": 99.2,
                "vibration": 8.4,
                "pressure": 13.1,
                "motor_speed": 2650.0,
                "operating_hours": 6100.0,
                "lubrication_quality": 45.0,
                "cooling_efficiency": 44.0,
                "machine_failure": 1,
            },
        ]
    )


def test_dataset_create_load_and_append(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "test.db")
    df = _sample_df()
    dataset_id = db.create_dataset("unit_test_ds", "synthetic", df)

    summary = db.get_dataset_summary(dataset_id)
    assert summary["row_count"] == 2
    assert summary["failure_rate"] == pytest.approx(0.5)

    new_count = db.append_readings(dataset_id, df.iloc[[0]])
    assert new_count == 3

    loaded = db.load_readings_df(dataset_id)
    assert len(loaded) == 3
    assert list(loaded["machine_failure"]) == [0, 1, 0]


def test_graph_versioning_and_interventions(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "test.db")
    dataset_id = db.create_dataset("graph_ds", "synthetic", _sample_df())

    v1 = db.save_causal_graph(
        dataset_id=dataset_id,
        algorithm="pc",
        nodes=[{"id": "temperature"}],
        edges=[{"source": "temperature", "target": "machine_failure", "weight": 0.45}],
        comparison=[],
        notes="initial",
    )
    v2 = db.save_causal_graph(
        dataset_id=dataset_id,
        algorithm="pc",
        nodes=[{"id": "temperature"}, {"id": "vibration"}],
        edges=[{"source": "vibration", "target": "machine_failure", "weight": 0.62}],
        comparison=[],
        notes="updated",
    )
    assert v1 == 1
    assert v2 == 2

    latest = db.get_latest_causal_graph(dataset_id)
    assert latest is not None
    assert latest["version"] == 2
    assert latest["notes"] == "updated"

    log_id = db.log_intervention(
        dataset_id=dataset_id,
        source_variable="temperature",
        target_variable="machine_failure",
        baseline_value=95.0,
        intervened_value=72.0,
        evidence_type="experimental",
        predicted_failure_delta=-0.22,
        observed_failure_delta=-0.24,
        notes="bench test validated",
    )
    assert log_id > 0
    assert len(db.get_experimental_validations(dataset_id)) == 1
