"""Unit tests for 10,000+ record industrial SCM data generation and CSV preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.config import ALL_MODEL_COLUMNS
from backend.data_generator import (
    GROUND_TRUTH_EDGES,
    generate_industrial_sensor_data,
    save_sample_csv,
)
from backend.data_processor import (
    DataValidationError,
    compute_telemetry_snapshot,
    ingest_dataframe,
    normalize_and_validate_dataframe,
    parse_csv_bytes,
)
from backend.database import CausalTwinDB


def test_generate_10k_plus_records_and_regimes() -> None:
    df_mixed = generate_industrial_sensor_data(n_samples=10500, seed=42, regime="mixed")
    nominal = generate_industrial_sensor_data(n_samples=600, seed=10, regime="nominal")
    stressed = generate_industrial_sensor_data(n_samples=600, seed=10, regime="high_stress")

    assert len(df_mixed) == 10500
    assert "timestamp" in df_mixed.columns
    assert set(ALL_MODEL_COLUMNS).issubset(df_mixed.columns)
    assert set(df_mixed["machine_failure"].unique()).issubset({0, 1})
    # Mixed dataset must include both normal and abnormal failure conditions
    assert 0.03 <= df_mixed["machine_failure"].mean() <= 0.40
    # High stress regime must produce materially higher failure rate than nominal
    assert stressed["machine_failure"].mean() > nominal["machine_failure"].mean()
    # Ground-truth SCM edges defined for all 8 features
    assert len(GROUND_TRUTH_EDGES) >= 12


def test_csv_parsing_cleaning_and_snapshot(tmp_path) -> None:
    df = generate_industrial_sensor_data(n_samples=120, seed=7, regime="degraded")
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)

    cleaned, warnings = parse_csv_bytes(csv_path.read_bytes())
    assert len(cleaned) == 120
    assert isinstance(warnings, list)

    snapshot = compute_telemetry_snapshot(cleaned)
    assert snapshot["row_count"] == 120
    assert 0.0 <= snapshot["heuristic_health_score"] <= 100.0
    assert len(snapshot["sensors"]) == 7

    # Lower-is-worse sensor threshold check
    low_cool_df = cleaned.copy()
    low_cool_df.loc[low_cool_df.index[-1], "cooling_efficiency"] = 35.0
    low_cool_df.loc[low_cool_df.index[-1], "lubrication_quality"] = 30.0
    snap2 = compute_telemetry_snapshot(low_cool_df)
    status_map = {s["variable"]: s["status"] for s in snap2["sensors"]}
    assert status_map["cooling_efficiency"] == "critical"
    assert status_map["lubrication_quality"] == "critical"

    db = CausalTwinDB(tmp_path / "db.sqlite")
    ds_id, total = ingest_dataframe(db, cleaned, "test_csv", "csv")
    assert total == 120
    assert db.get_dataset_summary(ds_id)["row_count"] == 120


def test_csv_validation_rejects_missing_columns() -> None:
    bad_df = pd.DataFrame({"temperature": [70.0] * 40, "vibration": [3.0] * 40})
    with pytest.raises(DataValidationError, match="Missing required columns"):
        normalize_and_validate_dataframe(bad_df)


def test_save_sample_csv_10k_plus(tmp_path) -> None:
    out = save_sample_csv(tmp_path / "sample_sensor_data.csv", n_samples=10000, seed=42)
    assert out.exists()
    loaded = pd.read_csv(out)
    assert len(loaded) == 10000
    assert len(loaded.columns) == 9  # timestamp + 8 model features
