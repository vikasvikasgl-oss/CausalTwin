"""Data validation, preprocessing, telemetry health scoring, and CSV ingestion."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import ALL_MODEL_COLUMNS, SENSOR_COLUMNS, SENSOR_SPECS, TARGET_COLUMN
from backend.database import CausalTwinDB


class DataValidationError(ValueError):
    """Raised when uploaded sensor telemetry fails schema or quality checks."""


def normalize_and_validate_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate, coerce, and clean an industrial telemetry DataFrame.

    Returns:
        Tuple of (cleaned_df, warnings_list).
    """
    if raw_df is None or raw_df.empty:
        raise DataValidationError("Uploaded CSV contains no rows.")

    df = raw_df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing_cols = [col for col in ALL_MODEL_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns: {ALL_MODEL_COLUMNS}."
        )

    warnings: List[str] = []

    # Generate timestamps if the CSV omitted them
    if "timestamp" not in df.columns:
        now = datetime.now(timezone.utc)
        df["timestamp"] = [now.isoformat()] * len(df)
        warnings.append("No 'timestamp' column provided; generated UTC timestamps.")
    else:
        df["timestamp"] = df["timestamp"].astype(str).replace({"nan": datetime.now(timezone.utc).isoformat()})

    # Coerce sensor columns to numeric
    for col in SENSOR_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    initial_rows = len(df)
    # Drop rows where target failure label is missing
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    if len(df) < initial_rows:
        warnings.append(f"Dropped {initial_rows - len(df)} rows with invalid '{TARGET_COLUMN}'.")

    # Impute isolated sensor NaNs with column median; drop if entire column is NaN
    for col in SENSOR_COLUMNS:
        na_count = int(df[col].isna().sum())
        if na_count == len(df):
            raise DataValidationError(f"Sensor column '{col}' contains only non-numeric or missing values.")
        if na_count > 0:
            median_val = float(df[col].median())
            df[col] = df[col].fillna(median_val)
            warnings.append(f"Imputed {na_count} missing values in '{col}' using median ({median_val:.2f}).")

    # Normalize machine_failure to binary 0/1
    unique_targets = set(df[TARGET_COLUMN].unique())
    if not unique_targets.issubset({0, 1, 0.0, 1.0}):
        df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0.5).astype(int)
        warnings.append(f"Converted non-binary '{TARGET_COLUMN}' values to 0/1 thresholded at 0.5.")
    else:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    if len(df) < 30:
        raise DataValidationError(
            f"At least 30 valid rows are required after cleaning; found {len(df)}."
        )

    # Clip extreme unphysical sensor spikes if outside 2x physical bounds? Keep within soft sanity limits.
    for col in SENSOR_COLUMNS:
        spec = SENSOR_SPECS[col]
        out_of_range = int(((df[col] < spec.min_bound * 0.5) | (df[col] > spec.max_bound * 1.5)).sum())
        if out_of_range > 0:
            warnings.append(
                f"{out_of_range} rows in '{col}' exceeded typical sensor bounds "
                f"[{spec.min_bound}, {spec.max_bound}]."
            )

    ordered_cols = ["timestamp"] + ALL_MODEL_COLUMNS
    return df[ordered_cols].reset_index(drop=True), warnings


def parse_csv_bytes(content: bytes) -> Tuple[pd.DataFrame, List[str]]:
    """Decode uploaded CSV bytes and run schema/quality validation."""
    if not content:
        raise DataValidationError("Uploaded file is empty.")
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise DataValidationError(f"Unable to parse CSV file: {exc}") from exc
    return normalize_and_validate_dataframe(raw_df)


def compute_telemetry_snapshot(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute live sensor summary, anomaly flags, and baseline health index."""
    latest_row = df.iloc[-1]
    recent_window = df.tail(min(50, len(df)))

    sensors_status: List[Dict[str, Any]] = []
    penalty_score = 0.0

    for col in SENSOR_COLUMNS:
        spec = SENSOR_SPECS[col]
        current_val = float(latest_row[col])
        mean_val = float(df[col].mean())
        std_val = max(float(df[col].std()), 1e-6)
        recent_mean = float(recent_window[col].mean())
        z_score = (current_val - mean_val) / std_val

        if spec.preferred_direction == 1:
            # Higher is healthier (e.g., lubrication_quality, cooling_efficiency)
            if current_val <= spec.critical_threshold:
                status = "critical"
                penalty_score += 22.0
            elif current_val <= spec.warning_threshold:
                status = "warning"
                penalty_score += 10.0
            else:
                status = "normal"

            if z_score < -1.0:
                penalty_score += min(12.0, (abs(z_score) - 1.0) * 5.0)
        else:
            # Lower is healthier (e.g., temperature, vibration, pressure, motor_speed)
            if current_val >= spec.critical_threshold:
                status = "critical"
                penalty_score += 22.0
            elif current_val >= spec.warning_threshold:
                status = "warning"
                penalty_score += 10.0
            else:
                status = "normal"

            if z_score > 1.0:
                penalty_score += min(12.0, (z_score - 1.0) * 5.0)

        thresh_op = "≤" if spec.preferred_direction == 1 else "≥"

        sensors_status.append(
            {
                "variable": col,
                "display_name": spec.display_name,
                "unit": spec.unit,
                "current_value": round(current_val, 3),
                "dataset_mean": round(mean_val, 3),
                "dataset_std": round(std_val, 3),
                "recent_mean": round(recent_mean, 3),
                "z_score": round(z_score, 3),
                "warning_threshold": spec.warning_threshold,
                "critical_threshold": spec.critical_threshold,
                "preferred_direction": spec.preferred_direction,
                "threshold_operator": thresh_op,
                "status": status,
                "intervenable": spec.intervenable,
            }
        )

    historical_failure_rate = float(df[TARGET_COLUMN].mean())
    recent_failure_rate = float(recent_window[TARGET_COLUMN].mean())
    health_score = float(np.clip(100.0 - penalty_score - recent_failure_rate * 30.0, 0.0, 100.0))

    return {
        "row_count": int(len(df)),
        "latest_timestamp": str(latest_row["timestamp"]) if "timestamp" in df.columns else "",
        "latest_failure_flag": int(latest_row[TARGET_COLUMN]),
        "historical_failure_rate": round(historical_failure_rate, 4),
        "recent_failure_rate": round(recent_failure_rate, 4),
        "heuristic_health_score": round(health_score, 2),
        "sensors": sensors_status,
        "latest_state": {col: float(latest_row[col]) for col in SENSOR_COLUMNS},
    }


def ingest_dataframe(
    db: CausalTwinDB,
    df: pd.DataFrame,
    dataset_name: str,
    source: str,
    append_to_dataset_id: Optional[int] = None,
) -> Tuple[int, int]:
    """Store or append a validated DataFrame into SQLite and return (dataset_id, total_rows)."""
    if append_to_dataset_id is not None:
        total_rows = db.append_readings(append_to_dataset_id, df)
        return append_to_dataset_id, total_rows
    dataset_id = db.create_dataset(name=dataset_name, source=source, df=df)
    return dataset_id, int(len(df))
