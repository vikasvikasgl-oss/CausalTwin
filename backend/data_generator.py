"""Realistic industrial sensor telemetry generator backed by an SCM with hidden confounders."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import SAMPLE_CSV_PATH, SENSOR_SPECS


RegimeType = Literal["nominal", "degraded", "high_stress", "mixed"]

# Known ground-truth causal edges over the 8 observed features for discovery evaluation.
GROUND_TRUTH_EDGES: List[Tuple[str, str]] = [
    ("operating_hours", "lubrication_quality"),
    ("operating_hours", "cooling_efficiency"),
    ("operating_hours", "vibration"),
    ("motor_speed", "temperature"),
    ("motor_speed", "vibration"),
    ("motor_speed", "pressure"),
    ("lubrication_quality", "temperature"),
    ("lubrication_quality", "vibration"),
    ("cooling_efficiency", "temperature"),
    ("temperature", "pressure"),
    ("temperature", "vibration"),
    ("temperature", "machine_failure"),
    ("vibration", "machine_failure"),
    ("pressure", "machine_failure"),
]

# Hidden common causes (not stored in telemetry CSV) that induce observational confounding.
HIDDEN_CONFOUNDERS: Dict[str, Dict[str, object]] = {
    "u_ambient_demand": {
        "description": "Unobserved shop-floor ambient heat & production demand surge.",
        "affected_variables": ["motor_speed", "cooling_efficiency", "temperature"],
    },
    "u_maintenance_backlog": {
        "description": "Unobserved deferred preventive maintenance / mechanical neglect factor.",
        "affected_variables": ["lubrication_quality", "cooling_efficiency", "vibration"],
    },
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _realistic_noise(rng: np.random.Generator, scale: float, size: int) -> np.ndarray:
    """Gaussian process noise with occasional heavy-tail sensor measurement spikes (1.5%)."""
    base = rng.normal(0.0, scale, size=size)
    spike_mask = rng.random(size) < 0.015
    spikes = rng.normal(0.0, scale * 2.6, size=size) * spike_mask
    return base + spikes


def generate_industrial_sensor_data(
    n_samples: int = 12000,
    seed: int = 42,
    regime: RegimeType = "mixed",
    start_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """Generate realistic industrial machine telemetry from an explicit SCM with hidden confounders.

    Features generated (plus `timestamp`):
        - temperature (°C)
        - vibration (mm/s)
        - pressure (bar)
        - motor_speed (RPM)
        - operating_hours (hrs)
        - lubrication_quality (0-100 index)
        - cooling_efficiency (0-100 %)
        - machine_failure (0/1)

    Modes:
        - `mixed` (default): realistic lifecycle combining normal baseline operation with
          abnormal episodes (cooling fouling, lubrication starvation, overspeed/overpressure,
          and compound wear).
        - `nominal`, `degraded`, `high_stress`: regime-specific distributions for targeted testing.
    """
    if n_samples < 50:
        raise ValueError("n_samples must be at least 50 for meaningful causal analysis.")

    rng = np.random.default_rng(seed)
    base_ts = start_time or datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = [(base_ts + timedelta(minutes=5 * i)).isoformat() for i in range(n_samples)]

    # Build time-varying operating episodes (normal vs specific abnormal failure scenarios)
    scenario = np.zeros(n_samples, dtype=int)  # 0=normal, 1=cooling_fault, 2=lube_fault, 3=overspeed, 4=compound
    if regime == "mixed":
        idx = 0
        while idx < n_samples:
            # ~66% normal periods (80-220 steps), ~34% abnormal stress/fault episodes (35-95 steps)
            if rng.random() < 0.66:
                dur = int(rng.integers(80, 220))
                sc = 0
            else:
                dur = int(rng.integers(35, 95))
                sc = int(rng.choice([1, 2, 3, 4], p=[0.30, 0.28, 0.24, 0.18]))
            end_idx = min(n_samples, idx + dur)
            scenario[idx:end_idx] = sc
            idx = end_idx
    elif regime == "degraded":
        scenario[:] = rng.choice([1, 2, 4], size=n_samples, p=[0.35, 0.35, 0.30])
    elif regime == "high_stress":
        scenario[:] = rng.choice([3, 4], size=n_samples, p=[0.55, 0.45])
    elif regime != "nominal":
        raise ValueError(f"Unsupported regime: {regime}")

    # ------------------------------------------------------------------
    # Latent (Hidden) Common Causes -> Confounding in observational data
    # ------------------------------------------------------------------
    t_axis = np.linspace(0.0, 24.0 * np.pi, n_samples)
    # U1: Cyclic production demand & ambient heat wave
    u_ambient_demand = (
        0.65 * np.sin(t_axis * 0.35)
        + rng.normal(0.0, 0.75, size=n_samples)
    )
    # U2: Unobserved maintenance backlog / shop-floor wear factor
    u_maintenance_backlog = rng.normal(0.0, 0.85, size=n_samples) + np.where(scenario == 4, 1.1, 0.0)

    # ------------------------------------------------------------------
    # Observed Causal Variables (Topological SCM Order)
    # ------------------------------------------------------------------
    # 1. Operating Hours (cumulative machine runtime across multi-unit fleet / maintenance resets)
    cycle_len = max(600, n_samples // 4)
    base_hours = (np.arange(n_samples) % cycle_len) * (6500.0 / cycle_len) + 900.0
    operating_hours = np.clip(
        base_hours + rng.normal(0.0, 420.0, size=n_samples) + np.where(scenario == 4, 1800.0, 0.0),
        SENSOR_SPECS["operating_hours"].min_bound,
        SENSOR_SPECS["operating_hours"].max_bound,
    )

    # 2. Motor Speed (RPM): driven by operator demand + hidden U1 + overspeed episodes
    speed_shift = np.where(scenario == 3, 520.0, np.where(scenario == 4, 240.0, 0.0))
    motor_speed = (
        1780.0
        + speed_shift
        + 165.0 * u_ambient_demand
        + _realistic_noise(rng, 145.0, n_samples)
    )
    motor_speed = np.clip(
        motor_speed,
        SENSOR_SPECS["motor_speed"].min_bound,
        SENSOR_SPECS["motor_speed"].max_bound,
    )

    # 3. Lubrication Quality (0-100 idx): degraded by operating_hours, hidden U2, and lube-fault episodes
    lube_drop = np.where(scenario == 2, -26.0, np.where(scenario == 4, -18.0, 0.0))
    lubrication_quality = (
        91.0
        - 0.0028 * operating_hours
        - 7.5 * u_maintenance_backlog
        + lube_drop
        + _realistic_noise(rng, 4.2, n_samples)
    )
    lubrication_quality = np.clip(
        lubrication_quality,
        SENSOR_SPECS["lubrication_quality"].min_bound,
        SENSOR_SPECS["lubrication_quality"].max_bound,
    )

    # 4. Cooling Efficiency (%): degraded by operating_hours, hidden U1 & U2, and cooling-fault episodes
    cool_drop = np.where(scenario == 1, -28.0, np.where(scenario == 4, -16.0, 0.0))
    cooling_efficiency = (
        92.0
        - 0.0024 * operating_hours
        - 4.2 * u_ambient_demand
        - 6.2 * u_maintenance_backlog
        + cool_drop
        + _realistic_noise(rng, 4.0, n_samples)
    )
    cooling_efficiency = np.clip(
        cooling_efficiency,
        SENSOR_SPECS["cooling_efficiency"].min_bound,
        SENSOR_SPECS["cooling_efficiency"].max_bound,
    )

    # 5. Temperature (°C): caused by motor_speed, cooling_efficiency, lubrication_quality + hidden U1
    temperature = (
        66.0
        + 0.0155 * (motor_speed - 1800.0)
        - 0.42 * (cooling_efficiency - 85.0)
        - 0.18 * (lubrication_quality - 84.0)
        + 3.6 * u_ambient_demand
        + _realistic_noise(rng, 3.8, n_samples)
    )
    temperature = np.clip(
        temperature,
        SENSOR_SPECS["temperature"].min_bound,
        SENSOR_SPECS["temperature"].max_bound,
    )

    # 6. Vibration (mm/s): caused by operating_hours, motor_speed, lubrication_quality, temperature + U2
    vibration = (
        3.15
        + 0.00038 * (operating_hours - 3200.0)
        + 0.00145 * (motor_speed - 1800.0)
        - 0.072 * (lubrication_quality - 84.0)
        + 0.036 * (temperature - 68.0)
        + 0.65 * u_maintenance_backlog
        + _realistic_noise(rng, 0.52, n_samples)
    )
    vibration = np.clip(
        vibration,
        SENSOR_SPECS["vibration"].min_bound,
        SENSOR_SPECS["vibration"].max_bound,
    )

    # 7. Pressure (bar): caused by motor_speed and thermal expansion from temperature
    pressure = (
        7.55
        + 0.0023 * (motor_speed - 1800.0)
        + 0.052 * (temperature - 68.0)
        + _realistic_noise(rng, 0.65, n_samples)
    )
    pressure = np.clip(
        pressure,
        SENSOR_SPECS["pressure"].min_bound,
        SENSOR_SPECS["pressure"].max_bound,
    )

    # 8. Machine Failure (0/1): direct physical mechanisms from temperature, vibration, and pressure
    failure_logit = (
        -3.75
        + 0.095 * (temperature - 74.0)
        + 0.85 * (vibration - 3.8)
        + 0.44 * (pressure - 8.2)
        + 0.025 * np.maximum(temperature - 84.0, 0.0) * np.maximum(vibration - 4.8, 0.0)
    )
    failure_prob = _sigmoid(failure_logit)
    machine_failure = rng.binomial(1, failure_prob, size=n_samples)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature": np.round(temperature, 3),
            "vibration": np.round(vibration, 3),
            "pressure": np.round(pressure, 3),
            "motor_speed": np.round(motor_speed, 2),
            "operating_hours": np.round(operating_hours, 1),
            "lubrication_quality": np.round(lubrication_quality, 2),
            "cooling_efficiency": np.round(cooling_efficiency, 2),
            "machine_failure": machine_failure.astype(int),
        }
    )
    return df


def save_sample_csv(
    path: Path | str = SAMPLE_CSV_PATH,
    n_samples: int = 12000,
    seed: int = 42,
    regime: RegimeType = "mixed",
) -> Path:
    """Generate and persist the default sample industrial sensor dataset CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_industrial_sensor_data(n_samples=n_samples, seed=seed, regime=regime)
    df.to_csv(out_path, index=False)
    return out_path
