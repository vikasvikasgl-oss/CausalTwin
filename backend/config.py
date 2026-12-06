"""Central configuration and domain metadata for CausalTwin."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH: Path = DATA_DIR / "causal_twin.db"
SAMPLE_CSV_PATH: Path = DATA_DIR / "sample_sensor_data.csv"
DATA_DICTIONARY_PATH: Path = DATA_DIR / "DATA_DICTIONARY.md"
API_HOST: str = "127.0.0.1"
API_PORT: int = 8000
API_BASE_URL: str = f"http://{API_HOST}:{API_PORT}"

# Canonical schema columns required for every telemetry dataset (7 sensors + target)
SENSOR_COLUMNS: List[str] = [
    "temperature",
    "vibration",
    "pressure",
    "motor_speed",
    "operating_hours",
    "lubrication_quality",
    "cooling_efficiency",
]
TARGET_COLUMN: str = "machine_failure"
ALL_MODEL_COLUMNS: List[str] = SENSOR_COLUMNS + [TARGET_COLUMN]


@dataclass(frozen=True)
class SensorSpec:
    """Physical specification and intervention economics for a machine variable."""

    name: str
    display_name: str
    unit: str
    min_bound: float
    max_bound: float
    nominal_mean: float
    nominal_std: float
    warning_threshold: float
    critical_threshold: float
    intervenable: bool
    # Cost in USD per 1 standard-deviation shift during an operational intervention
    cost_per_std: float
    # Healthy adjustment direction (-1 = reduce value to improve health, +1 = increase value to improve health)
    preferred_direction: int
    # Topological tier for domain-constrained causal orientation (lower -> earlier cause)
    causal_tier: int


SENSOR_SPECS: Dict[str, SensorSpec] = {
    "operating_hours": SensorSpec(
        name="operating_hours",
        display_name="Operating Hours",
        unit="hrs",
        min_bound=0.0,
        max_bound=15000.0,
        nominal_mean=3200.0,
        nominal_std=1800.0,
        warning_threshold=6000.0,
        critical_threshold=8500.0,
        intervenable=False,  # Historical cumulative wear cannot be directly set via live control
        cost_per_std=0.0,
        preferred_direction=-1,
        causal_tier=0,
    ),
    "motor_speed": SensorSpec(
        name="motor_speed",
        display_name="Motor Speed",
        unit="RPM",
        min_bound=600.0,
        max_bound=3600.0,
        nominal_mean=1800.0,
        nominal_std=280.0,
        warning_threshold=2350.0,
        critical_threshold=2750.0,
        intervenable=True,
        cost_per_std=55.0,  # Production throughput throttling cost
        preferred_direction=-1,
        causal_tier=1,
    ),
    "lubrication_quality": SensorSpec(
        name="lubrication_quality",
        display_name="Lubrication Quality",
        unit="idx",
        min_bound=10.0,
        max_bound=100.0,
        nominal_mean=84.0,
        nominal_std=12.0,
        warning_threshold=60.0,   # Warning when BELOW 60
        critical_threshold=42.0,  # Critical when BELOW 42
        intervenable=True,
        cost_per_std=28.0,  # Top-up / filtration / oil-flow boost
        preferred_direction=1,
        causal_tier=1,
    ),
    "cooling_efficiency": SensorSpec(
        name="cooling_efficiency",
        display_name="Cooling Efficiency",
        unit="%",
        min_bound=15.0,
        max_bound=100.0,
        nominal_mean=85.0,
        nominal_std=11.0,
        warning_threshold=64.0,   # Warning when BELOW 64%
        critical_threshold=46.0,  # Critical when BELOW 46%
        intervenable=True,
        cost_per_std=24.0,  # Fan/chiller speed boost or valve flush
        preferred_direction=1,
        causal_tier=1,
    ),
    "temperature": SensorSpec(
        name="temperature",
        display_name="Temperature",
        unit="°C",
        min_bound=20.0,
        max_bound=145.0,
        nominal_mean=68.0,
        nominal_std=11.5,
        warning_threshold=85.0,
        critical_threshold=98.0,
        intervenable=True,
        cost_per_std=32.0,  # Direct thermal setpoint / auxiliary cooling
        preferred_direction=-1,
        causal_tier=2,
    ),
    "vibration": SensorSpec(
        name="vibration",
        display_name="Vibration",
        unit="mm/s",
        min_bound=0.2,
        max_bound=18.0,
        nominal_mean=3.3,
        nominal_std=1.5,
        warning_threshold=5.6,
        critical_threshold=7.8,
        intervenable=True,
        cost_per_std=90.0,  # Dynamic balancing / bearing damping intervention
        preferred_direction=-1,
        causal_tier=2,
    ),
    "pressure": SensorSpec(
        name="pressure",
        display_name="Pressure",
        unit="bar",
        min_bound=1.0,
        max_bound=22.0,
        nominal_mean=7.6,
        nominal_std=1.7,
        warning_threshold=10.6,
        critical_threshold=12.8,
        intervenable=True,
        cost_per_std=26.0,  # Pressure regulator / relief valve adjustment
        preferred_direction=-1,
        causal_tier=3,
    ),
    "machine_failure": SensorSpec(
        name="machine_failure",
        display_name="Machine Failure",
        unit="prob",
        min_bound=0.0,
        max_bound=1.0,
        nominal_mean=0.10,
        nominal_std=0.30,
        warning_threshold=0.25,
        critical_threshold=0.50,
        intervenable=False,
        cost_per_std=0.0,
        preferred_direction=-1,
        causal_tier=4,
    ),
}

# Default target failure probability threshold for intervention recommendations
DEFAULT_TARGET_FAILURE_PROB: float = 0.10
DEFAULT_BOOTSTRAP_SAMPLES: int = 15
DEFAULT_RANDOM_SEED: int = 42
