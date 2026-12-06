"""End-to-end live Demonstration Mode orchestrator using real CausalTwin SCM modules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal

import numpy as np
import pandas as pd

from backend.causal_graph import build_and_persist_graph
from backend.config import SENSOR_COLUMNS, SENSOR_SPECS
from backend.data_generator import _sigmoid
from backend.data_processor import compute_telemetry_snapshot, ingest_dataframe
from backend.database import CausalTwinDB
from backend.recommendation_engine import InterventionRecommendationEngine
from backend.what_if_simulator import CausalWhatIfSimulator


FaultType = Literal["cooling_fouling", "lubrication_starvation", "overspeed_surge"]


def generate_progressive_fault_episode(
    n_steps: int = 80,
    fault_type: FaultType = "cooling_fouling",
    seed: int = 123,
) -> pd.DataFrame:
    """Simulate a chronological machine progression from nominal health into an active fault."""
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 6, 1, 8, 0, 0, tzinfo=timezone.utc)
    timestamps = [(base_ts + timedelta(minutes=5 * i)).isoformat() for i in range(n_steps)]

    ramp = np.clip(np.linspace(-0.2, 1.0, n_steps), 0.0, 1.0)
    operating_hours = np.linspace(3100.0, 5600.0, n_steps) + rng.normal(0.0, 80.0, n_steps)
    motor_speed = 1820.0 + (480.0 * ramp if fault_type == "overspeed_surge" else 90.0 * ramp) + rng.normal(0.0, 45.0, n_steps)
    lubrication_quality = 85.0 - (38.0 * ramp if fault_type == "lubrication_starvation" else 8.0 * ramp) + rng.normal(0.0, 1.8, n_steps)
    cooling_efficiency = 86.0 - (40.0 * ramp if fault_type == "cooling_fouling" else 10.0 * ramp) + rng.normal(0.0, 1.8, n_steps)

    motor_speed = np.clip(motor_speed, SENSOR_SPECS["motor_speed"].min_bound, SENSOR_SPECS["motor_speed"].max_bound)
    lubrication_quality = np.clip(lubrication_quality, SENSOR_SPECS["lubrication_quality"].min_bound, SENSOR_SPECS["lubrication_quality"].max_bound)
    cooling_efficiency = np.clip(cooling_efficiency, SENSOR_SPECS["cooling_efficiency"].min_bound, SENSOR_SPECS["cooling_efficiency"].max_bound)

    temperature = np.clip(
        66.0 + 0.0155 * (motor_speed - 1800.0) - 0.42 * (cooling_efficiency - 85.0) - 0.18 * (lubrication_quality - 84.0) + rng.normal(0.0, 1.6, n_steps),
        SENSOR_SPECS["temperature"].min_bound,
        SENSOR_SPECS["temperature"].max_bound,
    )
    vibration = np.clip(
        3.15 + 0.00038 * (operating_hours - 3200.0) + 0.00145 * (motor_speed - 1800.0) - 0.072 * (lubrication_quality - 84.0) + 0.036 * (temperature - 68.0) + rng.normal(0.0, 0.25, n_steps),
        SENSOR_SPECS["vibration"].min_bound,
        SENSOR_SPECS["vibration"].max_bound,
    )
    pressure = np.clip(
        7.55 + 0.0023 * (motor_speed - 1800.0) + 0.052 * (temperature - 68.0) + rng.normal(0.0, 0.30, n_steps),
        SENSOR_SPECS["pressure"].min_bound,
        SENSOR_SPECS["pressure"].max_bound,
    )
    failure_logit = (
        -3.75
        + 0.095 * (temperature - 74.0)
        + 0.85 * (vibration - 3.8)
        + 0.44 * (pressure - 8.2)
        + 0.025 * np.maximum(temperature - 84.0, 0.0) * np.maximum(vibration - 4.8, 0.0)
    )
    machine_failure = rng.binomial(1, _sigmoid(failure_logit), size=n_steps)
    # Ensure final peak state reflects the emerging failure episode cleanly
    machine_failure[-1] = 1

    return pd.DataFrame(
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


def run_live_demonstration(
    db: CausalTwinDB,
    dataset_id: int,
    fault_type: FaultType = "cooling_fouling",
    target_failure_prob: float = 0.20,
    seed: int = 123,
) -> Dict[str, Any]:
    """Execute a complete, non-hardcoded 6-stage CausalTwin demonstration on SQLite telemetry."""
    episode_df = generate_progressive_fault_episode(n_steps=80, fault_type=fault_type, seed=seed)

    # Stage 1: Initial healthy operating point from start of episode
    baseline_healthy_state = {col: float(episode_df.iloc[2][col]) for col in SENSOR_COLUMNS}

    # Stage 2: Stream progressive abnormal batch into SQLite & dynamically update Causal Graph
    total_rows = db.append_readings(dataset_id, episode_df)
    full_df = db.load_readings_df(dataset_id)
    updated_graph, discovery = build_and_persist_graph(
        db=db,
        dataset_id=dataset_id,
        df=full_df,
        algorithm="hybrid",
        n_bootstrap=8,
    )
    sim = CausalWhatIfSimulator(full_df, updated_graph)

    # Stage 3: System detects escalated risk at peak degraded point of episode
    fault_state = {col: float(episode_df.iloc[-1][col]) for col in SENSOR_COLUMNS}
    healthy_prob = sim.predict_failure_probability(baseline_healthy_state)
    fault_prob = sim.predict_failure_probability(fault_state)
    snapshot = compute_telemetry_snapshot(episode_df)

    # Stage 4: Causal root-cause ranking with supporting evidence
    rec_engine = InterventionRecommendationEngine(full_df, updated_graph, simulator=sim)
    exp_logs = db.get_experimental_validations(dataset_id)
    plan = rec_engine.recommend(
        baseline_state=fault_state,
        target_failure_prob=target_failure_prob,
        experimental_logs=exp_logs,
    )

    # Stage 5: What-if intervention benchmark + Retrospective counterfactual analysis
    what_if_batch = sim.simulate_batch_scenarios(
        baseline_state=fault_state,
        scenarios=[
            {"name": "Reduce Temperature (-10%)", "interventions_pct": {"temperature": -10.0}},
            {"name": "Reduce Vibration (-12%)", "interventions_pct": {"vibration": -12.0}},
            {"name": "Restore Cooling Efficiency (+25%)", "interventions_pct": {"cooling_efficiency": 25.0}},
            {"name": "Restore Lubrication (+25%)", "interventions_pct": {"lubrication_quality": 25.0}},
        ],
        experimental_logs=exp_logs,
        n_mc_samples=150,
    )

    rec = plan["recommended_intervention"]
    cf_iv = rec["interventions"] if rec else {"cooling_efficiency": 85.0}
    counterfactual = sim.run_counterfactual_analysis(
        observed_state=fault_state,
        observed_failure=1,
        counterfactual_interventions=cf_iv,
        experimental_logs=exp_logs,
        n_mc_samples=200,
    )

    return {
        "fault_type": fault_type,
        "dataset_id": dataset_id,
        "total_rows_after_stream": total_rows,
        "graph_version": updated_graph.version,
        "graph_diff": discovery.get("graph_diff", {}),
        "stage_1_healthy_baseline": {
            "state": baseline_healthy_state,
            "failure_prob": round(healthy_prob, 4),
            "health_score": round((1.0 - healthy_prob) * 100.0, 2),
        },
        "stage_2_degradation_stream": {
            "streamed_rows": len(episode_df),
            "trajectory": episode_df.assign(reading_index=range(len(episode_df))).to_dict(orient="records"),
        },
        "stage_3_risk_detection": {
            "fault_state": fault_state,
            "failure_prob": round(fault_prob, 4),
            "health_score": round((1.0 - fault_prob) * 100.0, 2),
            "sensors_status": snapshot["sensors"],
        },
        "stage_4_root_cause_ranking": {
            "root_cause_summary": plan["root_cause_summary"],
            "root_causes": plan["root_causes"],
        },
        "stage_5_what_if_and_counterfactual": {
            "what_if_batch": what_if_batch,
            "counterfactual": counterfactual,
        },
        "stage_6_recommendation": {
            "recommended_intervention": rec,
            "alternative_interventions": plan["alternative_interventions"],
            "confidence_summary": plan["confidence_summary"],
            "observational_vs_experimental_note": plan["observational_vs_experimental_note"],
        },
    }
