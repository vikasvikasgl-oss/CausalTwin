"""Unit tests for the What-If Simulator, Recommendation Engine, and Explanation Engine."""

from __future__ import annotations

from backend.causal_graph import load_or_build_graph
from backend.data_generator import generate_industrial_sensor_data
from backend.database import CausalTwinDB
from backend.recommendation_engine import InterventionRecommendationEngine
from backend.what_if_simulator import CausalWhatIfSimulator


def test_what_if_simulator_propagates_downstream_and_reduces_risk(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "sim.db")
    df = generate_industrial_sensor_data(n_samples=800, seed=42, regime="mixed")
    ds_id = db.create_dataset("sim_ds", "synthetic", df)
    graph = load_or_build_graph(db, ds_id, df, algorithm="hybrid")

    sim = CausalWhatIfSimulator(df, graph)
    stressed_state = {
        "temperature": 102.0,
        "vibration": 8.1,
        "pressure": 13.0,
        "motor_speed": 2650.0,
        "operating_hours": 6800.0,
        "lubrication_quality": 44.0,
        "cooling_efficiency": 42.0,
    }
    res = sim.simulate_intervention(
        baseline_state=stressed_state,
        interventions={"temperature": 66.0, "vibration": 3.0, "cooling_efficiency": 88.0},
        n_mc_samples=150,
    )

    assert res["baseline_failure_prob"] > 0.35
    assert res["post_intervention_failure_prob"] < res["baseline_failure_prob"]
    assert res["failure_prob_ci_lower"] <= res["post_intervention_failure_prob"] <= res["failure_prob_ci_upper"]
    assert len(res["downstream_effects"]) == 7


def test_four_percentage_interventions_and_evidence_provenance(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "batch_sim.db")
    df = generate_industrial_sensor_data(n_samples=1500, seed=42, regime="mixed")
    ds_id = db.create_dataset("batch_ds", "synthetic", df)
    graph = load_or_build_graph(db, ds_id, df, algorithm="notears")

    sim = CausalWhatIfSimulator(df, graph)
    baseline_psi = {
        "temperature": 90.0,
        "vibration": 8.5,
        "pressure": 75.0,  # 75 PSI (~5.17 bar)
        "motor_speed": 2250.0,
        "operating_hours": 5800.0,
        "lubrication_quality": 58.0,
        "cooling_efficiency": 55.0,
    }
    scenarios = [
        {"name": "Reduce Temp -7%", "interventions_pct": {"temperature": -7.0}},
        {"name": "Reduce Vib -10%", "interventions_pct": {"vibration": -10.0}},
        {"name": "Increase Cooling +15%", "interventions_pct": {"cooling_efficiency": 15.0}},
        {"name": "Improve Lubrication +10%", "interventions_pct": {"lubrication_quality": 10.0}},
    ]
    batch = sim.simulate_batch_scenarios(
        baseline_state=baseline_psi,
        scenarios=scenarios,
        pressure_unit="psi",
    )
    assert len(batch["scenarios"]) == 4
    for sc in batch["scenarios"]:
        assert sc["estimated_causal_effect"] <= 0.0
        assert sc["failure_prob_pct_change"] <= 0.0
        assert "Model-Based SCM Estimate" in sc["evidence_status"]

    # Non-descendant invariance check: intervening on vibration must NOT alter upstream operating_hours
    vib_sc = next(s for s in batch["scenarios"] if "Vib" in s["scenario_name"])
    oh_row = next(d for d in vib_sc["detail"]["downstream_effects"] if d["variable"] == "operating_hours")
    assert oh_row["delta"] == 0.0
    assert oh_row["affected_by_intervention"] is False

    # Experimental validation should switch evidence_status to Experimentally Verified
    exp_logs = [{"source_variable": "temperature", "observed_failure_delta": -0.18}]
    exp_res = sim.simulate_intervention(
        baseline_state=baseline_psi,
        interventions_pct={"temperature": -7.0},
        pressure_unit="psi",
        experimental_logs=exp_logs,
    )
    assert exp_res["evidence_type"] == "experimental_calibrated"
    assert "Experimentally Verified" in exp_res["evidence_status"]


def test_recommendation_engine_selects_smallest_effective_intervention(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "rec.db")
    df = generate_industrial_sensor_data(n_samples=800, seed=42, regime="mixed")
    ds_id = db.create_dataset("rec_ds", "synthetic", df)
    graph = load_or_build_graph(db, ds_id, df, algorithm="hybrid")

    rec_engine = InterventionRecommendationEngine(df, graph)
    stressed_state = {
        "temperature": 98.0,
        "vibration": 7.5,
        "pressure": 12.2,
        "motor_speed": 2500.0,
        "operating_hours": 6400.0,
        "lubrication_quality": 48.0,
        "cooling_efficiency": 46.0,
    }
    plan = rec_engine.recommend(
        baseline_state=stressed_state,
        target_failure_prob=0.15,
    )

    assert 0.0 <= plan["machine_health_score"] <= 100.0
    assert len(plan["root_causes"]) == 7
    assert plan["root_cause_summary"]
    rec = plan["recommended_intervention"]
    assert rec is not None
    # Non-intervenable operating_hours must never be recommended as an action
    assert "operating_hours" not in rec["interventions"]
    assert rec["predicted_failure_prob"] < rec["baseline_failure_prob"]
    assert rec["risk_reduction_pp"] > 0.0
    assert rec["action_summary"]
    assert rec["estimated_cost_usd"] > 0.0
    assert "observational" in plan["observational_vs_experimental_note"].lower()

    # Verify minimum-cost invariant across target-meeting alternatives
    meeting_alts = [a for a in plan["alternative_interventions"] if a["meets_target"]]
    if rec["meets_target"] and meeting_alts:
        assert rec["estimated_cost_usd"] <= min(a["estimated_cost_usd"] for a in meeting_alts) + 1e-6

    # Operational constraint: locking temperature & motor_speed prevents them from being recommended
    locked_plan = rec_engine.recommend(
        baseline_state=stressed_state,
        target_failure_prob=0.25,
        locked_variables=["temperature", "motor_speed"],
    )
    locked_rec = locked_plan["recommended_intervention"]
    assert locked_rec is not None
    assert "temperature" not in locked_rec["interventions"]
    assert "motor_speed" not in locked_rec["interventions"]


def test_counterfactual_analysis_and_live_demo_workflow(tmp_path) -> None:
    from backend.demo_scenario import run_live_demonstration

    db = CausalTwinDB(tmp_path / "demo.db")
    df = generate_industrial_sensor_data(n_samples=1000, seed=42, regime="mixed")
    ds_id = db.create_dataset("demo_ds", "synthetic", df)
    graph = load_or_build_graph(db, ds_id, df, algorithm="hybrid")

    sim = CausalWhatIfSimulator(df, graph)
    incident = {
        "temperature": 96.0,
        "vibration": 7.8,
        "pressure": 11.8,
        "motor_speed": 2400.0,
        "operating_hours": 5800.0,
        "lubrication_quality": 50.0,
        "cooling_efficiency": 46.0,
    }
    cf = sim.run_counterfactual_analysis(
        observed_state=incident,
        observed_failure=1,
        counterfactual_interventions={"cooling_efficiency": 86.0, "temperature": 68.0},
    )
    assert cf["counterfactual_failure_prob"] < cf["factual_failure_prob"]
    assert cf["probability_of_prevention"] > 0.3
    assert len(cf["abduced_residuals"]) == 7

    demo = run_live_demonstration(
        db=db,
        dataset_id=ds_id,
        fault_type="cooling_fouling",
        target_failure_prob=0.25,
        seed=99,
    )
    assert demo["graph_version"] >= 2
    assert demo["stage_3_risk_detection"]["failure_prob"] > demo["stage_1_healthy_baseline"]["failure_prob"]
    assert demo["stage_6_recommendation"]["recommended_intervention"] is not None
