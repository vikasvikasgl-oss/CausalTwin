"""End-to-end integration tests for the FastAPI CausalTwin backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.data_generator import generate_industrial_sensor_data
from backend.main import create_app


def test_full_api_workflow(tmp_path) -> None:
    app = create_app(db_path=str(tmp_path / "api_test.db"), bootstrap_default=True)
    with TestClient(app) as client:
        # 1. Health & bootstrapped dataset
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["datasets_count"] == 1
        ds_id = h_json["default_dataset_id"]

        # 2. Telemetry & Preview endpoints
        telem = client.get(f"/api/datasets/{ds_id}/telemetry")
        assert telem.status_code == 200
        t_json = telem.json()
        assert 0.0 <= t_json["model_health_score"] <= 100.0
        assert "latest_failure_state" in t_json
        assert 0.0 <= t_json["latest_failure_prob"] <= 1.0
        latest_state = t_json["snapshot"]["latest_state"]

        prev = client.get(f"/api/datasets/{ds_id}/preview?limit=25&offset=0")
        assert prev.status_code == 200
        p_json = prev.json()
        assert len(p_json["rows"]) == 25
        assert len(p_json["statistics"]) >= 5

        # 3. Causal graph & correlation vs causation
        graph_resp = client.get(f"/api/datasets/{ds_id}/graph")
        assert graph_resp.status_code == 200
        g_json = graph_resp.json()
        assert len(g_json["graph"]["edges"]) >= 3
        assert len(g_json["correlation_vs_causation"]) == 7

        # 4. What-if simulation on stressed state
        stressed = {
            "temperature": 98.0,
            "vibration": 7.6,
            "pressure": 12.2,
            "motor_speed": 2550.0,
            "operating_hours": 6200.0,
            "lubrication_quality": 48.0,
            "cooling_efficiency": 45.0,
        }
        sim_resp = client.post(
            "/api/simulate",
            json={
                "dataset_id": ds_id,
                "baseline_state": stressed,
                "interventions": {"temperature": 66.0, "vibration": 3.0},
                "n_mc_samples": 120,
            },
        )
        assert sim_resp.status_code == 200
        sim_json = sim_resp.json()
        assert sim_json["post_intervention_failure_prob"] < sim_json["baseline_failure_prob"]
        assert "evidence_status" in sim_json

        batch_resp = client.post(
            "/api/simulate/batch",
            json={
                "dataset_id": ds_id,
                "baseline_state": stressed,
                "scenarios": [
                    {"name": "Temp -7%", "interventions_pct": {"temperature": -7.0}},
                    {"name": "Vib -10%", "interventions_pct": {"vibration": -10.0}},
                    {"name": "Cooling +15%", "interventions_pct": {"cooling_efficiency": 15.0}},
                    {"name": "Lube +10%", "interventions_pct": {"lubrication_quality": 10.0}},
                ],
            },
        )
        assert batch_resp.status_code == 200
        assert len(batch_resp.json()["scenarios"]) == 4

        # 5. Intervention recommendation engine
        rec_resp = client.post(
            "/api/recommend",
            json={
                "dataset_id": ds_id,
                "baseline_state": stressed,
                "target_failure_prob": 0.15,
            },
        )
        assert rec_resp.status_code == 200
        rec_json = rec_resp.json()
        assert rec_json["recommended_intervention"] is not None
        assert "operating_hours" not in rec_json["recommended_intervention"]["interventions"]

        # 6. CSV Upload & incremental graph update
        new_df = generate_industrial_sensor_data(n_samples=120, seed=99, regime="degraded")
        csv_bytes = new_df.to_csv(index=False).encode("utf-8")
        up_resp = client.post(
            "/api/datasets/upload",
            files={"file": ("degraded_batch.csv", csv_bytes, "text/csv")},
            data={"dataset_name": "degraded_batch", "append_to_dataset_id": str(ds_id)},
        )
        assert up_resp.status_code == 200
        assert up_resp.json()["total_rows"] > len(latest_state)

        # 7. Counterfactual & Live Demonstration endpoints
        cf_resp = client.post(
            "/api/counterfactual",
            json={
                "dataset_id": ds_id,
                "observed_state": stressed,
                "observed_failure": 1,
                "counterfactual_interventions_pct": {"temperature": -15.0},
            },
        )
        assert cf_resp.status_code == 200
        assert cf_resp.json()["counterfactual_failure_prob"] < cf_resp.json()["factual_failure_prob"]

        demo_resp = client.post(
            "/api/demo/run",
            json={
                "dataset_id": ds_id,
                "fault_type": "lubrication_starvation",
                "target_failure_prob": 0.25,
            },
        )
        assert demo_resp.status_code == 200
        assert demo_resp.json()["stage_6_recommendation"]["recommended_intervention"] is not None

        # 8. Experimental validation logging
        val_resp = client.post(
            "/api/interventions/validate",
            json={
                "dataset_id": ds_id,
                "source_variable": "temperature",
                "target_variable": "machine_failure",
                "baseline_value": 98.0,
                "intervened_value": 68.0,
                "observed_failure_delta": -0.25,
                "notes": "Cooling valve test",
            },
        )
        assert val_resp.status_code == 200
        assert val_resp.json()["log_id"] >= 1
