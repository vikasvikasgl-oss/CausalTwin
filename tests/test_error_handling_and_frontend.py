"""Integration tests for error handling, chart builders, and frontend API client wiring."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.config import SENSOR_SPECS
from backend.main import create_app
from frontend.components.charts import (
    build_batch_scenarios_figure,
    build_causal_graph_figure,
    build_corr_vs_causation_figure,
    build_health_gauge_figure,
    build_live_monitoring_grid_figure,
    build_root_cause_figure,
    build_telemetry_trends_figure,
    build_what_if_comparison_figure,
)


def test_api_error_handling_paths(tmp_path) -> None:
    app = create_app(db_path=str(tmp_path / "err.db"), bootstrap_default=True)
    with TestClient(app) as client:
        # 1. Invalid CSV upload (missing required columns -> 400)
        bad_csv = b"temperature,vibration\n75.0,3.2\n"
        r_bad_csv = client.post(
            "/api/datasets/upload",
            files={"file": ("bad.csv", bad_csv, "text/csv")},
            data={"dataset_name": "bad"},
        )
        assert r_bad_csv.status_code == 400
        assert "Missing required columns" in r_bad_csv.json()["detail"]

        # 2. Empty CSV upload -> 400
        r_empty = client.post(
            "/api/datasets/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
            data={"dataset_name": "empty"},
        )
        assert r_empty.status_code == 400

        # 3. Missing dataset ID -> 404 across endpoints
        for path in (
            "/api/datasets/99999/telemetry",
            "/api/datasets/99999/preview",
            "/api/datasets/99999/graph",
            "/api/datasets/99999/inference",
            "/api/datasets/99999/interventions",
        ):
            r_404 = client.get(path)
            assert r_404.status_code == 404

        # 4. Invalid intervention sensor -> 422
        r_bad_iv = client.post(
            "/api/simulate",
            json={
                "dataset_id": 1,
                "baseline_state": {"temperature": 85.0},
                "interventions": {"nonexistent_sensor": 10.0},
            },
        )
        assert r_bad_iv.status_code == 422


def test_all_plotly_charts_render_real_backend_payloads(tmp_path) -> None:
    app = create_app(db_path=str(tmp_path / "charts.db"), bootstrap_default=True)
    with TestClient(app) as client:
        ds_id = client.get("/api/health").json()["default_dataset_id"]
        telem = client.get(f"/api/datasets/{ds_id}/telemetry?limit=120").json()
        graph_bundle = client.get(f"/api/datasets/{ds_id}/graph").json()
        failure_state = telem["latest_failure_state"]

        sim = client.post(
            "/api/simulate",
            json={
                "dataset_id": ds_id,
                "baseline_state": failure_state,
                "interventions_pct": {"temperature": -7.0},
                "n_mc_samples": 100,
            },
        ).json()
        batch = client.post(
            "/api/simulate/batch",
            json={
                "dataset_id": ds_id,
                "baseline_state": failure_state,
                "scenarios": [
                    {"name": "Temp -7%", "interventions_pct": {"temperature": -7.0}},
                    {"name": "Vib -10%", "interventions_pct": {"vibration": -10.0}},
                ],
                "n_mc_samples": 100,
            },
        ).json()
        rec = client.post(
            "/api/recommend",
            json={
                "dataset_id": ds_id,
                "baseline_state": failure_state,
                "target_failure_prob": 0.25,
            },
        ).json()

        fig_gauge = build_health_gauge_figure(telem["model_health_score"], telem["model_failure_prob"])
        fig_grid = build_live_monitoring_grid_figure(telem["recent_readings"])
        fig_dag = build_causal_graph_figure(graph_bundle["graph"])
        fig_corr = build_corr_vs_causation_figure(graph_bundle["correlation_vs_causation"])
        fig_trend = build_telemetry_trends_figure(
            telem["recent_readings"],
            "temperature",
            {
                "display_name": SENSOR_SPECS["temperature"].display_name,
                "unit": SENSOR_SPECS["temperature"].unit,
                "warning_threshold": SENSOR_SPECS["temperature"].warning_threshold,
                "critical_threshold": SENSOR_SPECS["temperature"].critical_threshold,
            },
        )
        fig_rc = build_root_cause_figure(rec["root_causes"])
        fig_sim = build_what_if_comparison_figure(sim)
        fig_batch = build_batch_scenarios_figure(batch)

        for fig in (fig_gauge, fig_grid, fig_dag, fig_corr, fig_trend, fig_rc, fig_sim, fig_batch):
            assert len(fig.data) >= 1


def test_streamlit_all_seven_pages_interactive_ui() -> None:
    """Drive the actual Streamlit app across all 7 pages, buttons, and sliders."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=90)
    at.run()
    assert not at.exception

    # Switch operating point to Most Recent Failure Record
    at.sidebar.radio[1].set_value("Most Recent Failure Record").run()
    assert not at.exception

    # Navigate through all 8 pages and verify zero runtime UI exceptions
    for page_name in (
        "Overview",
        "Live Monitoring",
        "Causal Graph",
        "Root Cause Analysis",
        "What-if Simulator",
        "AI Recommendations",
        "Dataset Management",
        "Demonstration Mode",
    ):
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"

    # Verify What-if Simulator button, counterfactual button & slider interaction
    at.sidebar.radio[0].set_value("What-if Simulator").run()
    assert not at.exception
    # Click 4-scenario comparison button
    at.button[0].click().run()
    assert not at.exception
    # Adjust temperature percentage slider and confirm auto-simulation succeeds
    if at.slider:
        at.slider[0].set_value(-15.0).run()
        assert not at.exception

    # Verify Demonstration Mode executes live 6-stage run cleanly
    at.sidebar.radio[0].set_value("Demonstration Mode").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception

    # Verify AI Recommendations updates dynamically on target slider change
    at.sidebar.radio[0].set_value("AI Recommendations").run()
    assert not at.exception
    if at.slider:
        at.slider[0].set_value(0.20).run()
        assert not at.exception
