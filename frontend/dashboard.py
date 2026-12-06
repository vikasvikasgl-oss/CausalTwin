"""Multi-page Streamlit industrial dashboard for CausalTwin."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from backend.config import API_BASE_URL, SENSOR_COLUMNS, SENSOR_SPECS
from frontend.components.api_client import BackendAPIError, CausalTwinAPIClient
from frontend.components.charts import (
    build_batch_scenarios_figure,
    build_causal_graph_figure,
    build_corr_vs_causation_figure,
    build_demo_trajectory_figure,
    build_health_gauge_figure,
    build_live_monitoring_grid_figure,
    build_root_cause_figure,
    build_telemetry_trends_figure,
    build_what_if_comparison_figure,
)
from frontend.components.panels import (
    render_abnormal_conditions_table,
    render_kpi_header,
    render_live_sensor_grid,
    render_machine_status_banner,
    render_recommendation_cards,
)


PAGES = [
    "Overview",
    "Live Monitoring",
    "Causal Graph",
    "Root Cause Analysis",
    "What-if Simulator",
    "AI Recommendations",
    "Dataset Management",
    "Demonstration Mode",
]


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "sim_result": None,
        "batch_sim_result": None,
        "cf_result": None,
        "demo_result": None,
        "last_graph_diff": None,
        "rec_plan": None,
        "inference_summary": None,
        "probe_mode": "Latest Telemetry Record",
        "last_state_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _build_state_from_sensors(state_dict: Dict[str, float]) -> Dict[str, float]:
    return {col: float(state_dict[col]) for col in SENSOR_COLUMNS if col in state_dict}


def _build_live_sensor_cards(
    active_state: Dict[str, float],
    snapshot: Dict[str, Any],
) -> list[Dict[str, Any]]:
    """Recompute sensor status cards dynamically for whichever operating point is active."""
    base_map = {s["variable"]: s for s in snapshot.get("sensors", [])}
    cards = []
    for col in SENSOR_COLUMNS:
        spec = SENSOR_SPECS[col]
        base_info = base_map.get(col, {})
        val = float(active_state.get(col, spec.nominal_mean))
        ds_mean = float(base_info.get("dataset_mean", spec.nominal_mean))
        ds_std = max(float(base_info.get("dataset_std", spec.nominal_std)), 1e-6)
        z = (val - ds_mean) / ds_std
        if spec.preferred_direction == 1:
            status = "critical" if val <= spec.critical_threshold else ("warning" if val <= spec.warning_threshold else "normal")
        else:
            status = "critical" if val >= spec.critical_threshold else ("warning" if val >= spec.warning_threshold else "normal")
        cards.append(
            {
                "variable": col,
                "display_name": spec.display_name,
                "unit": spec.unit,
                "current_value": round(val, 3),
                "dataset_mean": round(ds_mean, 3),
                "dataset_std": round(ds_std, 3),
                "z_score": round(z, 3),
                "warning_threshold": spec.warning_threshold,
                "critical_threshold": spec.critical_threshold,
                "threshold_operator": "≤" if spec.preferred_direction == 1 else "≥",
                "status": status,
                "intervenable": spec.intervenable,
            }
        )
    return cards


def render_dashboard() -> None:
    """Render the 7-page CausalTwin industrial AI dashboard connected to backend modules."""
    _init_session_state()
    client = CausalTwinAPIClient(base_url=API_BASE_URL)

    st.markdown(
        """
        <div class="ct-hero">
            <div class="ct-hero-title">CausalTwin — AI That Discovers Why a System Is Failing</div>
            <div class="ct-hero-subtitle">
                Causal Digital Twin · Root-Cause Discovery · Pearl do-Calculus What-If Simulation · Minimum-Cost Intervention Engine
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        datasets = client.list_datasets()
    except BackendAPIError as exc:
        st.error(str(exc))
        st.stop()

    # ---------------- Sidebar Navigation & Active Twin Context ----------------
    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio("Go to Page", PAGES, label_visibility="collapsed")

        st.divider()
        st.markdown("### Active Digital Twin")
        selected_ds_id = None
        if datasets:
            ds_options = {
                f"#{d['dataset_id']} · {d['name']} ({d['row_count']:,} rows)": d["dataset_id"]
                for d in datasets
            }
            chosen_label = st.selectbox("Telemetry Dataset", list(ds_options.keys()))
            selected_ds_id = ds_options[chosen_label]
        else:
            st.warning("No datasets available. Open Dataset Management to upload or generate data.")

        if selected_ds_id is not None:
            st.divider()
            st.markdown("### Machine Operating Point")
            st.session_state.probe_mode = st.radio(
                "Inspect State From",
                [
                    "Latest Telemetry Record",
                    "Most Recent Failure Record",
                    "Custom Live Adjustment",
                ],
                index=[
                    "Latest Telemetry Record",
                    "Most Recent Failure Record",
                    "Custom Live Adjustment",
                ].index(st.session_state.probe_mode)
                if st.session_state.probe_mode
                in {"Latest Telemetry Record", "Most Recent Failure Record", "Custom Live Adjustment"}
                else 0,
            )

        st.divider()
        st.caption(f"Backend Link: `{client.connection_mode}`")

    if selected_ds_id is None and page != "Dataset Management":
        st.info("Select or ingest a dataset in **Dataset Management** to begin.")
        return

    # Load live telemetry + causal graph when a dataset is active
    telem_data: Dict[str, Any] = {}
    graph_bundle: Dict[str, Any] = {}
    if selected_ds_id is not None:
        try:
            telem_data = client.get_telemetry(selected_ds_id, limit=300)
            graph_bundle = client.get_graph(selected_ds_id)
        except BackendAPIError as exc:
            st.error(str(exc))
            return

        snapshot = telem_data["snapshot"]
        graph_payload = graph_bundle["graph"]
        comparison = graph_bundle.get("correlation_vs_causation", [])
        edges_list = graph_payload.get("edges", [])
        exp_edges = sum(1 for e in edges_list if e.get("evidence_type") == "experimental")
        obs_edges = len(edges_list) - exp_edges

        # Resolve active baseline operating state strictly from real dataset records or live adjustment
        if st.session_state.probe_mode == "Most Recent Failure Record":
            active_state = _build_state_from_sensors(telem_data["latest_failure_state"])
            active_fail_prob = float(telem_data["latest_failure_prob"])
            active_health = round(max(0.0, min(100.0, (1.0 - active_fail_prob) * 100.0)), 2)
        elif st.session_state.probe_mode == "Custom Live Adjustment":
            seed_state = _build_state_from_sensors(telem_data["latest_failure_state"])
            with st.sidebar:
                with st.expander("Adjust Inspected Sensor Values", expanded=True):
                    custom_state: Dict[str, float] = {}
                    for col in SENSOR_COLUMNS:
                        spec = SENSOR_SPECS[col]
                        custom_state[col] = st.slider(
                            f"{spec.display_name} ({spec.unit})",
                            min_value=float(spec.min_bound),
                            max_value=float(spec.max_bound),
                            value=float(min(max(seed_state[col], spec.min_bound), spec.max_bound)),
                            key=f"probe_{col}",
                        )
                    active_state = custom_state
            probe_eval = client.simulate(
                dataset_id=selected_ds_id,
                baseline_state=active_state,
                interventions={},
                n_mc_samples=60,
            )
            active_fail_prob = float(probe_eval["baseline_failure_prob"])
            active_health = round(max(0.0, min(100.0, (1.0 - active_fail_prob) * 100.0)), 2)
        else:
            active_state = _build_state_from_sensors(snapshot["latest_state"])
            active_fail_prob = float(telem_data["model_failure_prob"])
            active_health = float(telem_data["model_health_score"])

        # Invalidate cached recommendations & simulations whenever dataset, graph, or active state changes
        state_sig = (
            selected_ds_id,
            graph_payload["graph_version"],
            tuple((col, round(active_state[col], 3)) for col in SENSOR_COLUMNS),
        )
        if st.session_state.last_state_sig != state_sig:
            st.session_state.last_state_sig = state_sig
            st.session_state.rec_plan = None
            st.session_state.sim_result = None
            st.session_state.batch_sim_result = None

        live_cards = _build_live_sensor_cards(active_state, snapshot)

    # =========================================================================
    # PAGE 1: OVERVIEW
    # =========================================================================
    if page == "Overview":
        render_kpi_header(
            health_score=active_health,
            failure_prob=active_fail_prob,
            graph_version=graph_payload["graph_version"],
            row_count=telem_data["summary"]["row_count"],
            exp_edges=exp_edges,
            obs_edges=obs_edges,
        )
        render_machine_status_banner(
            snapshot=snapshot,
            health_score=active_health,
            failure_prob=active_fail_prob,
            dataset_name=telem_data["summary"]["name"],
        )

        ov_c1, ov_c2 = st.columns([1.05, 1.55])
        with ov_c1:
            st.plotly_chart(build_health_gauge_figure(active_health, active_fail_prob), use_container_width=True)
        with ov_c2:
            st.subheader("Current Sensor Snapshot")
            render_live_sensor_grid(live_cards)

        if st.session_state.probe_mode != "Latest Telemetry Record":
            st.info(
                f"Active inspection mode: **{st.session_state.probe_mode}** "
                f"(Failure row #{telem_data.get('latest_failure_index', 'n/a')} · "
                f"Model Failure Risk = {active_fail_prob:.1%})."
            )

    # =========================================================================
    # PAGE 2: LIVE MONITORING
    # =========================================================================
    elif page == "Live Monitoring":
        st.subheader("Live Industrial Sensor Monitoring")
        mon_c1, mon_c2 = st.columns([1, 2])
        with mon_c1:
            window_limit = st.slider("Historical Window (Records)", min_value=50, max_value=1000, value=300, step=50)
        if window_limit != 300:
            telem_data = client.get_telemetry(selected_ds_id, limit=int(window_limit))
            snapshot = telem_data["snapshot"]

        # Highlight the 4 primary monitoring sensors (Temperature, Vibration, Pressure, Motor Speed)
        primary_keys = ["temperature", "vibration", "pressure", "motor_speed"]
        primary_cards = [s for s in snapshot["sensors"] if s["variable"] in primary_keys]
        render_live_sensor_grid(primary_cards)

        st.plotly_chart(build_live_monitoring_grid_figure(telem_data["recent_readings"]), use_container_width=True)

        st.subheader("Individual Sensor Historical Deep-Dive")
        sensor_choice = st.selectbox(
            "Inspect Any Sensor Stream",
            SENSOR_COLUMNS,
            format_func=lambda c: f"{SENSOR_SPECS[c].display_name} ({SENSOR_SPECS[c].unit})",
        )
        spec_obj = SENSOR_SPECS[sensor_choice]
        st.plotly_chart(
            build_telemetry_trends_figure(
                telem_data["recent_readings"],
                sensor_choice,
                {
                    "display_name": spec_obj.display_name,
                    "unit": spec_obj.unit,
                    "warning_threshold": spec_obj.warning_threshold,
                    "critical_threshold": spec_obj.critical_threshold,
                },
            ),
            use_container_width=True,
        )

    # =========================================================================
    # PAGE 3: CAUSAL GRAPH
    # =========================================================================
    elif page == "Causal Graph":
        st.subheader(f"Dynamic Causal Graph (v{graph_payload['graph_version']} · {graph_payload['algorithm'].upper()})")

        with st.expander("Stream New Sensor Batch & Update Causal Graph Dynamically", expanded=False):
            sc1, sc2, sc3 = st.columns([1.2, 1.0, 1.2])
            stream_regime = sc1.selectbox("Incoming Batch Regime", ["degraded", "high_stress", "mixed", "nominal"])
            stream_rows = sc2.slider("Batch Size", 100, 1000, 300, step=100)
            sc3.write("")
            if sc3.button("Stream Batch & Update DAG", type="primary", use_container_width=True):
                with st.spinner("Streaming new telemetry & updating causal graph..."):
                    try:
                        s_res = client.generate_dataset(
                            n_samples=int(stream_rows),
                            seed=int(telem_data["summary"]["row_count"]) % 10000,
                            dataset_name=telem_data["summary"]["name"],
                            failure_regime=stream_regime,
                            append_to_dataset_id=selected_ds_id,
                        )
                        st.session_state.last_graph_diff = s_res.get("graph_diff")
                        st.session_state.rec_plan = None
                        st.success(f"Updated to Graph v{s_res['graph_version']} ({s_res['total_rows']:,} total rows).")
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

        if st.session_state.last_graph_diff:
            gd = st.session_state.last_graph_diff
            st.info(
                f"Latest Dynamic Graph Diff — Added: {gd.get('added_edges') or 'none'} | "
                f"Removed: {gd.get('removed_edges') or 'none'} | "
                f"Strengthened: {len(gd.get('strengthened_edges', []))} | Weakened: {len(gd.get('weakened_edges', []))}"
            )

        st.plotly_chart(build_causal_graph_figure(graph_payload), use_container_width=True)
        st.caption(f"Graph Status: {graph_payload.get('notes', '')}")

        g_c1, g_c2 = st.columns([1.15, 1.0])
        with g_c1:
            st.plotly_chart(build_corr_vs_causation_figure(comparison), use_container_width=True)
        with g_c2:
            st.subheader("Discovered Causal Edges & Confidence")
            if edges_list:
                edge_df = pd.DataFrame(edges_list)[
                    ["source", "target", "weight", "confidence", "p_value", "evidence_type"]
                ]
                st.dataframe(edge_df, use_container_width=True, hide_index=True)

        benchmark = graph_bundle.get("ground_truth_benchmark")
        if benchmark:
            st.subheader("Causal Discovery Confidence & Benchmark Metrics")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Directed Precision", f"{benchmark['directed_precision']:.1%}")
            b2.metric("Directed Recall", f"{benchmark['directed_recall']:.1%}")
            b3.metric("Skeleton F1", f"{benchmark['skeleton_f1']:.1%}")
            b4.metric("Structural Hamming Dist (SHD)", str(benchmark["structural_hamming_distance"]))

        temporal_links = graph_bundle.get("temporal_relationships", [])
        if temporal_links:
            with st.expander("Temporal Lag Precedence (t-1 -> t)", expanded=False):
                st.dataframe(pd.DataFrame(temporal_links), use_container_width=True, hide_index=True)

        assumptions = graph_bundle.get("assumptions")
        if assumptions:
            with st.expander("Modeling Assumptions & Causal Discovery Limitations", expanded=False):
                for k, v in assumptions.items():
                    st.markdown(f"- **{k.replace('_', ' ').title()}**: {v}")

        history = graph_bundle.get("history", [])
        if history:
            with st.expander("Causal Graph Version History", expanded=False):
                st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 4: ROOT CAUSE ANALYSIS
    # =========================================================================
    elif page == "Root Cause Analysis":
        st.subheader("Detected Abnormal Conditions (Inspected Operating Point)")
        render_abnormal_conditions_table(active_state, snapshot)

        if st.button("Run Counterfactual Root-Cause & Evidence Analysis", type="primary"):
            with st.spinner("Computing counterfactual causal attributions & DoWhy/EconML evidence..."):
                try:
                    st.session_state.rec_plan = client.recommend(
                        dataset_id=selected_ds_id,
                        baseline_state=active_state,
                        target_failure_prob=0.25,
                    )
                    st.session_state.inference_summary = client.get_inference(selected_ds_id, run_refutation=True)
                except BackendAPIError as exc:
                    st.error(str(exc))

        if st.session_state.rec_plan is None:
            with st.spinner("Computing initial root-cause attribution from live data..."):
                try:
                    st.session_state.rec_plan = client.recommend(
                        dataset_id=selected_ds_id,
                        baseline_state=active_state,
                        target_failure_prob=0.25,
                    )
                except BackendAPIError as exc:
                    st.error(str(exc))

        plan = st.session_state.rec_plan
        if plan:
            st.subheader("Potential Root Causes & Causal Paths")
            st.info(f"**Primary Diagnosis:** {plan.get('root_cause_summary', '')}")
            st.plotly_chart(build_root_cause_figure(plan["root_causes"]), use_container_width=True)

            rc_rows = [
                {
                    "Rank": idx + 1,
                    "Sensor": r["display_name"],
                    "Current": r["current_value"],
                    "Nominal": r["nominal_mean"],
                    "Causal Risk Share": f"{r['share_pct']:.1f}%",
                    "Counterfactual ΔP": f"-{r['causal_contribution']:.3f}",
                    "Path Confidence": f"{r.get('path_confidence', 0.0):.0%}",
                    "Evidence Score": r.get("evidence_score", r["causal_contribution"]),
                    "Supporting Evidence": r.get("supporting_evidence", ""),
                    "Controllable": "Yes" if r["is_intervenable"] else "No",
                    "Causal Path to Failure": " → ".join(r["path_to_failure"]) if r["path_to_failure"] else "None",
                }
                for idx, r in enumerate(plan["root_causes"])
            ]
            st.dataframe(pd.DataFrame(rc_rows), use_container_width=True, hide_index=True)

            st.subheader("Confidence Layer: Uncertainty, Refutations & Assumptions")
            cs = plan.get("confidence_summary", {})
            if cs:
                st.caption(cs.get("provenance_note", ""))
                e1, e2, e3 = st.columns(3)
                e1.metric("Avg DAG Edge Confidence", f"{cs.get('average_edge_confidence', 0.0):.0%}")
                e2.metric("DoWhy Refutations Passed", f"{cs.get('refutations_passed', 0)} / {cs.get('refutations_tested', 0)}")
                e3.metric("Experimental / Observational Edges", f"{cs.get('experimental_edges', 0)} / {cs.get('observational_edges', 0)}")
                if cs.get("refutation_checks"):
                    ref_rows = [
                        {
                            "Sensor": var,
                            "ATE (per unit)": info["ate_per_unit"],
                            "95% CI": f"[{info['ci_lower']:.5f}, {info['ci_upper']:.5f}]",
                            "Refutation Passed": "Yes" if info["refutation_passed"] else "Flagged",
                            "Evidence": info["evidence_type"].title(),
                            "Details": info["refutation_details"],
                        }
                        for var, info in cs["refutation_checks"].items()
                    ]
                    st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)

                with st.expander("Model Assumptions & Scientific Limitations", expanded=False):
                    for a_txt in cs.get("assumptions", []):
                        st.markdown(f"- **Assumption:** {a_txt}")
                    for l_txt in cs.get("limitations", []):
                        st.markdown(f"- **Limitation:** {l_txt}")

        if comparison:
            with st.expander("Correlation vs. Causation Breakdown (Avoiding Spurious Attribution)", expanded=False):
                st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)

        with st.expander("Log Experimentally Validated Field Intervention", expanded=False):
            with st.form("exp_validation_form"):
                f_c1, f_c2, f_c3, f_c4 = st.columns(4)
                iv_opts = [c for c in SENSOR_COLUMNS if SENSOR_SPECS[c].intervenable]
                exp_var = f_c1.selectbox("Intervened Sensor", iv_opts)
                exp_base = f_c2.number_input("Baseline Value", value=float(active_state[exp_var]))
                exp_new = f_c3.number_input("Intervened Value", value=float(SENSOR_SPECS[exp_var].nominal_mean))
                exp_delta = f_c4.number_input("Observed Failure Δ Prob", value=-0.20, min_value=-1.0, max_value=1.0, step=0.05)
                exp_notes = st.text_input("Validation Notes", value="Controlled field validation trial")
                if st.form_submit_button("Record Experimental Validation"):
                    try:
                        res = client.validate_intervention(
                            dataset_id=selected_ds_id,
                            source_variable=exp_var,
                            baseline_value=float(exp_base),
                            intervened_value=float(exp_new),
                            observed_failure_delta=float(exp_delta),
                            notes=exp_notes,
                        )
                        st.session_state.rec_plan = None
                        st.success(f"{res['message']} (Graph v{res['graph_version']})")
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

    # =========================================================================
    # PAGE 5: WHAT-IF SIMULATOR
    # =========================================================================
    elif page == "What-if Simulator":
        st.subheader("Structural Causal Model What-If Simulator")
        st.caption(
            "Simulate Pearl do(X = x') interventions. Incoming edges to intervened sensors are severed, "
            "upstream variables remain fixed at baseline, and downstream effects propagate along the causal DAG."
        )

        m_c1, m_c2 = st.columns([1.2, 1.8])
        with m_c1:
            iv_mode = st.radio("Input Mode", ["Percentage Shift (%)", "Absolute Setpoint"], horizontal=True)
        with m_c2:
            st.write("")
            if st.button("Compare 4 Standard Interventions (-7% Temp, -10% Vib, +15% Cooling, +10% Lube)", use_container_width=True):
                with st.spinner("Running SCM do-calculus across all 4 scenarios..."):
                    try:
                        st.session_state.batch_sim_result = client.simulate_batch(
                            dataset_id=selected_ds_id,
                            baseline_state=active_state,
                            scenarios=[
                                {"name": "1. Reduce Temperature (-7%)", "interventions_pct": {"temperature": -7.0}},
                                {"name": "2. Reduce Vibration (-10%)", "interventions_pct": {"vibration": -10.0}},
                                {"name": "3. Increase Cooling Eff. (+15%)", "interventions_pct": {"cooling_efficiency": 15.0}},
                                {"name": "4. Improve Lubrication (+10%)", "interventions_pct": {"lubrication_quality": 10.0}},
                            ],
                        )
                    except BackendAPIError as exc:
                        st.error(str(exc))

        if st.session_state.batch_sim_result:
            batch_res = st.session_state.batch_sim_result
            st.plotly_chart(build_batch_scenarios_figure(batch_res), use_container_width=True)
            batch_rows = [
                {
                    "Scenario": sc["scenario_name"],
                    "Baseline Risk": f"{sc['baseline_failure_prob']:.1%}",
                    "New Failure Prob": f"{sc['post_intervention_failure_prob']:.1%}",
                    "Causal Effect (ΔP)": f"{sc['estimated_causal_effect']:+.4f}",
                    "Risk % Change": f"{sc['failure_prob_pct_change']:+.1f}%",
                    "95% CI": f"[{sc['ci_lower']:.1%}, {sc['ci_upper']:.1%}]",
                    "Downstream Shifts": ", ".join(f"{k}: {v}" for k, v in sc["downstream_changes"].items()) or "Direct to failure only",
                    "Evidence": sc["evidence_status"],
                }
                for sc in batch_res["scenarios"]
            ]
            st.dataframe(pd.DataFrame(batch_rows), use_container_width=True, hide_index=True)
            st.divider()

        intervenable_cols = [c for c in SENSOR_COLUMNS if SENSOR_SPECS[c].intervenable]
        selected_interventions: Dict[str, float] = {}
        selected_pcts: Dict[str, float] = {}
        for start in range(0, len(intervenable_cols), 3):
            chunk = intervenable_cols[start : start + 3]
            slider_cols = st.columns(3)
            for widget_col, var in zip(slider_cols, chunk):
                spec = SENSOR_SPECS[var]
                base_v = float(active_state[var])
                with widget_col:
                    apply_iv = st.checkbox(
                        f"Intervene: {spec.display_name}",
                        value=(var in {"temperature", "cooling_efficiency"}),
                        key=f"chk_{var}",
                    )
                    if iv_mode == "Percentage Shift (%)":
                        default_pct = 15.0 if spec.preferred_direction == 1 else -7.0
                        pct_val = st.slider(
                            f"{spec.display_name} (% change)",
                            min_value=-40.0,
                            max_value=40.0,
                            value=float(default_pct if apply_iv else 0.0),
                            step=1.0,
                            key=f"pct_{var}",
                        )
                        if apply_iv:
                            selected_pcts[var] = float(pct_val)
                    else:
                        default_cf = (
                            min(spec.max_bound, max(base_v, spec.nominal_mean))
                            if spec.preferred_direction == 1
                            else max(spec.min_bound, min(base_v, base_v * 0.90))
                        )
                        new_val = st.slider(
                            f"{spec.display_name} ({spec.unit})",
                            min_value=float(spec.min_bound),
                            max_value=float(spec.max_bound),
                            value=float(min(max(default_cf if apply_iv else base_v, spec.min_bound), spec.max_bound)),
                            key=f"sld_{var}",
                        )
                        if apply_iv:
                            selected_interventions[var] = float(new_val)

        sim_c1, sim_c2 = st.columns([1.0, 2.0])
        auto_sim = sim_c1.checkbox("Auto-update on slider change", value=True)
        run_sim_btn = sim_c2.button("Run Causal What-If Simulation", type="primary")
        if run_sim_btn or auto_sim:
            try:
                st.session_state.sim_result = client.simulate(
                    dataset_id=selected_ds_id,
                    baseline_state=active_state,
                    interventions=selected_interventions,
                    interventions_pct=selected_pcts,
                    n_mc_samples=250,
                )
            except BackendAPIError as exc:
                st.error(str(exc))

        sim_res = st.session_state.sim_result
        if sim_res:
            for w in sim_res.get("warnings", []):
                st.warning(w)
            ev_badge_cls = "ct-badge-exp" if sim_res["evidence_type"] == "experimental_calibrated" else "ct-badge-obs"
            st.markdown(f'<span class="ct-badge {ev_badge_cls}">{sim_res["evidence_status"]}</span>', unsafe_allow_html=True)
            s_c1, s_c2 = st.columns([1.0, 1.35])
            with s_c1:
                st.plotly_chart(build_what_if_comparison_figure(sim_res), use_container_width=True)
                st.metric(
                    "Estimated Causal Risk Change",
                    f"{sim_res['failure_prob_pct_change']:+.1f}%",
                    delta=f"ΔP = {sim_res['estimated_causal_effect']:+.4f}",
                    delta_color="inverse",
                )
            with s_c2:
                st.subheader("Before-and-After Sensor Propagation")
                eff_df = pd.DataFrame(sim_res["downstream_effects"])[
                    [
                        "display_name",
                        "unit",
                        "baseline_value",
                        "intervened_value",
                        "delta",
                        "pct_change",
                        "was_directly_intervened",
                        "affected_by_intervention",
                    ]
                ]
                st.dataframe(eff_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Retrospective Counterfactual Analysis (What Would Have Happened If...)")
        st.caption(
            "Uses Pearl's 3-step Counterfactual algorithm (Abduction → Action → Prediction) on an observed "
            "failure incident to estimate whether an earlier intervention would have prevented the failure."
        )
        if st.button("Run Counterfactual Analysis on Selected Intervention", use_container_width=True):
            try:
                st.session_state.cf_result = client.counterfactual(
                    dataset_id=selected_ds_id,
                    observed_state=active_state,
                    observed_failure=1,
                    counterfactual_interventions=selected_interventions,
                    counterfactual_interventions_pct=selected_pcts,
                    n_mc_samples=250,
                )
            except BackendAPIError as exc:
                st.error(str(exc))

        if st.session_state.cf_result:
            cf = st.session_state.cf_result
            st.info(cf["narrative"])
            cf1, cf2, cf3 = st.columns(3)
            cf1.metric("Factual Failure Risk", f"{cf['factual_failure_prob']:.1%}")
            cf2.metric("Counterfactual Risk", f"{cf['counterfactual_failure_prob']:.1%}", delta=f"-{cf['risk_reduction_pp']:.1f} pp")
            cf3.metric("Probability of Failure Prevention", f"{cf['probability_of_prevention']:.1%}")
            with st.expander("Abduced Incident Residuals & Counterfactual Assumptions", expanded=False):
                st.json(cf["abduced_residuals"])
                for a in cf["assumptions"]:
                    st.markdown(f"- {a}")

    # =========================================================================
    # PAGE 6: AI RECOMMENDATIONS
    # =========================================================================
    elif page == "AI Recommendations":
        st.subheader("AI Minimum-Cost Intervention Recommendations")
        r_c1, r_c2, r_c3 = st.columns([1.2, 1.1, 1.1])
        with r_c1:
            target_prob = st.slider(
                "Target Maximum Failure Probability",
                min_value=0.05,
                max_value=0.50,
                value=0.25,
                step=0.05,
                format="%.2f",
            )
        with r_c2:
            use_budget = st.checkbox("Enforce Max Budget ($)", value=False)
            max_budget = (
                st.number_input("Max Budget (USD)", min_value=10.0, max_value=1000.0, value=120.0, step=10.0)
                if use_budget
                else None
            )
        with r_c3:
            iv_candidates = [c for c in SENSOR_COLUMNS if SENSOR_SPECS[c].intervenable]
            locked_vars = st.multiselect("Operational Lock (Exclude Sensors)", iv_candidates, default=[])

        if st.button("Compute Minimum-Cost Intervention Plan", type="primary", use_container_width=True) or st.session_state.rec_plan is None:
            with st.spinner("Optimizing smallest effective intervention across causal paths..."):
                try:
                    st.session_state.rec_plan = client.recommend(
                        dataset_id=selected_ds_id,
                        baseline_state=active_state,
                        target_failure_prob=float(target_prob),
                        max_budget_usd=float(max_budget) if max_budget is not None else None,
                        locked_variables=locked_vars,
                    )
                except BackendAPIError as exc:
                    st.error(str(exc))

        if st.session_state.rec_plan:
            render_recommendation_cards(st.session_state.rec_plan)

    # =========================================================================
    # PAGE 7: DATASET MANAGEMENT
    # =========================================================================
    elif page == "Dataset Management":
        st.subheader("Dataset Management, Ingestion & Causal Discovery Execution")

        dm_c1, dm_c2 = st.columns(2)
        with dm_c1:
            st.markdown("#### Upload Telemetry CSV")
            uploaded = st.file_uploader("Select Industrial Telemetry CSV", type=["csv"])
            csv_name = st.text_input("Dataset Label", value="plant_sensor_upload")
            csv_append = st.checkbox("Append to active dataset (incremental graph update)", value=False)
            if uploaded is not None and st.button("Upload CSV & Run Discovery", type="primary", use_container_width=True):
                with st.spinner("Validating CSV, persisting to SQLite, and updating causal graph..."):
                    try:
                        res = client.upload_csv(
                            filename=uploaded.name,
                            content=uploaded.getvalue(),
                            dataset_name=csv_name,
                            append_to_dataset_id=selected_ds_id if csv_append else None,
                        )
                        st.session_state.rec_plan = None
                        st.session_state.sim_result = None
                        st.success(f"Ingested {res['total_rows']:,} rows (Graph v{res['graph_version']}).")
                        if res.get("warnings"):
                            st.info(" | ".join(res["warnings"]))
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

        with dm_c2:
            st.markdown("#### Generate Realistic SCM Telemetry")
            gen_name = st.text_input("Generated Dataset Name", value="industrial_scm_batch")
            gen_regime = st.selectbox("Operating Regime", ["mixed", "nominal", "degraded", "high_stress"])
            gen_rows = st.slider("Record Count", min_value=500, max_value=15000, value=10000, step=500)
            gen_seed = st.number_input("Seed", min_value=0, value=42, step=1)
            gen_append = st.checkbox("Append generated batch to active dataset", value=False)
            if st.button("Generate & Ingest Telemetry", use_container_width=True):
                with st.spinner("Generating SCM telemetry & updating causal twin..."):
                    try:
                        res = client.generate_dataset(
                            n_samples=int(gen_rows),
                            seed=int(gen_seed),
                            dataset_name=gen_name,
                            failure_regime=gen_regime,
                            append_to_dataset_id=selected_ds_id if gen_append else None,
                        )
                        st.session_state.rec_plan = None
                        st.session_state.sim_result = None
                        st.success(f"Generated {res['total_rows']:,} rows (Graph v{res['graph_version']}).")
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

        if selected_ds_id is not None:
            st.divider()
            st.markdown("#### Run Causal Discovery Analysis on Active Dataset")
            a_c1, a_c2, a_c3, a_c4 = st.columns([1.2, 1.0, 1.0, 1.2])
            algo = a_c1.selectbox("Algorithm", ["hybrid", "pc", "notears", "lingam"])
            alpha = a_c2.number_input("Significance α", min_value=0.005, max_value=0.20, value=0.05, step=0.01)
            n_boot = a_c3.slider("Bootstrap Resamples", 5, 30, 12)
            a_c4.write("")
            if a_c4.button("Run Causal Analysis", type="primary", use_container_width=True):
                with st.spinner(f"Executing {algo.upper()} causal discovery..."):
                    try:
                        disc = client.discover_graph(
                            dataset_id=selected_ds_id,
                            algorithm=algo,
                            alpha=float(alpha),
                            n_bootstrap=int(n_boot),
                        )
                        st.session_state.rec_plan = None
                        st.success(f"Updated Causal Graph to v{disc['graph_version']} ({len(disc['edges'])} edges).")
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

            st.divider()
            st.markdown("#### Data Preview & Descriptive Statistics")
            p_c1, p_c2 = st.columns(2)
            preview_limit = p_c1.slider("Preview Rows", 10, 500, 100, step=10)
            preview_offset = p_c2.number_input("Row Offset", min_value=0, value=0, step=50)
            try:
                preview = client.preview_dataset(selected_ds_id, limit=int(preview_limit), offset=int(preview_offset))
                st.dataframe(pd.DataFrame(preview["rows"]), use_container_width=True, hide_index=True)

                with st.expander("Dataset Descriptive Statistics", expanded=False):
                    st.dataframe(pd.DataFrame(preview["statistics"]), use_container_width=True, hide_index=True)
            except BackendAPIError as exc:
                st.error(str(exc))

    # =========================================================================
    # PAGE 8: DEMONSTRATION MODE
    # =========================================================================
    elif page == "Demonstration Mode":
        st.subheader("End-to-End CausalTwin Live Demonstration")
        st.caption(
            "Executes a full, non-hardcoded industrial failure progression using the live SQLite database, "
            "Dynamic Causal Graph, Root-Cause Ranking, What-If & Counterfactual Engines, and Minimum-Cost AI Recommender."
        )

        d_c1, d_c2, d_c3 = st.columns([1.3, 1.0, 1.2])
        demo_fault = d_c1.selectbox(
            "Select Failure Scenario to Simulate",
            ["cooling_fouling", "lubrication_starvation", "overspeed_surge"],
            format_func=lambda x: {
                "cooling_fouling": "Cooling System Fouling (Thermal Runaway)",
                "lubrication_starvation": "Lubrication Starvation (Bearing Vibration)",
                "overspeed_surge": "Motor Overspeed & Overpressure Surge",
            }[x],
        )
        demo_target = d_c2.slider("Target Failure Risk Limit", 0.05, 0.40, 0.20, step=0.05)
        d_c3.write("")
        if d_c3.button("Run Complete Live Demonstration", type="primary", use_container_width=True):
            with st.spinner("Streaming fault episode, updating causal DAG, running counterfactuals & optimizing..."):
                try:
                    st.session_state.demo_result = client.run_demo(
                        dataset_id=selected_ds_id,
                        fault_type=demo_fault,
                        target_failure_prob=float(demo_target),
                    )
                    st.session_state.rec_plan = None
                except BackendAPIError as exc:
                    st.error(str(exc))

        demo = st.session_state.demo_result
        if demo:
            s1 = demo["stage_1_healthy_baseline"]
            s3 = demo["stage_3_risk_detection"]
            st.markdown("#### Stage 1–3: Abnormal Condition Progression & Escalated Risk Detection")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Initial Healthy Risk", f"{s1['failure_prob']:.1%}", f"Health {s1['health_score']:.1f}")
            m2.metric("Peak Fault Failure Risk", f"{s3['failure_prob']:.1%}", delta=f"+{(s3['failure_prob'] - s1['failure_prob'])*100:.1f} pp", delta_color="inverse")
            m3.metric("Updated Causal Graph", f"v{demo['graph_version']}", f"{demo['total_rows_after_stream']:,} rows")
            gd = demo.get("graph_diff", {})
            m4.metric("Dynamic Graph Changes", str(gd.get("total_structural_changes", 0)), f"+{len(gd.get('added_edges', []))} / -{len(gd.get('removed_edges', []))}")

            st.plotly_chart(build_demo_trajectory_figure(demo["stage_2_degradation_stream"]["trajectory"]), use_container_width=True)

            st.markdown("#### Stage 4: Causal Root-Cause Ranking & Supporting Evidence")
            rc_stage = demo["stage_4_root_cause_ranking"]
            st.info(f"**Diagnosed Root Cause:** {rc_stage['root_cause_summary']}")
            st.plotly_chart(build_root_cause_figure(rc_stage["root_causes"]), use_container_width=True)

            st.markdown("#### Stage 5: Prospective What-If Testing & Retrospective Counterfactual")
            cf = demo["stage_5_what_if_and_counterfactual"]["counterfactual"]
            st.success(f"**Counterfactual Insight:** {cf['narrative']}")
            st.plotly_chart(build_batch_scenarios_figure(demo["stage_5_what_if_and_counterfactual"]["what_if_batch"]), use_container_width=True)

            st.markdown("#### Stage 6: Minimum-Cost AI Recommendation & Baseline vs. Intervention Outcome")
            rec_stage = demo["stage_6_recommendation"]
            render_recommendation_cards(
                {
                    "root_cause_summary": rc_stage["root_cause_summary"],
                    "recommended_intervention": rec_stage["recommended_intervention"],
                    "alternative_interventions": rec_stage["alternative_interventions"],
                }
            )
            if rec_stage["recommended_intervention"]:
                r_best = rec_stage["recommended_intervention"]
                st.plotly_chart(
                    build_what_if_comparison_figure(
                        {
                            "baseline_failure_prob": r_best["baseline_failure_prob"],
                            "post_intervention_failure_prob": r_best["predicted_failure_prob"],
                            "failure_prob_ci_lower": r_best["ci_lower"],
                            "failure_prob_ci_upper": r_best["ci_upper"],
                        }
                    ),
                    use_container_width=True,
                )
