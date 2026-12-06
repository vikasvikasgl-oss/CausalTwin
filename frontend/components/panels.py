"""Reusable Streamlit dashboard panels and KPI/explanation cards."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st


def render_machine_status_banner(
    snapshot: Dict[str, Any],
    health_score: float,
    failure_prob: float,
    dataset_name: str,
) -> None:
    """Render an operational machine status summary banner computed from live telemetry."""
    abnormal = [s for s in snapshot["sensors"] if s["status"] != "normal"]
    critical_cnt = sum(1 for s in abnormal if s["status"] == "critical")
    warning_cnt = sum(1 for s in abnormal if s["status"] == "warning")

    if critical_cnt > 0 or failure_prob >= 0.45:
        status_title = "CRITICAL — IMMEDIATE CAUSAL INTERVENTION ADVISED"
        badge_cls = "ct-badge-critical"
    elif warning_cnt > 0 or failure_prob >= 0.20:
        status_title = "WARNING — ELEVATED DEGRADATION DETECTED"
        badge_cls = "ct-badge-warning"
    else:
        status_title = "NOMINAL — OPERATING WITHIN SAFE ENVELOPE"
        badge_cls = "ct-badge-normal"

    abnormal_names = ", ".join(f"{s['display_name']} ({s['status'].upper()})" for s in abnormal) or "None"
    st.markdown(
        f"""
        <div class="ct-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
                <div>
                    <div class="ct-kpi-label">Machine Operational Status · {dataset_name}</div>
                    <span class="ct-badge {badge_cls}" style="font-size:0.82rem;padding:0.28rem 0.75rem;">{status_title}</span>
                </div>
                <div style="text-align:right;font-size:0.84rem;color:#cbd5e1;">
                    <b>Latest Timestamp:</b> {snapshot.get('latest_timestamp', 'n/a')}<br>
                    <b>Abnormal Sensors:</b> {abnormal_names} &nbsp;|&nbsp;
                    <b>Historical Failure Rate:</b> {snapshot.get('historical_failure_rate', 0.0):.2%}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_abnormal_conditions_table(
    active_state: Dict[str, float],
    snapshot: Dict[str, Any],
) -> None:
    """Detect and display abnormal conditions for the currently inspected machine state."""
    from backend.config import SENSOR_COLUMNS, SENSOR_SPECS

    stats_by_var = {s["variable"]: s for s in snapshot.get("sensors", [])}
    rows = []
    for col in SENSOR_COLUMNS:
        spec = SENSOR_SPECS[col]
        val = float(active_state.get(col, spec.nominal_mean))
        ds_mean = float(stats_by_var.get(col, {}).get("dataset_mean", spec.nominal_mean))
        ds_std = max(float(stats_by_var.get(col, {}).get("dataset_std", spec.nominal_std)), 1e-6)
        z = (val - ds_mean) / ds_std

        if spec.preferred_direction == 1:
            severity = "CRITICAL" if val <= spec.critical_threshold else ("WARNING" if val <= spec.warning_threshold else "NORMAL")
            rule = f"Crit ≤ {spec.critical_threshold} / Warn ≤ {spec.warning_threshold}"
        else:
            severity = "CRITICAL" if val >= spec.critical_threshold else ("WARNING" if val >= spec.warning_threshold else "NORMAL")
            rule = f"Warn ≥ {spec.warning_threshold} / Crit ≥ {spec.critical_threshold}"

        rows.append(
            {
                "Sensor": spec.display_name,
                "Active Reading": f"{val:.2f} {spec.unit}",
                "Dataset Mean": f"{ds_mean:.2f} {spec.unit}",
                "Z-Score": round(z, 2),
                "Threshold Rule": rule,
                "Condition": severity,
                "Controllable": "Yes" if spec.intervenable else "No (Wear)",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_kpi_header(
    health_score: float,
    failure_prob: float,
    graph_version: int,
    row_count: int,
    exp_edges: int,
    obs_edges: int,
) -> None:
    """Render top-level Machine Health, Failure Probability, and Twin Provenance KPIs."""
    col1, col2, col3, col4 = st.columns(4)

    health_badge = "normal" if health_score >= 75 else ("warning" if health_score >= 50 else "critical")
    health_label = "Healthy" if health_score >= 75 else ("Degraded" if health_score >= 50 else "At Risk")

    prob_pct = failure_prob * 100.0
    prob_badge = "normal" if prob_pct < 15 else ("warning" if prob_pct < 35 else "critical")
    prob_label = "Low Risk" if prob_pct < 15 else ("Elevated" if prob_pct < 35 else "Critical")

    with col1:
        st.markdown(
            f"""
            <div class="ct-card">
                <div class="ct-kpi-label">Overall Machine Health</div>
                <div class="ct-kpi-value">{health_score:.1f} / 100</div>
                <div class="ct-kpi-sub"><span class="ct-badge ct-badge-{health_badge}">{health_label}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="ct-card">
                <div class="ct-kpi-label">Predicted Failure Probability</div>
                <div class="ct-kpi-value">{prob_pct:.1f}%</div>
                <div class="ct-kpi-sub"><span class="ct-badge ct-badge-{prob_badge}">{prob_label}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="ct-card">
                <div class="ct-kpi-label">Dynamic Causal Graph</div>
                <div class="ct-kpi-value">v{graph_version}</div>
                <div class="ct-kpi-sub">{row_count:,} telemetry samples ingested</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="ct-card">
                <div class="ct-kpi-label">Evidence Provenance</div>
                <div class="ct-kpi-value">{exp_edges} Exp / {obs_edges} Obs</div>
                <div class="ct-kpi-sub">
                    <span class="ct-badge ct-badge-exp">Experimental: {exp_edges}</span>
                    <span class="ct-badge ct-badge-obs">Observational: {obs_edges}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_live_sensor_grid(sensors: List[Dict[str, Any]]) -> None:
    """Render live sensor reading cards cleanly across 4-column rows."""
    for start in range(0, len(sensors), 4):
        chunk = sensors[start : start + 4]
        cols = st.columns(4)
        for col_widget, s in zip(cols, chunk):
            status = s["status"]
            badge_cls = f"ct-badge-{status}"
            iv_tag = "Controllable" if s["intervenable"] else "Historical Wear"
            op = s.get("threshold_operator", "≥")
            with col_widget:
                st.markdown(
                    f"""
                    <div class="ct-card">
                        <div class="ct-kpi-label">{s['display_name']}</div>
                        <div class="ct-kpi-value" style="font-size:1.35rem;">{s['current_value']:.2f} <span style="font-size:0.82rem;color:#94a3b8;">{s['unit']}</span></div>
                        <div class="ct-kpi-sub">
                            <span class="ct-badge {badge_cls}">{status.upper()}</span>
                            <span style="color:#94a3b8;"> z={s['z_score']:+.2f}</span><br>
                            <span style="font-size:0.72rem;color:#64748b;">{iv_tag} | Warn {op} {s['warning_threshold']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_recommendation_cards(plan: Dict[str, Any]) -> None:
    """Display the dynamic root-cause diagnosis, minimum-cost action, and ranked alternatives."""
    rec = plan.get("recommended_intervention")
    if rec is None:
        st.info("No intervention required or no controllable path found for the current state.")
        return

    ev_badge = "exp" if rec["evidence_type"] == "experimental" else "obs"
    ev_text = "Experimentally Validated" if rec["evidence_type"] == "experimental" else "Model-Based Observational SCM"
    target_met = "Target Met (Minimum Cost)" if rec["meets_target"] else "Best Achievable Within Constraints"
    rc_summary = plan.get("root_cause_summary", "Primary causal driver identified via SCM.")
    action_summary = rec.get("action_summary") or " &nbsp;|&nbsp; ".join(
        f"{var}: {val:.2f} (Δ {rec['deltas'][var]:+.2f})"
        for var, val in rec["interventions"].items()
    )
    risk_pp = rec.get("risk_reduction_pp", round(rec["risk_reduction_abs"] * 100.0, 1))

    st.markdown(
        f"""
        <div class="ct-card-highlight">
            <div class="ct-kpi-label">Minimum-Cost Effective Intervention (Rank #1 — {target_met})</div>
            <div style="margin-top:0.45rem;font-size:0.95rem;color:#e2e8f0;">
                <b>ROOT CAUSE:</b> {rc_summary}
            </div>
            <div style="margin-top:0.35rem;font-size:1.12rem;font-weight:700;color:#34d399;">
                <b>RECOMMENDED ACTION:</b> {action_summary}
            </div>
            <div style="display:flex;gap:1.6rem;flex-wrap:wrap;margin:0.65rem 0;">
                <span><b>BASELINE FAILURE RISK:</b> {rec['baseline_failure_prob']:.1%}</span>
                <span><b>PREDICTED FAILURE RISK:</b> {rec['predicted_failure_prob']:.1%}</span>
                <span><b>ESTIMATED RISK REDUCTION:</b> {risk_pp:.1f} percentage points ({rec['risk_reduction_pct']:.1f}% relative)</span>
                <span><b>95% CI:</b> [{rec['ci_lower']:.1%}, {rec['ci_upper']:.1%}]</span>
                <span><b>Est. Cost:</b> ${rec['estimated_cost_usd']:.2f}</span>
                <span><b>Effort:</b> {rec['normalized_effort']:.2f}σ</span>
            </div>
            <div style="margin-top:0.35rem;">
                <span class="ct-badge ct-badge-{ev_badge}">{ev_text}</span>
            </div>
            <p style="margin-top:0.55rem;margin-bottom:0;color:#cbd5e1;font-size:0.9rem;">
                <b>EXPLANATION:</b> {rec['explanation']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    alts = plan.get("alternative_interventions", [])
    if alts:
        st.subheader("Ranked Alternative Interventions (Effectiveness vs. Cost)")
        rows = []
        for a in alts:
            rows.append(
                {
                    "Rank": a["rank"],
                    "Action": a.get("action_summary") or ", ".join(f"{k}={v:.2f}" for k, v in a["interventions"].items()),
                    "Predicted Risk": f"{a['predicted_failure_prob']:.1%}",
                    "Risk Reduction (pp)": f"-{a.get('risk_reduction_pp', a['risk_reduction_abs']*100.0):.1f} pp",
                    "95% CI": f"[{a['ci_lower']:.1%}, {a['ci_upper']:.1%}]",
                    "Effort (σ)": round(a["normalized_effort"], 2),
                    "Est. Cost ($)": f"${a['estimated_cost_usd']:.2f}",
                    "Meets Target": "Yes" if a["meets_target"] else "No",
                    "Evidence": a["evidence_type"].title(),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
