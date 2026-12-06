"""Interactive Plotly charts for the CausalTwin Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.config import SENSOR_SPECS


# Hierarchical DAG coordinates (x = causal tier, y = vertical spread)
_NODE_POSITIONS: Dict[str, tuple[float, float]] = {
    "operating_hours": (0.0, 0.52),
    "cooling_efficiency": (0.95, 0.88),
    "lubrication_quality": (0.95, 0.50),
    "motor_speed": (0.95, 0.12),
    "temperature": (2.05, 0.78),
    "vibration": (2.05, 0.18),
    "pressure": (3.00, 0.48),
    "machine_failure": (4.00, 0.48),
}


def build_health_gauge_figure(health_score: float, failure_prob: float) -> go.Figure:
    """Render an industrial radial health gauge for the Overview page."""
    bar_color = "#22d3ee" if health_score >= 75 else ("#fbbf24" if health_score >= 50 else "#f87171")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=health_score,
            number={"suffix": " / 100", "font": {"size": 28, "color": "#f8fafc"}},
            delta={"reference": 85, "increasing": {"color": "#34d399"}, "decreasing": {"color": "#f87171"}},
            title={"text": f"Twin Health Index (Failure Risk: {failure_prob:.1%})", "font": {"size": 14, "color": "#7dd3fc"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(15, 23, 42, 0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(56, 189, 248, 0.25)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.18)"},
                    {"range": [50, 75], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [75, 100], "color": "rgba(6, 182, 212, 0.15)"},
                ],
                "threshold": {"line": {"color": "#38bdf8", "width": 3}, "thickness": 0.75, "value": 80},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        height=275,
        margin=dict(l=20, r=20, t=48, b=15),
    )
    return fig


def build_causal_graph_figure(graph_payload: Dict[str, Any]) -> go.Figure:
    """Render the dynamic causal DAG with root-cause highlighting, edge strength, and confidence."""
    nodes = graph_payload.get("nodes", [])
    edges = graph_payload.get("edges", [])
    node_map = {n["id"]: n for n in nodes}

    # Identify top root-cause contributors to highlight with glowing halo
    rc_ranked = sorted(
        [n for n in nodes if n["id"] != "machine_failure"],
        key=lambda n: float(n.get("root_cause_score", 0.0)),
        reverse=True,
    )
    top_root_ids = {n["id"] for n in rc_ranked[:2] if float(n.get("root_cause_score", 0.0)) > 0.01}

    fig = go.Figure()
    annotations: List[Dict[str, Any]] = []
    mid_x, mid_y, mid_hover, mid_colors = [], [], [], []

    for edge in edges:
        src, dst = edge["source"], edge["target"]
        if src not in _NODE_POSITIONS or dst not in _NODE_POSITIONS:
            continue
        x0, y0 = _NODE_POSITIONS[src]
        x1, y1 = _NODE_POSITIONS[dst]

        weight = float(edge.get("weight", 0.0))
        conf = float(edge.get("confidence", 0.5))
        ev_type = edge.get("evidence_type", "observational")
        color = "#22d3ee" if ev_type == "experimental" else "#38bdf8"
        if src in top_root_ids and dst == "machine_failure":
            color = "#fbbf24"
        elif weight < 0:
            color = "#60a5fa"

        width = max(1.6, min(6.5, abs(weight) * 8.0))

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=width, color=color),
                opacity=0.45 + 0.5 * conf,
                hoverinfo="none",
                showlegend=False,
            )
        )

        dx, dy = x1 - x0, y1 - y0
        dist = max(float(np.hypot(dx, dy)), 1e-6)
        shrink = 0.16 / dist
        annotations.append(
            dict(
                x=x1 - dx * shrink,
                y=y1 - dy * shrink,
                ax=x0 + dx * shrink,
                ay=y0 + dy * shrink,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.35,
                arrowwidth=max(1.5, width * 0.65),
                arrowcolor=color,
                opacity=0.88,
            )
        )

        mid_x.append((x0 + x1) / 2.0)
        mid_y.append((y0 + y1) / 2.0)
        mid_colors.append(color)
        p_val = edge.get("p_value")
        p_str = f"{p_val:.4f}" if p_val is not None else "n/a"
        mid_hover.append(
            f"<b>{src} → {dst}</b><br>"
            f"Relationship Strength (std): {weight:+.3f}<br>"
            f"Bootstrap Confidence: {conf:.0%}<br>"
            f"p-value: {p_str}<br>"
            f"Evidence: <b>{ev_type.upper()}</b>"
        )

    if mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers",
                marker=dict(size=10, color=mid_colors, line=dict(width=1, color="#060b16")),
                hovertext=mid_hover,
                hoverinfo="text",
                showlegend=False,
            )
        )

    # Outer glowing ring for highlighted root-cause nodes
    halo_x, halo_y, halo_size = [], [], []
    nx_vals, ny_vals, n_sizes, n_colors, n_text, n_hover, n_border = [], [], [], [], [], [], []
    for node_id, (x, y) in _NODE_POSITIONS.items():
        node = node_map.get(node_id, {})
        cur = node.get("current_value")
        warn = node.get("warning_threshold", 0.0)
        crit = node.get("critical_threshold", 0.0)
        rc = float(node.get("root_cause_score", 0.0))
        spec_obj = SENSOR_SPECS.get(node_id)
        pref_dir = spec_obj.preferred_direction if spec_obj else -1

        is_root = node_id in top_root_ids
        if node_id == "machine_failure":
            n_color = "#ef4444"
            size = 44
            border = "#fca5a5"
        elif is_root:
            n_color = "#f59e0b"
            size = 38 + min(12, rc * 35)
            border = "#fde68a"
            halo_x.append(x)
            halo_y.append(y)
            halo_size.append(size + 16)
        elif cur is not None and crit and ((pref_dir == -1 and cur >= crit) or (pref_dir == 1 and cur <= crit)):
            n_color = "#ef4444"
            size = 36 + min(10, rc * 30)
            border = "#f8fafc"
        elif cur is not None and warn and ((pref_dir == -1 and cur >= warn) or (pref_dir == 1 and cur <= warn)):
            n_color = "#f59e0b"
            size = 34
            border = "#f8fafc"
        elif not node.get("intervenable", True):
            n_color = "#6366f1"
            size = 32
            border = "#c7d2fe"
        else:
            n_color = "#0284c7"
            size = 32
            border = "#7dd3fc"

        nx_vals.append(x)
        ny_vals.append(y)
        n_sizes.append(size)
        n_colors.append(n_color)
        n_border.append(border)

        label = node.get("display_name", node_id)
        unit = node.get("unit", "")
        cur_str = f"{cur:.2f} {unit}" if cur is not None else ""
        root_tag = " ★ ROOT CAUSE" if is_root else ""
        n_text.append(f"<b>{label}</b>{root_tag}<br>{cur_str}" if cur_str else f"<b>{label}</b>")
        n_hover.append(
            f"<b>{label}</b> ({node_id})<br>"
            f"Current: {cur_str or 'Target Outcome'}<br>"
            f"Intervenable: {'Yes' if node.get('intervenable') else 'No'}<br>"
            f"Root-Cause Attribution (ΔP): {rc:.3f}"
        )

    if halo_x:
        fig.add_trace(
            go.Scatter(
                x=halo_x,
                y=halo_y,
                mode="markers",
                marker=dict(size=halo_size, color="rgba(245, 158, 11, 0.25)", line=dict(width=2, color="#fbbf24")),
                hoverinfo="none",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=nx_vals,
            y=ny_vals,
            mode="markers+text",
            text=n_text,
            textposition="bottom center",
            textfont=dict(color="#f8fafc", size=11.5),
            hovertext=n_hover,
            hoverinfo="text",
            marker=dict(size=n_sizes, color=n_colors, line=dict(width=2.5, color=n_border)),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="Interactive Directed Causal Graph (★ Amber Halo = Top Root Causes | Blue = Observational | Cyan = Experimental)",
            font=dict(size=13.5, color="#e2e8f0"),
        ),
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.45, 4.45]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.08, 1.08]),
        plot_bgcolor="rgba(7, 16, 34, 0.65)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=460,
        margin=dict(l=20, r=20, t=48, b=20),
    )
    return fig


def build_live_monitoring_grid_figure(readings: List[Dict[str, Any]]) -> go.Figure:
    """Render a 2x2 live monitoring grid for Temperature, Vibration, Pressure, and Motor Speed."""
    df = pd.DataFrame(readings)
    if df.empty:
        return go.Figure()

    sensors = ["temperature", "vibration", "pressure", "motor_speed"]
    titles = [f"{SENSOR_SPECS[s].display_name} ({SENSOR_SPECS[s].unit})" for s in sensors]
    fig = make_subplots(rows=2, cols=2, subplot_titles=titles, vertical_spacing=0.14, horizontal_spacing=0.08)

    fail_df = df[df["machine_failure"] == 1]
    coords = [(1, 1), (1, 2), (2, 1), (2, 2)]

    for (r, c), s in zip(coords, sensors):
        spec = SENSOR_SPECS[s]
        fig.add_trace(
            go.Scatter(
                x=df["reading_index"],
                y=df[s],
                mode="lines",
                name=spec.display_name,
                line=dict(color="#22d3ee" if r == 1 else "#38bdf8", width=2),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        if not fail_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=fail_df["reading_index"],
                    y=fail_df[s],
                    mode="markers",
                    name="Failure",
                    marker=dict(color="#f87171", size=7, symbol="x"),
                    showlegend=(r == 1 and c == 1),
                ),
                row=r,
                col=c,
            )
        fig.add_hline(y=spec.warning_threshold, line_dash="dash", line_color="#fbbf24", row=r, col=c)
        fig.add_hline(y=spec.critical_threshold, line_dash="dot", line_color="#ef4444", row=r, col=c)

    fig.update_layout(
        title="Live Telemetry Monitoring Grid (Dashed = Warning | Dotted = Critical | × = Failure)",
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=540,
        margin=dict(l=25, r=25, t=60, b=25),
    )
    return fig


def build_corr_vs_causation_figure(comparison: List[Dict[str, Any]]) -> go.Figure:
    """Compare raw Pearson correlation against direct and total causal effects."""
    df_c = pd.DataFrame(comparison)
    if df_c.empty:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Pearson Correlation (Raw)",
            x=df_c["variable"],
            y=df_c["pearson_corr_with_failure"],
            marker_color="#64748b",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Direct Causal Effect",
            x=df_c["variable"],
            y=df_c["direct_causal_effect"],
            marker_color="#38bdf8",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Total Causal Effect (Path-Summed)",
            x=df_c["variable"],
            y=df_c["total_causal_effect"],
            marker_color="#22d3ee",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Correlation vs. Causation on Machine Failure",
        yaxis_title="Standardized Association / Structural Effect",
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        margin=dict(l=20, r=20, t=55, b=25),
    )
    return fig


def build_telemetry_trends_figure(readings: List[Dict[str, Any]], sensor: str, spec: Dict[str, Any]) -> go.Figure:
    """Plot historical sensor time series with warning/critical thresholds and failure events."""
    df = pd.DataFrame(readings)
    if df.empty or sensor not in df.columns:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["reading_index"],
            y=df[sensor],
            mode="lines",
            name=spec["display_name"],
            line=dict(color="#22d3ee", width=2),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.08)",
        )
    )

    fail_df = df[df["machine_failure"] == 1]
    if not fail_df.empty:
        fig.add_trace(
            go.Scatter(
                x=fail_df["reading_index"],
                y=fail_df[sensor],
                mode="markers",
                name="Failure Event",
                marker=dict(color="#ef4444", size=8, symbol="x"),
            )
        )

    fig.add_hline(y=spec["warning_threshold"], line_dash="dash", line_color="#fbbf24", annotation_text="Warning")
    fig.add_hline(y=spec["critical_threshold"], line_dash="dot", line_color="#ef4444", annotation_text="Critical")

    fig.update_layout(
        title=f"{spec['display_name']} Historical Trend ({spec['unit']})",
        xaxis_title="Telemetry Reading Index",
        yaxis_title=spec["unit"],
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
    )
    return fig


def build_root_cause_figure(root_causes: List[Dict[str, Any]]) -> go.Figure:
    """Plot counterfactual causal contribution share (%) for each sensor."""
    df = pd.DataFrame(root_causes)
    if df.empty:
        return go.Figure()

    colors = ["#22d3ee" if iv else "#6366f1" for iv in df["is_intervenable"]]
    fig = go.Figure(
        go.Bar(
            x=df["share_pct"],
            y=df["display_name"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}% (ΔP={c:+.3f})" for v, c in zip(df["share_pct"], df["causal_contribution"])],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Counterfactual Causal Attribution (Cyan = Controllable, Indigo = Historical Wear)",
        xaxis_title="Share of Elevated Failure Risk (%)",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=320,
        margin=dict(l=20, r=20, t=48, b=25),
    )
    return fig


def build_what_if_comparison_figure(sim_result: Dict[str, Any]) -> go.Figure:
    """Compare baseline vs post-intervention failure probability with 95% confidence interval."""
    base_p = float(sim_result["baseline_failure_prob"]) * 100.0
    post_p = float(sim_result["post_intervention_failure_prob"]) * 100.0
    ci_low = float(sim_result["failure_prob_ci_lower"]) * 100.0
    ci_high = float(sim_result["failure_prob_ci_upper"]) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Baseline State", "Post-Intervention (do-calculus)"],
            y=[base_p, post_p],
            marker_color=["#ef4444" if base_p >= 25 else "#fbbf24", "#22d3ee"],
            error_y=dict(
                type="data",
                symmetric=False,
                array=[0.0, max(0.0, ci_high - post_p)],
                arrayminus=[0.0, max(0.0, post_p - ci_low)],
                color="#f8fafc",
            ),
            text=[f"{base_p:.1f}%", f"{post_p:.1f}%"],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Before vs. After Failure Probability (%)",
        yaxis_title="Failure Probability (%)",
        yaxis=dict(range=[0, max(100.0, base_p * 1.25)]),
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=330,
        margin=dict(l=20, r=20, t=45, b=25),
    )
    return fig


def build_batch_scenarios_figure(batch_result: Dict[str, Any]) -> go.Figure:
    """Compare multiple what-if scenarios side-by-side against baseline failure probability."""
    scenarios = batch_result.get("scenarios", [])
    if not scenarios:
        return go.Figure()

    base_p = float(batch_result.get("baseline_failure_prob", 0.0)) * 100.0
    names = ["Baseline"] + [s["scenario_name"] for s in scenarios]
    probs = [base_p] + [float(s["post_intervention_failure_prob"]) * 100.0 for s in scenarios]
    colors = ["#ef4444"] + ["#22d3ee" if p < base_p else "#fbbf24" for p in probs[1:]]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=probs,
            marker_color=colors,
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Multi-Scenario Causal Intervention Comparison (Failure Probability %)",
        yaxis_title="Failure Probability (%)",
        yaxis=dict(range=[0, max(100.0, base_p * 1.25)]),
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=340,
        margin=dict(l=20, r=20, t=45, b=25),
    )
    return fig


def build_demo_trajectory_figure(trajectory: List[Dict[str, Any]]) -> go.Figure:
    """Plot the progressive fault development trajectory for Demonstration Mode."""
    df = pd.DataFrame(trajectory)
    if df.empty:
        return go.Figure()

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=["Temperature (°C)", "Vibration (mm/s)", "Cooling Efficiency (%)", "Lubrication Quality (idx)"],
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )
    specs_map = [
        ((1, 1), "temperature", "#f87171"),
        ((1, 2), "vibration", "#fbbf24"),
        ((2, 1), "cooling_efficiency", "#22d3ee"),
        ((2, 2), "lubrication_quality", "#38bdf8"),
    ]
    for (r, c), col, clr in specs_map:
        fig.add_trace(
            go.Scatter(x=df["reading_index"], y=df[col], mode="lines", line=dict(color=clr, width=2.5), showlegend=False),
            row=r,
            col=c,
        )
    fig.update_layout(
        title="Stage 1–2: Progressive Machine Degradation Episode",
        plot_bgcolor="rgba(7, 16, 34, 0.55)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=430,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig
