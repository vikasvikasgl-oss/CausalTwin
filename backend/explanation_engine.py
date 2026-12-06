"""Confidence interval, refutation summary, and plain-language causal XAI generator."""

from __future__ import annotations

from typing import Any, Dict, List

from backend.causal_graph import DynamicCausalGraph
from backend.causal_inference import CausalInferenceEngine
from backend.config import SENSOR_SPECS


def build_plain_language_explanation(
    candidate: Dict[str, Any],
    causal_graph: DynamicCausalGraph,
    root_causes: List[Dict[str, Any]],
    alternatives: List[Dict[str, Any]] | None = None,
) -> str:
    """Generate a plain-language explanation describing *why* an intervention is recommended."""
    interventions = candidate["interventions"]
    pct_changes = candidate.get("pct_changes", {})
    deltas = candidate["deltas"]

    action_phrases: List[str] = []
    for var, target_val in interventions.items():
        spec = SENSOR_SPECS[var]
        pct = abs(float(pct_changes.get(var, 0.0)))
        delta_val = deltas[var]
        verb = "increasing" if delta_val > 0 else "reducing"
        paths = causal_graph.get_paths_to_failure(var)
        if paths:
            shortest = min(paths, key=len)
            if len(shortest) == 2:
                effect_chain = f"which directly relieves stress driving machine failure"
            else:
                intermediates = " and ".join(SENSOR_SPECS[n].display_name for n in shortest[1:-1])
                effect_chain = f"which lowers downstream stress on {intermediates} before reaching machine failure"
        else:
            effect_chain = "within the machine operating envelope"
        action_phrases.append(
            f"{verb} {spec.display_name} by {pct:.1f}% (to {target_val:.2f} {spec.unit}), {effect_chain}"
        )

    top_rc = root_causes[0]["display_name"] if root_causes else "primary sensor stress"
    evidence_label = (
        "field-validated experimental trials"
        if candidate["evidence_type"] == "experimental"
        else "passive observational telemetry (assuming no unmeasured confounders reverse the link)"
    )

    contrast_note = ""
    if alternatives:
        costlier = [a for a in alternatives if a.get("meets_target") and a["estimated_cost_usd"] > candidate["estimated_cost_usd"] + 2.0]
        if costlier:
            alt = costlier[0]
            contrast_note = (
                f" This saves ${alt['estimated_cost_usd'] - candidate['estimated_cost_usd']:.2f} compared to "
                f"alternative [{alt.get('action_summary', 'secondary option')}]."
            )

    risk_pp = candidate.get("risk_reduction_pp", candidate["risk_reduction_abs"] * 100.0)
    return (
        f"Because {top_rc} is a leading driver of elevated risk, "
        f"{' and '.join(action_phrases)}. "
        f"This reduces failure probability from {candidate['baseline_failure_prob']:.1%} to "
        f"{candidate['predicted_failure_prob']:.1%} (-{risk_pp:.1f} percentage points; "
        f"95% CI [{candidate['ci_lower']:.1%}, {candidate['ci_upper']:.1%}]) at an estimated cost of "
        f"${candidate['estimated_cost_usd']:.2f}.{contrast_note} "
        f"Estimate is derived from the fitted Structural Causal Model using {evidence_label}."
    )


def build_intervention_explanation(
    candidate: Dict[str, Any],
    causal_graph: DynamicCausalGraph,
    root_causes: List[Dict[str, Any]],
) -> str:
    """Backward-compatible wrapper returning the plain-language causal explanation."""
    return build_plain_language_explanation(candidate, causal_graph, root_causes)


def build_confidence_and_provenance_summary(
    causal_graph: DynamicCausalGraph,
    inference_engine: CausalInferenceEngine,
    intervenable_vars: List[str],
    experimental_logs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize statistical edge confidence, DoWhy refutation checks, assumptions, and provenance."""
    edges = causal_graph.edges_list()
    avg_edge_conf = (
        sum(float(e["confidence"]) for e in edges) / len(edges)
        if edges
        else 0.0
    )
    exp_edge_count = sum(1 for e in edges if e.get("evidence_type") == "experimental")
    obs_edge_count = len(edges) - exp_edge_count

    refutation_results: Dict[str, Any] = {}
    passed_count = 0
    tested_count = 0
    vars_with_paths = [v for v in intervenable_vars if causal_graph.get_paths_to_failure(v)]
    for idx, var in enumerate(vars_with_paths):
        eff = inference_engine.estimate_treatment_effect(var, run_refutation=(idx < 2))
        if idx < 2:
            tested_count += 1
            if eff["refutation_passed"]:
                passed_count += 1
        refutation_results[var] = {
            "ate_per_unit": eff["ate_per_unit"],
            "ci_lower": eff["ci_lower_per_unit"],
            "ci_upper": eff["ci_upper_per_unit"],
            "refutation_passed": eff["refutation_passed"],
            "refutation_details": eff["refutation_details"],
            "evidence_type": eff["evidence_type"],
        }

    provenance_note = (
        f"Graph contains {obs_edge_count} observational edge(s) discovered from passive telemetry "
        f"(subject to causal sufficiency / no hidden confounding) and {exp_edge_count} "
        f"experimentally validated edge(s) confirmed via {len(experimental_logs)} logged intervention(s)."
    )

    return {
        "graph_version": causal_graph.version,
        "average_edge_confidence": round(avg_edge_conf, 4),
        "observational_edges": obs_edge_count,
        "experimental_edges": exp_edge_count,
        "refutations_passed": passed_count,
        "refutations_tested": tested_count,
        "refutation_checks": refutation_results,
        "provenance_note": provenance_note,
        "assumptions": [
            "Causal Sufficiency: assumes key confounders are measured (latent ambient demand and maintenance backlog can bias purely observational edges).",
            "Acyclicity & Faithfulness: instantaneous feedback within 5-minute intervals is represented as a DAG ordered by physical precedence.",
            "Linear/Smooth Structural Equations: counterfactual propagation assumes local additivity of sensor noise.",
        ],
        "limitations": [
            "Observational estimates do not substitute for controlled field trials unless experimentally validated.",
            "Extreme extrapolations far outside historical sensor ranges carry wider uncertainty.",
        ],
    }
