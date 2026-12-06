"""Root-cause attribution and minimum-cost effective intervention recommendation engine."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.causal_graph import DynamicCausalGraph
from backend.causal_inference import CausalInferenceEngine
from backend.config import DEFAULT_TARGET_FAILURE_PROB, SENSOR_COLUMNS, SENSOR_SPECS
from backend.explanation_engine import (
    build_confidence_and_provenance_summary,
    build_plain_language_explanation,
)
from backend.what_if_simulator import CausalWhatIfSimulator


# Operational safety limits: max single-step relative shift allowed per live intervention
MAX_OPERATIONAL_STEP_PCT: Dict[str, float] = {
    "motor_speed": 35.0,          # VFD throttle capped to avoid stalling production line
    "temperature": 40.0,          # Auxiliary cooling ramp limit
    "vibration": 55.0,            # Dynamic balancing / damping limit
    "pressure": 45.0,             # Relief valve / regulator limit
    "lubrication_quality": 85.0,  # Oil top-up / filtration recovery bound
    "cooling_efficiency": 90.0,   # Chiller / heat-exchanger flush bound
}


class InterventionRecommendationEngine:
    """Identifies causal root causes and recommends the minimum-cost effective intervention."""

    def __init__(
        self,
        df: pd.DataFrame,
        causal_graph: DynamicCausalGraph,
        simulator: Optional[CausalWhatIfSimulator] = None,
        inference_engine: Optional[CausalInferenceEngine] = None,
    ) -> None:
        self.df = df
        self.causal_graph = causal_graph
        self.simulator = simulator or CausalWhatIfSimulator(df, causal_graph)
        self.inference_engine = inference_engine or CausalInferenceEngine(df, causal_graph)

    def identify_root_causes(self, baseline_state: Dict[str, float]) -> List[Dict[str, Any]]:
        """Attribute elevated failure risk to sensors via counterfactual causal ablation."""
        baseline_prob = self.simulator.predict_failure_probability(baseline_state)
        contributions: List[Dict[str, Any]] = []

        for col in SENSOR_COLUMNS:
            spec = SENSOR_SPECS[col]
            current_val = float(baseline_state.get(col, self.df[col].mean()))
            std_val = max(float(self.df[col].std()), 1e-6)
            z_score = (current_val - float(self.df[col].mean())) / std_val

            if spec.preferred_direction == 1:
                healthy_ref = float(max(spec.nominal_mean, self.df[col].quantile(0.65)))
                needs_reset = current_val < healthy_ref
            else:
                healthy_ref = float(min(spec.nominal_mean, self.df[col].quantile(0.35)))
                needs_reset = current_val > healthy_ref

            paths = self.causal_graph.get_paths_to_failure(col)
            if not paths:
                causal_drop = 0.0
            else:
                if needs_reset:
                    sim = self.simulator.simulate_intervention(
                        baseline_state=baseline_state,
                        interventions={col: healthy_ref},
                        n_mc_samples=120,
                    )
                    causal_drop = max(0.0, baseline_prob - sim["post_intervention_failure_prob"])
                else:
                    causal_drop = 0.0

            shortest_path = min(paths, key=len) if paths else []
            path_conf = 0.0
            has_exp = False
            if shortest_path and len(shortest_path) >= 2:
                edge_confs = [
                    float(self.causal_graph.graph[u][v].get("confidence", 0.5))
                    for u, v in zip(shortest_path[:-1], shortest_path[1:])
                ]
                path_conf = min(edge_confs)
                has_exp = any(
                    self.causal_graph.graph[u][v].get("evidence_type") == "experimental"
                    for u, v in zip(shortest_path[:-1], shortest_path[1:])
                )

            evidence_score = causal_drop * (0.55 + 0.45 * path_conf) * (1.15 if has_exp else 1.0)
            supporting_ev = (
                f"Path confidence {path_conf:.0%}; z={z_score:+.2f}; "
                + ("Experimentally verified edge(s)" if has_exp else "Observational SCM evidence")
            )
            contributions.append(
                {
                    "variable": col,
                    "display_name": spec.display_name,
                    "current_value": round(current_val, 3),
                    "nominal_mean": round(spec.nominal_mean, 3),
                    "z_score": round(z_score, 3),
                    "causal_contribution": round(causal_drop, 4),
                    "path_confidence": round(path_conf, 4),
                    "evidence_score": round(evidence_score, 4),
                    "supporting_evidence": supporting_ev,
                    "share_pct": 0.0,
                    "is_intervenable": spec.intervenable,
                    "path_to_failure": shortest_path,
                }
            )

        total_contrib = sum(c["causal_contribution"] for c in contributions)
        for c in contributions:
            c["share_pct"] = (
                round((c["causal_contribution"] / total_contrib) * 100.0, 2)
                if total_contrib > 1e-6
                else 0.0
            )

        contributions.sort(key=lambda x: (x["evidence_score"], x["causal_contribution"]), reverse=True)
        return contributions

    @staticmethod
    def _format_root_cause_summary(root_causes: List[Dict[str, Any]]) -> str:
        if not root_causes:
            return "No elevated causal root cause identified."
        top = root_causes[0]
        spec = SENSOR_SPECS[top["variable"]]
        if top["causal_contribution"] <= 1e-4:
            return f"Nominal operation (no single sensor elevating failure risk; primary monitor: {spec.display_name})."
        qualifier = "Degraded" if spec.preferred_direction == 1 else "Excessive"
        path_txt = " -> ".join(top["path_to_failure"]) if top["path_to_failure"] else top["variable"]
        return (
            f"{qualifier} {spec.display_name} "
            f"({top['current_value']:.2f} {spec.unit}, {top['share_pct']:.1f}% of causal risk "
            f"along [{path_txt}])."
        )

    @staticmethod
    def _format_action_summary(
        interventions: Dict[str, float],
        pct_changes: Dict[str, float],
        clean_state: Dict[str, float],
    ) -> str:
        clauses: List[str] = []
        for var, target_val in interventions.items():
            spec = SENSOR_SPECS[var]
            pct = pct_changes[var]
            verb = "Increase" if pct > 0 else "Reduce"
            clauses.append(
                f"{verb} {spec.display_name} by {abs(pct):.1f}% "
                f"({clean_state[var]:.2f} → {target_val:.2f} {spec.unit})"
            )
        return "; ".join(clauses)

    def recommend(
        self,
        baseline_state: Dict[str, float],
        target_failure_prob: float = DEFAULT_TARGET_FAILURE_PROB,
        target_risk_reduction_pp: Optional[float] = None,
        max_budget_usd: Optional[float] = None,
        locked_variables: Optional[List[str]] = None,
        experimental_logs: Optional[List[Dict[str, Any]]] = None,
        cached_confidence_summary: Optional[Dict[str, Any]] = None,
        max_alternatives: int = 5,
    ) -> Dict[str, Any]:
        """Find the minimum-cost intervention achieving the risk-reduction target under constraints."""
        exp_logs = experimental_logs or []
        locked_set = set(locked_variables or [])
        clean_state = {
            col: float(baseline_state.get(col, self.df[col].mean()))
            for col in SENSOR_COLUMNS
        }
        baseline_prob = self.simulator.predict_failure_probability(clean_state)

        # If target_risk_reduction_pp (percentage points) is provided, tighten effective target_prob
        effective_target_prob = float(target_failure_prob)
        if target_risk_reduction_pp is not None:
            pp_target_prob = max(0.01, baseline_prob - float(target_risk_reduction_pp) / 100.0)
            effective_target_prob = min(effective_target_prob, pp_target_prob)

        root_causes = self.identify_root_causes(clean_state)
        root_cause_summary = self._format_root_cause_summary(root_causes)

        intervenable_vars = [
            col for col in SENSOR_COLUMNS
            if SENSOR_SPECS[col].intervenable
            and col not in locked_set
            and self.causal_graph.get_paths_to_failure(col)
        ]
        if not intervenable_vars:
            intervenable_vars = [
                col for col in SENSOR_COLUMNS
                if SENSOR_SPECS[col].intervenable and col not in locked_set
            ]

        candidates_raw: List[Dict[str, Any]] = []
        seen_setpoints = set()
        sensor_stds = {col: max(float(self.df[col].std()), 1e-6) for col in SENSOR_COLUMNS}

        def _within_operational_bounds(interventions_dict: Dict[str, float]) -> bool:
            for k, target_val in interventions_dict.items():
                spec = SENSOR_SPECS[k]
                if target_val < spec.min_bound or target_val > spec.max_bound:
                    return False
                base_val = max(abs(clean_state[k]), 1e-6)
                pct_shift = abs(target_val - clean_state[k]) / base_val * 100.0
                if pct_shift > MAX_OPERATIONAL_STEP_PCT.get(k, 50.0):
                    return False
            return True

        def _evaluate_candidate(
            interventions_dict: Dict[str, float],
            n_mc: int = 80,
        ) -> Optional[Dict[str, Any]]:
            rounded_key = tuple(sorted((k, round(v, 2)) for k, v in interventions_dict.items()))
            if rounded_key in seen_setpoints:
                return None
            seen_setpoints.add(rounded_key)

            if not _within_operational_bounds(interventions_dict):
                return None

            sim = self.simulator.simulate_intervention(
                baseline_state=clean_state,
                interventions=interventions_dict,
                experimental_logs=exp_logs,
                n_mc_samples=n_mc,
            )
            deltas = {
                k: round(v - clean_state[k], 3) for k, v in interventions_dict.items()
            }
            pct_changes = {
                k: round((v - clean_state[k]) / max(abs(clean_state[k]), 1e-6) * 100.0, 2)
                for k, v in interventions_dict.items()
            }
            norm_effort = sum(
                abs(deltas[k]) / sensor_stds[k] for k in interventions_dict
            )
            cost_usd = sum(
                (abs(deltas[k]) / sensor_stds[k]) * SENSOR_SPECS[k].cost_per_std
                for k in interventions_dict
            )
            within_budget = (max_budget_usd is None) or (cost_usd <= float(max_budget_usd))
            pred_prob = float(sim["post_intervention_failure_prob"])
            risk_red_abs = max(0.0, baseline_prob - pred_prob)
            risk_red_pp = round(risk_red_abs * 100.0, 2)
            risk_red_pct = (risk_red_abs / baseline_prob * 100.0) if baseline_prob > 1e-6 else 0.0
            meets_target = (pred_prob <= effective_target_prob) and within_budget
            efficiency = risk_red_pp / (cost_usd + 1.0)
            ev_type = "experimental" if sim["evidence_type"] == "experimental_calibrated" else "observational"

            cand = {
                "rank": 0,
                "interventions": {k: round(v, 3) for k, v in interventions_dict.items()},
                "deltas": deltas,
                "pct_changes": pct_changes,
                "action_summary": self._format_action_summary(interventions_dict, pct_changes, clean_state),
                "normalized_effort": round(float(norm_effort), 4),
                "estimated_cost_usd": round(float(cost_usd), 2),
                "baseline_failure_prob": round(baseline_prob, 4),
                "predicted_failure_prob": round(pred_prob, 4),
                "risk_reduction_abs": round(risk_red_abs, 4),
                "risk_reduction_pp": risk_red_pp,
                "risk_reduction_pct": round(risk_red_pct, 2),
                "ci_lower": sim["failure_prob_ci_lower"],
                "ci_upper": sim["failure_prob_ci_upper"],
                "meets_target": meets_target,
                "within_constraints": within_budget,
                "efficiency_score": round(float(efficiency), 4),
                "evidence_type": ev_type,
                "explanation": "",
            }
            cand["explanation"] = build_plain_language_explanation(cand, self.causal_graph, root_causes)
            candidates_raw.append(cand)
            return cand

        # 1. Single-sensor intervention grid (fine percentage steps + safe healthy target fractions)
        safe_targets: Dict[str, float] = {}
        active_pair_candidates: List[str] = []
        for var in intervenable_vars:
            spec = SENSOR_SPECS[var]
            current_val = clean_state[var]
            max_step = MAX_OPERATIONAL_STEP_PCT.get(var, 40.0) / 100.0
            if spec.preferred_direction == 1:
                op_ceiling = min(spec.max_bound, current_val * (1.0 + max_step))
                healthy_goal = min(
                    op_ceiling,
                    max(spec.nominal_mean * 1.05, spec.warning_threshold * 1.35),
                )
                safe_targets[var] = healthy_goal
                if current_val >= healthy_goal - 1e-3:
                    continue
            else:
                op_floor = max(spec.min_bound, current_val * (1.0 - max_step))
                healthy_goal = max(
                    op_floor,
                    min(spec.nominal_mean * 0.92, spec.warning_threshold * 0.78),
                )
                safe_targets[var] = healthy_goal
                if current_val <= healthy_goal + 1e-3:
                    continue

            active_pair_candidates.append(var)
            # Fine-grained search fractions so minimal cost/effort is identified accurately
            for frac in (0.15, 0.30, 0.45, 0.60, 0.80, 1.00):
                setpoint = current_val + frac * (healthy_goal - current_val)
                _evaluate_candidate({var: float(setpoint)})

        # 2. Pairwise combinations across top intervenable drivers
        pair_vars = [
            c["variable"] for c in root_causes if c["variable"] in active_pair_candidates
        ][:4]
        for v1, v2 in combinations(pair_vars, 2):
            c1, c2 = clean_state[v1], clean_state[v2]
            t1, t2 = safe_targets[v1], safe_targets[v2]
            for frac in (0.30, 0.55, 0.85):
                _evaluate_candidate(
                    {
                        v1: float(c1 + frac * (t1 - c1)),
                        v2: float(c2 + frac * (t2 - c2)),
                    }
                )

        # 3. Triple-sensor fallback combination if baseline risk is extreme
        if len(pair_vars) >= 3:
            v1, v2, v3 = pair_vars[:3]
            for frac in (0.45, 0.80):
                _evaluate_candidate(
                    {
                        v1: float(clean_state[v1] + frac * (safe_targets[v1] - clean_state[v1])),
                        v2: float(clean_state[v2] + frac * (safe_targets[v2] - clean_state[v2])),
                        v3: float(clean_state[v3] + frac * (safe_targets[v3] - clean_state[v3])),
                    }
                )

        # 4. Continuous bisection refinement on the cheapest target-meeting candidate to minimize cost
        target_winners = [c for c in candidates_raw if c["meets_target"] and c["within_constraints"]]
        if target_winners:
            best_win = min(target_winners, key=lambda c: (c["estimated_cost_usd"], c["normalized_effort"]))
            low_f, high_f = 0.05, 1.0
            for _ in range(6):
                mid_f = 0.5 * (low_f + high_f)
                refined_iv = {
                    k: float(clean_state[k] + mid_f * (v - clean_state[k]))
                    for k, v in best_win["interventions"].items()
                }
                cand_ref = _evaluate_candidate(refined_iv, n_mc=150)
                if cand_ref is not None and cand_ref["meets_target"]:
                    high_f = mid_f
                else:
                    low_f = mid_f

        # Rank: prioritize candidates meeting target & budget, minimizing cost then effort;
        # fallback ranks by lowest predicted failure prob weighted by cost-efficiency
        if candidates_raw:
            candidates_raw.sort(
                key=lambda c: (
                    0 if c["meets_target"] else 1,
                    0 if c["within_constraints"] else 1,
                    c["estimated_cost_usd"] if c["meets_target"] else c["predicted_failure_prob"],
                    c["normalized_effort"],
                    -c["risk_reduction_abs"],
                )
            )
            deduped: List[Dict[str, Any]] = []
            seen_sigs = set()
            for cand in candidates_raw:
                sig = (tuple(sorted(cand["interventions"].keys())), round(cand["estimated_cost_usd"], -1))
                if not deduped:
                    cand["rank"] = 1
                    deduped.append(cand)
                    seen_sigs.add(sig)
                    continue
                if sig not in seen_sigs or len(deduped) < 3:
                    cand["rank"] = len(deduped) + 1
                    deduped.append(cand)
                    seen_sigs.add(sig)
                if len(deduped) >= max_alternatives + 1:
                    break
            # Refresh plain-language explanation on Rank #1 referencing alternatives for cost contrast
            if deduped:
                deduped[0]["explanation"] = build_plain_language_explanation(
                    deduped[0],
                    self.causal_graph,
                    root_causes,
                    alternatives=deduped[1:],
                )
            candidates_ranked = deduped
        else:
            candidates_ranked = []

        confidence_summary = (
            cached_confidence_summary
            if cached_confidence_summary is not None
            else build_confidence_and_provenance_summary(
                causal_graph=self.causal_graph,
                inference_engine=self.inference_engine,
                intervenable_vars=intervenable_vars,
                experimental_logs=exp_logs,
            )
        )

        health_score = float(np.clip((1.0 - baseline_prob) * 100.0, 0.0, 100.0))

        return {
            "machine_health_score": round(health_score, 2),
            "baseline_failure_prob": round(baseline_prob, 4),
            "target_failure_prob": round(effective_target_prob, 4),
            "root_cause_summary": root_cause_summary,
            "root_causes": root_causes,
            "recommended_intervention": candidates_ranked[0] if candidates_ranked else None,
            "alternative_interventions": candidates_ranked[1:] if len(candidates_ranked) > 1 else [],
            "operational_constraints": {
                "excluded_non_intervenable": ["operating_hours"],
                "locked_variables": sorted(locked_set),
                "max_budget_usd": max_budget_usd,
                "max_step_pct_by_sensor": MAX_OPERATIONAL_STEP_PCT,
            },
            "confidence_summary": confidence_summary,
            "observational_vs_experimental_note": confidence_summary["provenance_note"],
        }
