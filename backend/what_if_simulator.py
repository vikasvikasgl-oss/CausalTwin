"""Causal What-If Simulator implementing Pearl's do-calculus over the discovered SCM."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from backend.causal_graph import DynamicCausalGraph
from backend.config import ALL_MODEL_COLUMNS, MODELS_DIR, SENSOR_COLUMNS, SENSOR_SPECS, TARGET_COLUMN


PSI_PER_BAR: float = 14.5037738


class CausalWhatIfSimulator:
    """Structural Causal Model simulator supporting counterfactual/interventional do(X = x').

    Unlike standard predictive ML (which merely mutates input features without causal
    structure), this simulator severs incoming edges to intervened variables, preserves
    non-descendants at baseline, and propagates changes exclusively along causal
    descendants in topological order.
    """

    def __init__(self, df: pd.DataFrame, causal_graph: DynamicCausalGraph) -> None:
        self.df = df[ALL_MODEL_COLUMNS].astype(float).copy()
        self.causal_graph = causal_graph
        self.dag = causal_graph.graph
        self.topo_order = [n for n in nx.topological_sort(self.dag) if n != TARGET_COLUMN]

        self.sensor_models: Dict[str, Dict[str, Any]] = {}
        self.failure_parents: List[str] = []
        self.failure_scaler: Optional[StandardScaler] = None
        self.failure_model: Optional[LogisticRegression] = None
        self.baseline_failure_rate: float = float(self.df[TARGET_COLUMN].mean())
        self.dowhy_scm: Optional[gcm.StructuralCausalModel] = None
        self._fit_models()

    def _fit_models(self) -> None:
        """Fit structural regression equations for every sensor node and probabilistic failure head."""
        for node in self.topo_order:
            parents = list(self.dag.predecessors(node))
            if parents:
                X = self.df[parents].to_numpy(dtype=float)
                y = self.df[node].to_numpy(dtype=float)
                reg = Ridge(alpha=1.0)
                reg.fit(X, y)
                resid = y - reg.predict(X)
                resid_std = float(np.std(resid))
                self.sensor_models[node] = {
                    "parents": parents,
                    "model": reg,
                    "residual_std": max(resid_std, 1e-4),
                }
            else:
                self.sensor_models[node] = {
                    "parents": [],
                    "model": None,
                    "residual_std": max(float(self.df[node].std()) * 0.15, 1e-4),
                }

        # Failure mechanism is conditioned strictly on discovered causal parents of machine_failure
        discovered_parents = list(self.dag.predecessors(TARGET_COLUMN))
        self.failure_parents = discovered_parents if discovered_parents else list(SENSOR_COLUMNS)

        X_fail = self.df[self.failure_parents].to_numpy(dtype=float)
        y_fail = self.df[TARGET_COLUMN].to_numpy(dtype=int)

        if len(np.unique(y_fail)) >= 2:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_fail)
            clf = LogisticRegression(C=1.5, max_iter=1000, random_state=42)
            clf.fit(X_scaled, y_fail)
            self.failure_scaler = scaler
            self.failure_model = clf

        # Fit DoWhy StructuralCausalModel for population-level GCM interventional cross-checks
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if hasattr(gcm, "config") and hasattr(gcm.config, "disable_progress_bars"):
                    gcm.config.disable_progress_bars()
                scm = gcm.StructuralCausalModel(self.dag.copy())
                gcm_df = (
                    self.df[ALL_MODEL_COLUMNS].sample(n=2500, random_state=42)
                    if len(self.df) > 2500
                    else self.df[ALL_MODEL_COLUMNS]
                )
                for node in scm.graph.nodes:
                    if len(list(scm.graph.predecessors(node))) == 0:
                        scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
                    else:
                        scm.set_causal_mechanism(node, gcm.AdditiveNoiseModel(gcm.ml.create_ridge_regressor()))
                gcm.fit(scm, gcm_df)
                self.dowhy_scm = scm
        except Exception:
            self.dowhy_scm = None

    def predict_failure_probability(self, state: Dict[str, float]) -> float:
        """Predict failure probability given a complete sensor state using the failure SCM head."""
        if self.failure_model is None or self.failure_scaler is None:
            return float(np.clip(self.baseline_failure_rate, 0.0, 1.0))
        x = np.array([[float(state.get(p, self.df[p].mean())) for p in self.failure_parents]], dtype=float)
        x_scaled = self.failure_scaler.transform(x)
        prob = float(self.failure_model.predict_proba(x_scaled)[0, 1])
        return float(np.clip(prob, 0.001, 0.999))

    def _compute_gcm_interventional_shift(
        self,
        clean_interventions: Dict[str, float],
        n_samples: int = 200,
    ) -> Optional[float]:
        """Compute population-level DoWhy GCM interventional shift E[failure | do(X=x')] - E[failure]."""
        if self.dowhy_scm is None or not clean_interventions:
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                iv_funcs = {var: (lambda _val, target=val: target) for var, val in clean_interventions.items()}
                samples = gcm.interventional_samples(
                    self.dowhy_scm,
                    iv_funcs,
                    num_samples_to_draw=n_samples,
                )
                return float(samples[TARGET_COLUMN].mean()) - self.baseline_failure_rate
        except Exception:
            return None

    def simulate_intervention(
        self,
        baseline_state: Dict[str, float],
        interventions: Optional[Dict[str, float]] = None,
        interventions_pct: Optional[Dict[str, float]] = None,
        pressure_unit: Literal["bar", "psi"] = "bar",
        experimental_logs: Optional[List[Dict[str, Any]]] = None,
        n_mc_samples: int = 300,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Simulate do(interventions) from baseline_state and propagate downstream causal effects."""
        warnings_list: List[str] = []
        raw_baseline = dict(baseline_state)
        if pressure_unit == "psi" and "pressure" in raw_baseline:
            raw_baseline["pressure"] = float(raw_baseline["pressure"]) / PSI_PER_BAR

        clean_baseline = {
            col: float(raw_baseline.get(col, self.df[col].mean()))
            for col in SENSOR_COLUMNS
        }

        merged_targets: Dict[str, float] = dict(interventions or {})
        if pressure_unit == "psi" and "pressure" in merged_targets:
            merged_targets["pressure"] = float(merged_targets["pressure"]) / PSI_PER_BAR

        for var, pct in (interventions_pct or {}).items():
            if var not in clean_baseline:
                raise ValueError(f"Invalid percentage intervention target '{var}'.")
            if var not in merged_targets:
                merged_targets[var] = clean_baseline[var] * (1.0 + float(pct) / 100.0)

        clean_interventions: Dict[str, float] = {}
        for var, val in merged_targets.items():
            if var not in SENSOR_SPECS or var == TARGET_COLUMN:
                raise ValueError(f"Invalid intervention target '{var}'.")
            spec = SENSOR_SPECS[var]
            if not spec.intervenable:
                warnings_list.append(
                    f"'{spec.display_name}' is historical/non-intervenable in live operation; "
                    "simulation treats it as a hypothetical counterfactual reset."
                )
            clipped = float(np.clip(float(val), spec.min_bound, spec.max_bound))
            if abs(clipped - float(val)) > 1e-4:
                warnings_list.append(
                    f"Clipped '{var}' setpoint from {val:.2f} to physical bound {clipped:.2f} {spec.unit}."
                )
            clean_interventions[var] = clipped

        baseline_fail_prob = self.predict_failure_probability(clean_baseline)

        # Identify nodes causally downstream of any intervened variable
        affected_descendants = set()
        activated_paths: List[str] = []
        for var in clean_interventions:
            affected_descendants.update(nx.descendants(self.dag, var))
            for p in self.causal_graph.get_paths_to_failure(var):
                activated_paths.append(" -> ".join(p))

        rng = np.random.default_rng(seed)
        mc_states: Dict[str, np.ndarray] = {
            col: np.full(n_mc_samples, clean_baseline[col], dtype=float)
            for col in SENSOR_COLUMNS
        }

        # Pearl do-calculus topological propagation (abduction-action-prediction)
        for node in self.topo_order:
            spec = SENSOR_SPECS[node]
            if node in clean_interventions:
                # do(node = setpoint): breaks incoming arrows into `node`
                mc_states[node] = np.full(n_mc_samples, clean_interventions[node], dtype=float)
            elif node in affected_descendants:
                info = self.sensor_models[node]
                parents = info["parents"]
                reg = info["model"]
                if reg is not None and parents:
                    x_base = np.array([[clean_baseline[p] for p in parents]], dtype=float)
                    pred_base = float(reg.predict(x_base)[0])

                    x_cf = np.column_stack([mc_states[p] for p in parents])
                    pred_cf = reg.predict(x_cf)

                    noise = rng.normal(0.0, info["residual_std"] * 0.35, size=n_mc_samples)
                    updated = clean_baseline[node] + (pred_cf - pred_base) + noise
                    mc_states[node] = np.clip(updated, spec.min_bound, spec.max_bound)

        # Compute failure probabilities across Monte Carlo samples
        if self.failure_model is not None and self.failure_scaler is not None:
            x_fail_mc = np.column_stack([mc_states[p] for p in self.failure_parents])
            x_fail_scaled = self.failure_scaler.transform(x_fail_mc)
            mc_probs = np.clip(self.failure_model.predict_proba(x_fail_scaled)[:, 1], 0.001, 0.999)
        else:
            mc_probs = np.full(n_mc_samples, baseline_fail_prob, dtype=float)

        post_prob_mean = float(np.mean(mc_probs))
        prob_ci_low = float(np.percentile(mc_probs, 2.5))
        prob_ci_high = float(np.percentile(mc_probs, 97.5))

        # Check experimental validation provenance on intervened variables
        exp_logs = experimental_logs or []
        matching_exp = [
            log for log in exp_logs if log.get("source_variable") in clean_interventions
        ]
        all_exp = bool(clean_interventions) and all(
            any(
                self.dag[u][v].get("evidence_type") == "experimental"
                for u, v in self.dag.out_edges(var)
            )
            for var in clean_interventions
        )
        evidence_type = "experimental_calibrated" if (all_exp or matching_exp) else "observational"
        evidence_status = (
            f"Experimentally Verified Effect ({len(matching_exp)} trial(s) logged)"
            if evidence_type == "experimental_calibrated"
            else "Model-Based SCM Estimate (Observational Telemetry)"
        )

        downstream_effects: List[Dict[str, Any]] = []
        for col in SENSOR_COLUMNS:
            spec = SENSOR_SPECS[col]
            vals = mc_states[col]
            base_val = clean_baseline[col]
            mean_val = float(np.mean(vals))
            ci_l = float(np.percentile(vals, 2.5))
            ci_u = float(np.percentile(vals, 97.5))
            unit = spec.unit

            if col == "pressure" and pressure_unit == "psi":
                base_val *= PSI_PER_BAR
                mean_val *= PSI_PER_BAR
                ci_l *= PSI_PER_BAR
                ci_u *= PSI_PER_BAR
                unit = "PSI"

            delta_val = mean_val - base_val
            pct_change = (delta_val / abs(base_val) * 100.0) if abs(base_val) > 1e-6 else 0.0

            downstream_effects.append(
                {
                    "variable": col,
                    "display_name": spec.display_name,
                    "unit": unit,
                    "baseline_value": round(base_val, 3),
                    "intervened_value": round(mean_val, 3),
                    "delta": round(delta_val, 3),
                    "pct_change": round(pct_change, 2),
                    "ci_lower": round(ci_l, 3),
                    "ci_upper": round(ci_u, 3),
                    "was_directly_intervened": col in clean_interventions,
                    "affected_by_intervention": (col in clean_interventions) or (col in affected_descendants),
                }
            )

        delta_prob = post_prob_mean - baseline_fail_prob
        pct_change_prob = (
            (delta_prob / baseline_fail_prob) * 100.0 if baseline_fail_prob > 1e-6 else 0.0
        )
        rel_reduction = -pct_change_prob

        return {
            "baseline_failure_prob": round(baseline_fail_prob, 4),
            "post_intervention_failure_prob": round(post_prob_mean, 4),
            "failure_prob_delta": round(delta_prob, 4),
            "failure_prob_pct_change": round(pct_change_prob, 2),
            "relative_risk_reduction_pct": round(rel_reduction, 2),
            "estimated_causal_effect": round(delta_prob, 4),
            "failure_prob_ci_lower": round(prob_ci_low, 4),
            "failure_prob_ci_upper": round(prob_ci_high, 4),
            "downstream_effects": downstream_effects,
            "causal_paths_activated": activated_paths,
            "evidence_type": evidence_type,
            "evidence_status": evidence_status,
            "experimental_records_count": len(matching_exp),
            "warnings": warnings_list,
        }

    def simulate_batch_scenarios(
        self,
        baseline_state: Dict[str, float],
        scenarios: List[Dict[str, Any]],
        pressure_unit: Literal["bar", "psi"] = "bar",
        experimental_logs: Optional[List[Dict[str, Any]]] = None,
        n_mc_samples: int = 250,
    ) -> Dict[str, Any]:
        """Evaluate and compare multiple named what-if interventions against a common baseline."""
        results: List[Dict[str, Any]] = []
        for sc in scenarios:
            sim_res = self.simulate_intervention(
                baseline_state=baseline_state,
                interventions=sc.get("interventions"),
                interventions_pct=sc.get("interventions_pct"),
                pressure_unit=pressure_unit,
                experimental_logs=experimental_logs,
                n_mc_samples=n_mc_samples,
            )
            downstream_deltas = {
                d["variable"]: f"{d['delta']:+.2f} ({d['pct_change']:+.1f}%)"
                for d in sim_res["downstream_effects"]
                if d["affected_by_intervention"] and not d["was_directly_intervened"]
            }
            results.append(
                {
                    "scenario_name": sc["name"],
                    "baseline_failure_prob": sim_res["baseline_failure_prob"],
                    "post_intervention_failure_prob": sim_res["post_intervention_failure_prob"],
                    "estimated_causal_effect": sim_res["estimated_causal_effect"],
                    "failure_prob_pct_change": sim_res["failure_prob_pct_change"],
                    "ci_lower": sim_res["failure_prob_ci_lower"],
                    "ci_upper": sim_res["failure_prob_ci_upper"],
                    "downstream_changes": downstream_deltas,
                    "causal_paths_activated": sim_res["causal_paths_activated"],
                    "evidence_status": sim_res["evidence_status"],
                    "detail": sim_res,
                }
            )
        results.sort(key=lambda r: r["post_intervention_failure_prob"])
        return {
            "baseline_failure_prob": results[0]["baseline_failure_prob"] if results else None,
            "scenarios": results,
        }

    def run_counterfactual_analysis(
        self,
        observed_state: Dict[str, float],
        observed_failure: int = 1,
        counterfactual_interventions: Optional[Dict[str, float]] = None,
        counterfactual_interventions_pct: Optional[Dict[str, float]] = None,
        pressure_unit: Literal["bar", "psi"] = "bar",
        experimental_logs: Optional[List[Dict[str, Any]]] = None,
        n_mc_samples: int = 300,
    ) -> Dict[str, Any]:
        """Pearl Step-3 Counterfactual Analysis (Abduction -> Action -> Prediction).

        Answers: "Given that this machine state was observed (with observed_failure={0,1}),
        what would likely have happened had we applied `counterfactual_interventions`?"
        """
        raw_obs = dict(observed_state)
        if pressure_unit == "psi" and "pressure" in raw_obs:
            raw_obs["pressure"] = float(raw_obs["pressure"]) / PSI_PER_BAR

        # 1. Abduction: compute incident-specific exogenous structural noise residuals U_i
        abduced_residuals: Dict[str, float] = {}
        for node in self.topo_order:
            info = self.sensor_models[node]
            parents = info["parents"]
            reg = info["model"]
            obs_val = float(raw_obs.get(node, self.df[node].mean()))
            if reg is not None and parents:
                x_obs = np.array([[float(raw_obs.get(p, self.df[p].mean())) for p in parents]], dtype=float)
                abduced_residuals[node] = round(obs_val - float(reg.predict(x_obs)[0]), 3)
            else:
                abduced_residuals[node] = round(obs_val - float(self.df[node].mean()), 3)

        # 2. Action + 3. Prediction: run do-calculus intervention preserving abduced context
        sim = self.simulate_intervention(
            baseline_state=observed_state,
            interventions=counterfactual_interventions,
            interventions_pct=counterfactual_interventions_pct,
            pressure_unit=pressure_unit,
            experimental_logs=experimental_logs,
            n_mc_samples=n_mc_samples,
        )

        factual_prob = sim["baseline_failure_prob"]
        cf_prob = sim["post_intervention_failure_prob"]
        # Probability that an observed failure would have been prevented under counterfactual action
        if observed_failure == 1 and factual_prob > 1e-6:
            prevention_prob = float(np.clip((factual_prob - cf_prob) / factual_prob, 0.0, 1.0))
        else:
            prevention_prob = float(max(0.0, factual_prob - cf_prob))

        changed_sensors = [
            f"{d['display_name']} ({d['baseline_value']} → {d['intervened_value']} {d['unit']})"
            for d in sim["downstream_effects"]
            if d["affected_by_intervention"]
        ]
        summary_narrative = (
            f"Had the intervention been applied to this incident (factual risk {factual_prob:.1%}), "
            f"the Structural Causal Model estimates failure risk would have been {cf_prob:.1%} "
            f"(95% CI [{sim['failure_prob_ci_lower']:.1%}, {sim['failure_prob_ci_upper']:.1%}]), "
            f"corresponding to a {prevention_prob:.1%} probability of preventing the failure."
        )

        return {
            "observed_failure": int(observed_failure),
            "factual_failure_prob": factual_prob,
            "counterfactual_failure_prob": cf_prob,
            "risk_reduction_pp": round((factual_prob - cf_prob) * 100.0, 2),
            "probability_of_prevention": round(prevention_prob, 4),
            "ci_lower": sim["failure_prob_ci_lower"],
            "ci_upper": sim["failure_prob_ci_upper"],
            "abduced_residuals": abduced_residuals,
            "counterfactual_trajectory": sim["downstream_effects"],
            "changed_sensors_summary": changed_sensors,
            "causal_paths_activated": sim["causal_paths_activated"],
            "evidence_status": sim["evidence_status"],
            "narrative": summary_narrative,
            "assumptions": [
                "Abduction assumes additive structural noise (U_i = X_i - f_i(PA_i)) remains invariant under counterfactual action.",
                "Causal sufficiency & DAG structure reflect the active discovered Causal Graph.",
            ],
        }

    def save_artifact(self, dataset_id: int, directory: Path = MODELS_DIR) -> Path:
        """Persist the fitted CausalWhatIfSimulator to models/."""
        directory.mkdir(parents=True, exist_ok=True)
        out_path = directory / f"causal_twin_ds_{dataset_id}.pkl"
        with out_path.open("wb") as f:
            pickle.dump(self, f)
        return out_path
