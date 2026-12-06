"""Shared Pydantic schemas for CausalTwin modules and REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DatasetSummary(BaseModel):
    """Metadata describing an ingested telemetry dataset."""

    dataset_id: int
    name: str
    source: str
    row_count: int
    failure_rate: float
    created_at: str
    columns: List[str]


class GenerateDataRequest(BaseModel):
    """Request parameters for synthetic industrial sensor simulation."""

    n_samples: int = Field(default=12000, ge=100, le=50000)
    seed: int = Field(default=42, ge=0)
    dataset_name: str = Field(default="industrial_twin_sim")
    failure_regime: Literal["mixed", "nominal", "degraded", "high_stress"] = "mixed"
    append_to_dataset_id: Optional[int] = None


class CausalEdgeSchema(BaseModel):
    """Directed edge in the dynamic causal graph."""

    source: str
    target: str
    weight: float = Field(description="Standardized causal effect strength")
    raw_effect: float = Field(description="Unstandardized regression/structural coefficient")
    confidence: float = Field(ge=0.0, le=1.0, description="Bootstrap stability / edge confidence")
    p_value: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_type: Literal["observational", "experimental"] = "observational"
    is_direct_to_failure: bool = False


class CorrelationComparisonItem(BaseModel):
    """Compares Pearson correlation against discovered causal effect for a variable pair."""

    variable: str
    pearson_corr_with_failure: float
    spearman_corr_with_failure: float
    direct_causal_effect: float
    total_causal_effect: float
    is_direct_cause: bool
    is_indirect_cause: bool
    spurious_gap: float = Field(
        description="Absolute difference between correlation magnitude and total causal effect"
    )
    interpretation: str


class CausalDiscoveryResult(BaseModel):
    """Full output of causal discovery and correlation-vs-causation analysis."""

    graph_version: int
    dataset_id: int
    algorithm: str
    nodes: List[str]
    edges: List[CausalEdgeSchema]
    correlation_vs_causation: List[CorrelationComparisonItem]
    sample_size: int
    created_at: str


class GraphNodeSchema(BaseModel):
    """Node attributes exposed for visualization and health diagnostics."""

    id: str
    display_name: str
    unit: str
    current_value: Optional[float] = None
    nominal_mean: float
    warning_threshold: float
    critical_threshold: float
    intervenable: bool
    causal_tier: int
    root_cause_score: float = 0.0


class DynamicGraphSnapshot(BaseModel):
    """Complete dynamic causal graph payload for UI and simulator."""

    graph_version: int
    dataset_id: int
    algorithm: str
    nodes: List[GraphNodeSchema]
    edges: List[CausalEdgeSchema]
    updated_at: str
    notes: str = ""


class WhatIfRequest(BaseModel):
    """Request to simulate a causal do(X = x') intervention from a baseline state."""

    dataset_id: Optional[int] = None
    baseline_state: Dict[str, float] = Field(
        description="Baseline sensor readings prior to intervention"
    )
    interventions: Dict[str, float] = Field(
        default_factory=dict,
        description="Target sensor setpoints representing do(sensor = value)",
    )
    interventions_pct: Dict[str, float] = Field(
        default_factory=dict,
        description="Relative percentage adjustments (e.g., {'temperature': -7.0, 'cooling_efficiency': 15.0})",
    )
    pressure_unit: Literal["bar", "psi"] = "bar"
    n_mc_samples: int = Field(default=300, ge=50, le=2000)


class BatchScenarioItem(BaseModel):
    """Named intervention scenario for batch what-if comparison."""

    name: str
    interventions: Dict[str, float] = Field(default_factory=dict)
    interventions_pct: Dict[str, float] = Field(default_factory=dict)


class BatchWhatIfRequest(BaseModel):
    """Request to compare multiple causal do-calculus scenarios side-by-side."""

    dataset_id: Optional[int] = None
    baseline_state: Dict[str, float]
    scenarios: List[BatchScenarioItem]
    pressure_unit: Literal["bar", "psi"] = "bar"
    n_mc_samples: int = Field(default=250, ge=50, le=2000)


class VariableSimulationDelta(BaseModel):
    """Baseline vs post-intervention value and uncertainty for one variable."""

    variable: str
    display_name: str
    unit: str
    baseline_value: float
    intervened_value: float
    delta: float
    pct_change: float
    ci_lower: float
    ci_upper: float
    was_directly_intervened: bool
    affected_by_intervention: bool


class WhatIfResult(BaseModel):
    """Outcome of a causal do-calculus what-if simulation."""

    baseline_failure_prob: float
    post_intervention_failure_prob: float
    failure_prob_delta: float
    failure_prob_pct_change: float
    relative_risk_reduction_pct: float
    estimated_causal_effect: float
    failure_prob_ci_lower: float
    failure_prob_ci_upper: float
    downstream_effects: List[VariableSimulationDelta]
    causal_paths_activated: List[str] = Field(default_factory=list)
    evidence_type: Literal["observational", "experimental_calibrated"]
    evidence_status: str
    experimental_records_count: int = 0
    warnings: List[str] = Field(default_factory=list)


class RootCauseContribution(BaseModel):
    """Attributed causal contribution of a sensor to elevated failure risk."""

    variable: str
    display_name: str
    current_value: float
    nominal_mean: float
    z_score: float
    causal_contribution: float
    share_pct: float
    is_intervenable: bool
    path_to_failure: List[str]


class InterventionCandidate(BaseModel):
    """Single evaluated candidate intervention with cost, effect, and confidence."""

    rank: int
    interventions: Dict[str, float]
    deltas: Dict[str, float]
    pct_changes: Dict[str, float] = Field(default_factory=dict)
    action_summary: str = ""
    normalized_effort: float
    estimated_cost_usd: float
    baseline_failure_prob: float
    predicted_failure_prob: float
    risk_reduction_abs: float
    risk_reduction_pp: float = 0.0
    risk_reduction_pct: float
    ci_lower: float
    ci_upper: float
    meets_target: bool
    within_constraints: bool = True
    efficiency_score: float
    evidence_type: Literal["observational", "experimental"]
    explanation: str


class RecommendationResponse(BaseModel):
    """Complete root-cause diagnosis and smallest effective intervention plan."""

    machine_health_score: float
    baseline_failure_prob: float
    target_failure_prob: float
    root_cause_summary: str = ""
    root_causes: List[RootCauseContribution]
    recommended_intervention: Optional[InterventionCandidate] = None
    alternative_interventions: List[InterventionCandidate] = Field(default_factory=list)
    operational_constraints: Dict[str, Any] = Field(default_factory=dict)
    confidence_summary: Dict[str, Any] = Field(default_factory=dict)
    observational_vs_experimental_note: str


class CounterfactualRequest(BaseModel):
    """Request for Pearl Step-3 retrospective counterfactual analysis on an observed incident."""

    dataset_id: Optional[int] = None
    observed_state: Dict[str, float]
    observed_failure: int = Field(default=1, ge=0, le=1)
    counterfactual_interventions: Dict[str, float] = Field(default_factory=dict)
    counterfactual_interventions_pct: Dict[str, float] = Field(default_factory=dict)
    pressure_unit: Literal["bar", "psi"] = "bar"
    n_mc_samples: int = Field(default=250, ge=50, le=2000)


class DemoScenarioRequest(BaseModel):
    """Request to run the end-to-end live CausalTwin demonstration workflow."""

    dataset_id: Optional[int] = None
    fault_type: Literal["cooling_fouling", "lubrication_starvation", "overspeed_surge"] = "cooling_fouling"
    target_failure_prob: float = Field(default=0.20, gt=0.01, lt=0.95)
    seed: int = Field(default=123, ge=0)


class ExperimentalValidationRequest(BaseModel):
    """Record an experimentally validated intervention outcome from field/bench testing."""

    dataset_id: int
    source_variable: str
    target_variable: str = "machine_failure"
    baseline_value: float
    intervened_value: float
    observed_failure_delta: float
    notes: str = ""
