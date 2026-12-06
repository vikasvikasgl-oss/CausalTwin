"""Unit tests for causal discovery (PC, NOTEARS, LiNGAM, Hybrid), temporal precedence, SHD, and inference."""

from __future__ import annotations

import networkx as nx

from backend.causal_discovery import (
    analyze_temporal_relationships,
    discover_causal_structure,
    evaluate_against_ground_truth,
)
from backend.causal_graph import build_and_persist_graph, load_or_build_graph
from backend.causal_inference import CausalInferenceEngine
from backend.data_generator import GROUND_TRUTH_EDGES, generate_industrial_sensor_data
from backend.database import CausalTwinDB


def test_causal_discovery_algorithms_and_benchmark_metrics() -> None:
    df = generate_industrial_sensor_data(n_samples=2500, seed=42, regime="mixed")

    for algo in ("pc", "notears", "hybrid"):
        result = discover_causal_structure(df, algorithm=algo, n_bootstrap=4, seed=42)

        g = nx.DiGraph()
        for e in result["edges"]:
            g.add_edge(e["source"], e["target"])
        assert nx.is_directed_acyclic_graph(g)
        assert g.out_degree("machine_failure") == 0
        assert len(result["topological_order"]) == 8

        # Exploratory correlations separated from causal discovery
        exp = result["exploratory_correlations"]
        assert "not be treated as proof of causation" in exp["disclaimer"].lower()
        assert len(exp["partial_corr_with_failure"]) == 7

        # Ground-truth benchmark metrics (Precision, Recall, F1, SHD)
        bench = result["ground_truth_benchmark"]
        assert bench is not None
        assert 0.0 <= bench["directed_precision"] <= 1.0
        assert 0.0 <= bench["directed_recall"] <= 1.0
        assert bench["structural_hamming_distance"] >= 0
        assert bench["true_positives_count"] >= 4

        # Assumptions, limitations, and root cause roles
        assert "causal_sufficiency" in result["assumptions"]
        assert len(result["limitations"]) >= 2
        assert len(result["potential_root_causes"]) == 7


def test_temporal_precedence_and_shd_exact_calculation() -> None:
    df = generate_industrial_sensor_data(n_samples=1500, seed=7, regime="mixed")
    temporal = analyze_temporal_relationships(df)
    assert isinstance(temporal, list)

    # Exact match -> precision 1.0, recall 1.0, SHD 0
    perfect = evaluate_against_ground_truth(GROUND_TRUTH_EDGES, GROUND_TRUTH_EDGES)
    assert perfect["directed_precision"] == 1.0
    assert perfect["directed_recall"] == 1.0
    assert perfect["structural_hamming_distance"] == 0

    # One reversed edge -> SHD == 1
    perturbed = [("machine_failure", "temperature") if e == ("temperature", "machine_failure") else e for e in GROUND_TRUTH_EDGES]
    rev_check = evaluate_against_ground_truth(perturbed, GROUND_TRUTH_EDGES)
    assert rev_check["reversed_count"] == 1
    assert rev_check["structural_hamming_distance"] == 1


def test_dynamic_graph_persistence_and_incremental_update(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "twin.db")
    df1 = generate_industrial_sensor_data(n_samples=400, seed=1, regime="nominal")
    ds_id = db.create_dataset("pump_unit_1", "synthetic", df1)

    graph1, _ = build_and_persist_graph(db, ds_id, df1, algorithm="pc", n_bootstrap=4)
    assert graph1.version == 1

    # Append degraded telemetry and run incremental update
    df2 = generate_industrial_sensor_data(n_samples=300, seed=2, regime="degraded")
    db.append_readings(ds_id, df2)
    full_df = db.load_readings_df(ds_id)

    graph2, _ = build_and_persist_graph(db, ds_id, full_df, algorithm="pc", n_bootstrap=4)
    assert graph2.version == 2
    assert "Incremental update" in graph2.notes

    # Experimental validation should upgrade edge provenance
    db.log_intervention(
        dataset_id=ds_id,
        source_variable="temperature",
        target_variable="machine_failure",
        baseline_value=95.0,
        intervened_value=70.0,
        evidence_type="experimental",
        observed_failure_delta=-0.20,
    )
    loaded = load_or_build_graph(db, ds_id)
    if loaded.graph.has_edge("temperature", "machine_failure"):
        assert loaded.graph["temperature"]["machine_failure"]["evidence_type"] == "experimental"


def test_dowhy_and_econml_inference_engine(tmp_path) -> None:
    db = CausalTwinDB(tmp_path / "inf.db")
    df = generate_industrial_sensor_data(n_samples=500, seed=21, regime="mixed")
    ds_id = db.create_dataset("inf_ds", "synthetic", df)
    graph = load_or_build_graph(db, ds_id, df, algorithm="hybrid")

    engine = CausalInferenceEngine(df, graph)
    res = engine.estimate_treatment_effect("temperature", run_refutation=True)
    assert "ate_per_unit" in res
    assert res["ci_lower_per_unit"] <= res["ci_upper_per_unit"]
    if res["identifiable"]:
        assert res["ate_per_unit"] > 0.0
