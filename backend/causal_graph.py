"""Dynamic Causal Graph manager using NetworkX with incremental updates and versioning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

from backend.causal_discovery import AlgorithmType, discover_causal_structure
from backend.config import ALL_MODEL_COLUMNS, SENSOR_SPECS, TARGET_COLUMN
from backend.database import CausalTwinDB


class DynamicCausalGraph:
    """Manages a versioned, dynamically updatable causal DAG backed by NetworkX and SQLite."""

    def __init__(
        self,
        dataset_id: int,
        edges: List[Dict[str, Any]],
        comparison: Optional[List[Dict[str, Any]]] = None,
        algorithm: str = "hybrid",
        version: int = 1,
        updated_at: str = "",
        notes: str = "",
    ) -> None:
        self.dataset_id = dataset_id
        self.algorithm = algorithm
        self.version = version
        self.updated_at = updated_at
        self.notes = notes
        self.comparison = comparison or []
        self.graph = nx.DiGraph()
        self._build_graph(edges)

    def _build_graph(self, edges: List[Dict[str, Any]]) -> None:
        """Populate NetworkX DiGraph nodes and edges while guaranteeing acyclicity."""
        self.graph.clear()
        for col in ALL_MODEL_COLUMNS:
            spec = SENSOR_SPECS[col]
            self.graph.add_node(
                col,
                display_name=spec.display_name,
                unit=spec.unit,
                nominal_mean=spec.nominal_mean,
                warning_threshold=spec.warning_threshold,
                critical_threshold=spec.critical_threshold,
                intervenable=spec.intervenable,
                causal_tier=spec.causal_tier,
            )

        sorted_edges = sorted(
            edges,
            key=lambda e: (float(e.get("confidence", 0.5)), abs(float(e.get("weight", 0.0)))),
            reverse=True,
        )
        for edge in sorted_edges:
            src = edge["source"]
            dst = edge["target"]
            if src not in self.graph or dst not in self.graph or src == dst:
                continue
            self.graph.add_edge(
                src,
                dst,
                weight=float(edge.get("weight", 0.0)),
                raw_effect=float(edge.get("raw_effect", edge.get("weight", 0.0))),
                confidence=float(edge.get("confidence", 0.5)),
                p_value=edge.get("p_value"),
                evidence_type=edge.get("evidence_type", "observational"),
                is_direct_to_failure=(dst == TARGET_COLUMN),
            )
            if not nx.is_directed_acyclic_graph(self.graph):
                self.graph.remove_edge(src, dst)

    def edges_list(self) -> List[Dict[str, Any]]:
        """Serialize edges in schema-compatible dictionary format."""
        result: List[Dict[str, Any]] = []
        for u, v, data in self.graph.edges(data=True):
            result.append(
                {
                    "source": u,
                    "target": v,
                    "weight": round(float(data.get("weight", 0.0)), 4),
                    "raw_effect": round(float(data.get("raw_effect", 0.0)), 5),
                    "confidence": round(float(data.get("confidence", 0.5)), 4),
                    "p_value": data.get("p_value"),
                    "evidence_type": data.get("evidence_type", "observational"),
                    "is_direct_to_failure": bool(v == TARGET_COLUMN),
                }
            )
        result.sort(key=lambda e: abs(e["weight"]), reverse=True)
        return result

    def to_dot_string(self) -> str:
        """Export the causal DAG as a Graphviz DOT string for DoWhy CausalModel."""
        lines = ["digraph {"]
        for node in self.graph.nodes:
            lines.append(f"  {node};")
        for u, v in self.graph.edges:
            lines.append(f"  {u} -> {v};")
        lines.append("}")
        return "\n".join(lines)

    def get_paths_to_failure(self, variable: str) -> List[List[str]]:
        """Return all simple directed causal paths from a sensor variable to machine_failure."""
        if variable not in self.graph or TARGET_COLUMN not in self.graph:
            return []
        if variable == TARGET_COLUMN:
            return [[TARGET_COLUMN]]
        if not nx.has_path(self.graph, variable, TARGET_COLUMN):
            return []
        return list(nx.all_simple_paths(self.graph, source=variable, target=TARGET_COLUMN))

    def compute_total_effect_to_failure(self, variable: str) -> float:
        """Compute path-product standardized effect from a variable to machine_failure."""
        total = 0.0
        for path in self.get_paths_to_failure(variable):
            prod = 1.0
            for u, v in zip(path[:-1], path[1:]):
                prod *= float(self.graph[u][v].get("weight", 0.0))
            total += prod
        return float(total)

    def apply_experimental_validations(self, validations: List[Dict[str, Any]]) -> None:
        """Promote graph edges confirmed by experimental intervention logs."""
        validated_sources = {
            (v["source_variable"], v.get("target_variable", TARGET_COLUMN))
            for v in validations
        }
        for u, v, data in self.graph.edges(data=True):
            if (u, v) in validated_sources or (
                (u, TARGET_COLUMN) in validated_sources and v == TARGET_COLUMN
            ):
                data["evidence_type"] = "experimental"
                data["confidence"] = round(min(1.0, max(float(data.get("confidence", 0.7)), 0.92)), 4)

    def to_snapshot_payload(
        self,
        current_state: Optional[Dict[str, float]] = None,
        root_cause_scores: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Build complete graph payload for API responses and interactive visualization."""
        rc_scores = root_cause_scores or {}
        cur = current_state or {}
        nodes_payload: List[Dict[str, Any]] = []
        for node_id, attrs in self.graph.nodes(data=True):
            nodes_payload.append(
                {
                    "id": node_id,
                    "display_name": attrs["display_name"],
                    "unit": attrs["unit"],
                    "current_value": cur.get(node_id),
                    "nominal_mean": attrs["nominal_mean"],
                    "warning_threshold": attrs["warning_threshold"],
                    "critical_threshold": attrs["critical_threshold"],
                    "intervenable": attrs["intervenable"],
                    "causal_tier": attrs["causal_tier"],
                    "root_cause_score": round(float(rc_scores.get(node_id, 0.0)), 4),
                }
            )
        return {
            "graph_version": self.version,
            "dataset_id": self.dataset_id,
            "algorithm": self.algorithm,
            "nodes": nodes_payload,
            "edges": self.edges_list(),
            "updated_at": self.updated_at,
            "notes": self.notes,
        }


def compute_graph_diff(
    prior_edges: Optional[List[Dict[str, Any]]],
    new_edges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare two causal graph snapshots and summarize structural & strength changes."""
    if not prior_edges:
        return {
            "has_prior": False,
            "added_edges": [f"{e['source']} -> {e['target']}" for e in new_edges],
            "removed_edges": [],
            "strengthened_edges": [],
            "weakened_edges": [],
            "total_structural_changes": len(new_edges),
        }

    prior_map = {(e["source"], e["target"]): e for e in prior_edges}
    new_map = {(e["source"], e["target"]): e for e in new_edges}
    prior_keys = set(prior_map.keys())
    new_keys = set(new_map.keys())

    added = sorted([f"{s} -> {t}" for s, t in (new_keys - prior_keys)])
    removed = sorted([f"{s} -> {t}" for s, t in (prior_keys - new_keys)])

    strengthened: List[Dict[str, Any]] = []
    weakened: List[Dict[str, Any]] = []
    for k in sorted(prior_keys & new_keys):
        dw = float(new_map[k]["weight"]) - float(prior_map[k]["weight"])
        dc = float(new_map[k]["confidence"]) - float(prior_map[k]["confidence"])
        if abs(dw) >= 0.02 or abs(dc) >= 0.05:
            entry = {
                "edge": f"{k[0]} -> {k[1]}",
                "delta_weight": round(dw, 4),
                "delta_confidence": round(dc, 4),
            }
            if abs(float(new_map[k]["weight"])) >= abs(float(prior_map[k]["weight"])):
                strengthened.append(entry)
            else:
                weakened.append(entry)

    return {
        "has_prior": True,
        "added_edges": added,
        "removed_edges": removed,
        "strengthened_edges": strengthened,
        "weakened_edges": weakened,
        "total_structural_changes": len(added) + len(removed),
    }


def build_and_persist_graph(
    db: CausalTwinDB,
    dataset_id: int,
    df: pd.DataFrame,
    algorithm: AlgorithmType = "hybrid",
    alpha: float = 0.05,
    n_bootstrap: int = 20,
) -> Tuple[DynamicCausalGraph, Dict[str, Any]]:
    """Run causal discovery on telemetry, blend with any prior graph, and persist a new version."""
    prior_snapshot = db.get_latest_causal_graph(dataset_id)
    discovery = discover_causal_structure(
        df=df,
        algorithm=algorithm,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
    )

    new_edges = discovery["edges"]
    notes = f"Discovered from {len(df)} samples via {algorithm}."
    diff = compute_graph_diff(prior_snapshot["edges"] if prior_snapshot else None, new_edges)

    # If a prior graph exists, blend edge confidence smoothly and report incremental changes
    if prior_snapshot is not None:
        prior_map = {
            (e["source"], e["target"]): e for e in prior_snapshot["edges"]
        }
        for edge in new_edges:
            key = (edge["source"], edge["target"])
            if key in prior_map:
                prev_conf = float(prior_map[key].get("confidence", edge["confidence"]))
                edge["confidence"] = round(0.4 * prev_conf + 0.6 * float(edge["confidence"]), 4)
                if prior_map[key].get("evidence_type") == "experimental":
                    edge["evidence_type"] = "experimental"

        diff = compute_graph_diff(prior_snapshot["edges"], new_edges)
        notes = (
            f"Incremental update on {len(df)} samples ({algorithm}). "
            f"Added: {diff['added_edges'] or 'none'}; Removed: {diff['removed_edges'] or 'none'}."
        )
    discovery["graph_diff"] = diff

    validations = db.get_experimental_validations(dataset_id)
    dynamic_graph = DynamicCausalGraph(
        dataset_id=dataset_id,
        edges=new_edges,
        comparison=discovery["correlation_vs_causation"],
        algorithm=algorithm,
        notes=notes,
    )
    dynamic_graph.apply_experimental_validations(validations)

    final_edges = dynamic_graph.edges_list()
    nodes_meta = dynamic_graph.to_snapshot_payload()["nodes"]
    version = db.save_causal_graph(
        dataset_id=dataset_id,
        algorithm=algorithm,
        nodes=nodes_meta,
        edges=final_edges,
        comparison=discovery["correlation_vs_causation"],
        notes=notes,
    )
    dynamic_graph.version = version
    dynamic_graph.updated_at = discovery["created_at"]

    return dynamic_graph, discovery


def load_or_build_graph(
    db: CausalTwinDB,
    dataset_id: int,
    df: Optional[pd.DataFrame] = None,
    algorithm: AlgorithmType = "hybrid",
) -> DynamicCausalGraph:
    """Load the latest persisted causal graph for a dataset or discover one if missing."""
    snap = db.get_latest_causal_graph(dataset_id)
    if snap is not None:
        graph = DynamicCausalGraph(
            dataset_id=dataset_id,
            edges=snap["edges"],
            comparison=snap["comparison"],
            algorithm=snap["algorithm"],
            version=snap["version"],
            updated_at=snap["created_at"],
            notes=snap["notes"],
        )
        graph.apply_experimental_validations(db.get_experimental_validations(dataset_id))
        return graph

    if df is None:
        df = db.load_readings_df(dataset_id)
    graph, _ = build_and_persist_graph(db=db, dataset_id=dataset_id, df=df, algorithm=algorithm)
    return graph
