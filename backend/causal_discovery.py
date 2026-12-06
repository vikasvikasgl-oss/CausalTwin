"""Causal Discovery Engine for industrial sensor networks.

Strictly separated from causal effect estimation (`backend/causal_inference.py`).
Supports PC (constraint-based), NOTEARS (continuous DAG optimization), DirectLiNGAM,
and Hybrid discovery, alongside exploratory correlation/partial-correlation analysis,
lagged temporal precedence checks, bootstrap stability confidence, and ground-truth
evaluation (Precision, Recall, F1, Structural Hamming Distance).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.FCMBased.lingam import DirectLiNGAM
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from scipy import linalg, optimize, stats

from backend.config import (
    ALL_MODEL_COLUMNS,
    DEFAULT_BOOTSTRAP_SAMPLES,
    SENSOR_COLUMNS,
    SENSOR_SPECS,
    TARGET_COLUMN,
)
from backend.data_generator import GROUND_TRUTH_EDGES


AlgorithmType = Literal["pc", "notears", "lingam", "hybrid"]


def _build_pc_background_knowledge(columns: List[str]) -> BackgroundKnowledge:
    """Encode physical domain constraints: lower-tier variables cannot be caused by higher-tier ones."""
    bk = BackgroundKnowledge()
    nodes = [GraphNode(col) for col in columns]
    for i, col_i in enumerate(columns):
        tier_i = SENSOR_SPECS[col_i].causal_tier
        for j, col_j in enumerate(columns):
            if i == j:
                continue
            tier_j = SENSOR_SPECS[col_j].causal_tier
            if tier_i > tier_j:
                bk.add_forbidden_by_node(nodes[i], nodes[j])
    return bk


def analyze_temporal_relationships(
    df: pd.DataFrame,
    columns: List[str] = ALL_MODEL_COLUMNS,
    max_lag: int = 1,
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Evaluate time-lagged predictive precedence (X_{t-lag} -> Y_t | Y_{t-lag}).

    Used to capture temporal dynamics in sequential telemetry and provide empirical
    orientation hints when contemporaneous conditional independence leaves edges undirected.
    """
    if len(df) < max_lag + 30:
        return []

    work = df[columns].astype(float).reset_index(drop=True)
    # Standardize columns for comparable lagged coefficients
    std_work = (work - work.mean()) / work.std().replace(0.0, 1.0)

    temporal_links: List[Dict[str, Any]] = []
    for target in columns:
        if target == "operating_hours":
            continue
        y_t = std_work[target].iloc[max_lag:].to_numpy()
        y_lag = std_work[target].iloc[:-max_lag].to_numpy()
        for source in columns:
            if source == target or source == TARGET_COLUMN:
                continue
            if SENSOR_SPECS[source].causal_tier > SENSOR_SPECS[target].causal_tier:
                continue
            x_lag = std_work[source].iloc[:-max_lag].to_numpy()
            X = np.column_stack([np.ones(len(y_t)), y_lag, x_lag])
            try:
                fit = sm.OLS(y_t, X).fit()
                coef = float(fit.params[2])
                p_val = float(fit.pvalues[2])
                if p_val <= alpha and abs(coef) >= 0.04:
                    temporal_links.append(
                        {
                            "source": source,
                            "target": target,
                            "lag": max_lag,
                            "lag_coefficient": round(coef, 4),
                            "p_value": round(p_val, 6),
                            "interpretation": (
                                f"{source}(t-{max_lag}) precedes {target}(t) controlling for "
                                f"{target}(t-{max_lag}) (β={coef:+.3f}, p={p_val:.4g})."
                            ),
                        }
                    )
            except Exception:
                continue

    temporal_links.sort(key=lambda r: abs(r["lag_coefficient"]), reverse=True)
    return temporal_links


def _extract_pc_edges(
    data_std: np.ndarray,
    columns: List[str],
    alpha: float = 0.05,
    temporal_scores: Optional[Dict[Tuple[str, str], float]] = None,
) -> List[Tuple[str, str]]:
    """Run causal-learn PC algorithm with Fisher-Z test, tier constraints, and temporal tie-breaking."""
    bk = _build_pc_background_knowledge(columns)
    cg = pc(
        data_std,
        alpha=alpha,
        indep_test="fisherz",
        stable=True,
        background_knowledge=bk,
        show_progress=False,
        verbose=False,
        node_names=columns,
    )
    adj = cg.G.graph
    edges: List[Tuple[str, str]] = []
    n = len(columns)
    t_scores = temporal_scores or {}

    for i in range(n):
        for j in range(i + 1, n):
            u, v = columns[i], columns[j]
            if adj[j, i] == 1 and adj[i, j] == -1:
                edges.append((u, v))
            elif adj[i, j] == 1 and adj[j, i] == -1:
                edges.append((v, u))
            elif adj[i, j] == -1 and adj[j, i] == -1:
                # Undirected Markov-equivalent edge: orient by causal tier first, then temporal precedence
                tier_i = SENSOR_SPECS[u].causal_tier
                tier_j = SENSOR_SPECS[v].causal_tier
                if tier_i < tier_j:
                    edges.append((u, v))
                elif tier_j < tier_i:
                    edges.append((v, u))
                else:
                    s_uv = t_scores.get((u, v), 0.0)
                    s_vu = t_scores.get((v, u), 0.0)
                    edges.append((u, v) if s_uv >= s_vu else (v, u))
    return edges


def _extract_notears_edges(
    data_std: np.ndarray,
    columns: List[str],
    lambda1: float = 0.06,
    w_threshold: float = 0.12,
    max_iter: int = 25,
) -> List[Tuple[str, str]]:
    """Discover a linear DAG via NOTEARS continuous acyclicity optimization (Zheng et al., 2018)."""
    n_samples, d = data_std.shape

    # Enforce tier constraints via bounds: w[i, j] == 0 if tier(i) > tier(j) or i == j or i == target
    allowed = np.ones((d, d), dtype=bool)
    for i, col_i in enumerate(columns):
        for j, col_j in enumerate(columns):
            if i == j or col_i == TARGET_COLUMN or col_j == "operating_hours":
                allowed[i, j] = False
            elif SENSOR_SPECS[col_i].causal_tier > SENSOR_SPECS[col_j].causal_tier:
                allowed[i, j] = False

    def _loss(W: np.ndarray) -> Tuple[float, np.ndarray]:
        R = data_std - data_std @ W
        loss = 0.5 / n_samples * float(np.sum(R ** 2))
        G_loss = -1.0 / n_samples * (data_std.T @ R)
        return loss, G_loss

    def _h(W: np.ndarray) -> Tuple[float, np.ndarray]:
        E = linalg.expm(W * W)
        h_val = float(np.trace(E) - d)
        G_h = E.T * W * 2.0
        return h_val, G_h

    def _adj(w_vec: np.ndarray) -> np.ndarray:
        return (w_vec[: d * d] - w_vec[d * d :]).reshape(d, d)

    def _func(w_vec: np.ndarray, rho: float, alpha_lag: float) -> Tuple[float, np.ndarray]:
        W = _adj(w_vec)
        loss, G_loss = _loss(W)
        h_val, G_h = _h(W)
        obj = loss + 0.5 * rho * h_val * h_val + alpha_lag * h_val + lambda1 * float(w_vec.sum())
        G_smooth = G_loss + (rho * h_val + alpha_lag) * G_h
        g_vec = np.concatenate((G_smooth.ravel(), -G_smooth.ravel())) + lambda1
        return obj, g_vec

    bounds = []
    for sign in (1, -1):
        for i in range(d):
            for j in range(d):
                bounds.append((0.0, None) if allowed[i, j] else (0.0, 0.0))

    w_est = np.zeros(2 * d * d, dtype=float)
    rho, alpha_lag, h_val = 1.0, 0.0, np.inf

    for _ in range(max_iter):
        sol = optimize.minimize(
            _func,
            w_est,
            args=(rho, alpha_lag),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
        )
        w_est = sol.x
        h_new, _ = _h(_adj(w_est))
        if h_new > 0.25 * h_val:
            rho *= 10.0
        else:
            alpha_lag += rho * h_new
        h_val = h_new
        if h_val <= 1e-7 or rho >= 1e12:
            break

    W_final = _adj(w_est)
    edges: List[Tuple[str, str]] = []
    for i in range(d):
        for j in range(d):
            if allowed[i, j] and abs(float(W_final[i, j])) >= w_threshold:
                edges.append((columns[i], columns[j]))
    return edges


def _extract_lingam_edges(
    data_std: np.ndarray,
    columns: List[str],
    threshold: float = 0.08,
) -> List[Tuple[str, str]]:
    """Run DirectLiNGAM with causal-tier prior knowledge matrix."""
    n = len(columns)
    prior = np.full((n, n), -1, dtype=int)
    for i, col_i in enumerate(columns):
        for j, col_j in enumerate(columns):
            if i == j:
                prior[j, i] = 0
            elif SENSOR_SPECS[col_i].causal_tier > SENSOR_SPECS[col_j].causal_tier:
                prior[j, i] = 0

    model = DirectLiNGAM(random_state=42, prior_knowledge=prior)
    model.fit(data_std)
    b_mat = model.adjacency_matrix_

    edges: List[Tuple[str, str]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if abs(float(b_mat[j, i])) >= threshold:
                if SENSOR_SPECS[columns[i]].causal_tier <= SENSOR_SPECS[columns[j]].causal_tier:
                    edges.append((columns[i], columns[j]))
    return edges


def _enforce_dag(edges_with_scores: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Project discovered edges onto a valid acyclic DAG."""
    graph = nx.DiGraph()
    for col in ALL_MODEL_COLUMNS:
        graph.add_node(col)

    sorted_edges = sorted(
        edges_with_scores,
        key=lambda e: (e["confidence"], abs(e["weight"])),
        reverse=True,
    )
    accepted: List[Dict[str, Any]] = []
    for edge in sorted_edges:
        src, dst = edge["source"], edge["target"]
        if src == dst or dst == "operating_hours" or src == TARGET_COLUMN:
            continue
        graph.add_edge(src, dst)
        if nx.is_directed_acyclic_graph(graph):
            accepted.append(edge)
        else:
            graph.remove_edge(src, dst)
    return accepted


def _compute_structural_edge_metrics(
    df: pd.DataFrame,
    edge_pairs: List[Tuple[str, str]],
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Compute standardized structural association and conditional significance along DAG edges.

    Note: These values summarize structural dependence in the discovered graph for ranking
    and visualization only. Formal causal effect estimation (ATE/CATE) is performed separately
    in `backend/causal_inference.py`.
    """
    df_std = (df[ALL_MODEL_COLUMNS] - df[ALL_MODEL_COLUMNS].mean()) / df[ALL_MODEL_COLUMNS].std().replace(0, 1.0)
    parents_map: Dict[str, List[str]] = {col: [] for col in ALL_MODEL_COLUMNS}
    for src, dst in edge_pairs:
        if src not in parents_map[dst]:
            parents_map[dst].append(src)

    stats_by_edge: Dict[Tuple[str, str], Dict[str, float]] = {}
    for target, parents in parents_map.items():
        if not parents:
            continue
        X_raw = sm.add_constant(df[parents], has_constant="add")
        X_std = sm.add_constant(df_std[parents], has_constant="add")
        try:
            fit_raw = sm.OLS(df[target].astype(float), X_raw).fit()
            fit_std = sm.OLS(df_std[target].astype(float), X_std).fit()
            for p in parents:
                stats_by_edge[(p, target)] = {
                    "weight": float(np.clip(fit_std.params.get(p, 0.0), -1.0, 1.0)),
                    "raw_effect": float(fit_raw.params.get(p, 0.0)),
                    "p_value": float(fit_std.pvalues.get(p, 1.0)),
                }
        except Exception:
            for p in parents:
                corr = float(df[p].corr(df[target]) or 0.0)
                stats_by_edge[(p, target)] = {"weight": corr, "raw_effect": corr, "p_value": 0.05}
    return stats_by_edge


def compute_exploratory_correlations(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute Pearson, Spearman, and Partial Correlation matrices as exploratory statistics only."""
    work = df[ALL_MODEL_COLUMNS].astype(float)
    pearson_mat = work.corr(method="pearson").round(4)
    spearman_mat = work.corr(method="spearman").round(4)

    # Partial correlation via regularized precision matrix (controls for all other observed variables)
    corr_np = pearson_mat.to_numpy(dtype=float) + np.eye(len(ALL_MODEL_COLUMNS)) * 1e-6
    prec = np.linalg.pinv(corr_np)
    diag = np.sqrt(np.maximum(np.diag(prec), 1e-12))
    pcorr = -prec / np.outer(diag, diag)
    np.fill_diagonal(pcorr, 1.0)
    partial_df = pd.DataFrame(np.round(pcorr, 4), index=ALL_MODEL_COLUMNS, columns=ALL_MODEL_COLUMNS)

    return {
        "disclaimer": (
            "Exploratory correlations reflect statistical association only (including indirect "
            "mediation and latent confounding) and must not be treated as proof of causation."
        ),
        "pearson_with_failure": {
            col: float(pearson_mat.loc[col, TARGET_COLUMN]) for col in SENSOR_COLUMNS
        },
        "spearman_with_failure": {
            col: float(spearman_mat.loc[col, TARGET_COLUMN]) for col in SENSOR_COLUMNS
        },
        "partial_corr_with_failure": {
            col: float(partial_df.loc[col, TARGET_COLUMN]) for col in SENSOR_COLUMNS
        },
        "pearson_matrix": pearson_mat.to_dict(),
        "partial_corr_matrix": partial_df.to_dict(),
    }


def evaluate_against_ground_truth(
    discovered_edges: Sequence[Tuple[str, str]],
    ground_truth_edges: Sequence[Tuple[str, str]] = GROUND_TRUTH_EDGES,
) -> Dict[str, Any]:
    """Benchmark discovered DAG edges against the known synthetic SCM using Precision, Recall, F1, and SHD."""
    disc_set = set(discovered_edges)
    true_set = set(ground_truth_edges)

    tp_edges = sorted(disc_set & true_set)
    # Reversed edges: (u, v) discovered when (v, u) is in ground truth
    reversed_edges = sorted((u, v) for (u, v) in (disc_set - true_set) if (v, u) in true_set)
    rev_true_counterparts = {(v, u) for (u, v) in reversed_edges}

    fp_edges = sorted((disc_set - true_set) - {(u, v) for (u, v) in reversed_edges})
    fn_edges = sorted((true_set - disc_set) - rev_true_counterparts)

    tp = len(tp_edges)
    fp = len(fp_edges) + len(reversed_edges)
    fn = len(fn_edges) + len(reversed_edges)

    precision = tp / len(disc_set) if disc_set else 0.0
    recall = tp / len(true_set) if true_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Structural Hamming Distance: additions (fp_extra) + deletions (fn_extra) + reversals (1 each)
    shd = len(fp_edges) + len(fn_edges) + len(reversed_edges)

    # Skeleton (undirected) metrics
    disc_skel = {tuple(sorted(e)) for e in disc_set}
    true_skel = {tuple(sorted(e)) for e in true_set}
    skel_tp = len(disc_skel & true_skel)
    skel_prec = skel_tp / len(disc_skel) if disc_skel else 0.0
    skel_rec = skel_tp / len(true_skel) if true_skel else 0.0
    skel_f1 = (2 * skel_prec * skel_rec / (skel_prec + skel_rec)) if (skel_prec + skel_rec) > 0 else 0.0

    return {
        "directed_precision": round(precision, 4),
        "directed_recall": round(recall, 4),
        "directed_f1": round(f1, 4),
        "skeleton_precision": round(skel_prec, 4),
        "skeleton_recall": round(skel_rec, 4),
        "skeleton_f1": round(skel_f1, 4),
        "structural_hamming_distance": int(shd),
        "true_positives_count": tp,
        "false_positives_count": len(fp_edges),
        "false_negatives_count": len(fn_edges),
        "reversed_count": len(reversed_edges),
        "true_positives": [f"{u}->{v}" for u, v in tp_edges],
        "false_positives": [f"{u}->{v}" for u, v in fp_edges],
        "false_negatives": [f"{u}->{v}" for u, v in fn_edges],
        "reversed_edges": [f"{u}->{v}" for u, v in reversed_edges],
    }


def identify_potential_root_causes(
    dag_edges: List[Dict[str, Any]],
    exploratory_corrs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Classify sensors into direct causes, upstream root causes, or non-causal correlates."""
    g = nx.DiGraph()
    g.add_nodes_from(ALL_MODEL_COLUMNS)
    for e in dag_edges:
        g.add_edge(e["source"], e["target"], weight=float(e["weight"]), confidence=float(e["confidence"]))

    pearson_map = exploratory_corrs["pearson_with_failure"]
    partial_map = exploratory_corrs["partial_corr_with_failure"]

    root_causes: List[Dict[str, Any]] = []
    for var in SENSOR_COLUMNS:
        paths = list(nx.all_simple_paths(g, source=var, target=TARGET_COLUMN)) if nx.has_path(g, var, TARGET_COLUMN) else []
        is_direct = g.has_edge(var, TARGET_COLUMN)
        is_ancestor = bool(paths)
        if is_direct:
            role = "direct_cause"
        elif is_ancestor:
            role = "upstream_root_cause"
        else:
            role = "non_causal_correlate"

        # Source nodes (in_degree == 0 among sensors) with paths to failure are deep root drivers
        is_root_driver = is_ancestor and (g.in_degree(var) == 0)
        root_causes.append(
            {
                "variable": var,
                "role": role,
                "is_root_driver": is_root_driver,
                "intervenable": SENSOR_SPECS[var].intervenable,
                "pearson_corr": pearson_map[var],
                "partial_corr": partial_map[var],
                "causal_paths_to_failure": [" -> ".join(p) for p in paths],
                "shortest_path_length": min((len(p) - 1 for p in paths), default=None),
            }
        )

    role_order = {"direct_cause": 0, "upstream_root_cause": 1, "non_causal_correlate": 2}
    root_causes.sort(key=lambda r: (role_order[r["role"]], -abs(r["partial_corr"])))
    return root_causes


def compute_correlation_vs_causation(
    df: pd.DataFrame,
    dag_edges: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Contrast raw correlation with discovered structural paths to machine_failure."""
    g = nx.DiGraph()
    g.add_nodes_from(ALL_MODEL_COLUMNS)
    for e in dag_edges:
        g.add_edge(e["source"], e["target"], weight=float(e["weight"]))

    items: List[Dict[str, Any]] = []
    for var in SENSOR_COLUMNS:
        pearson_r, _ = stats.pearsonr(df[var], df[TARGET_COLUMN])
        spearman_r, _ = stats.spearmanr(df[var], df[TARGET_COLUMN])

        direct_eff = float(g[var][TARGET_COLUMN]["weight"]) if g.has_edge(var, TARGET_COLUMN) else 0.0
        total_eff = 0.0
        has_path = nx.has_path(g, var, TARGET_COLUMN)
        if has_path:
            for path in nx.all_simple_paths(g, source=var, target=TARGET_COLUMN):
                path_prod = 1.0
                for u, v in zip(path[:-1], path[1:]):
                    path_prod *= float(g[u][v]["weight"])
                total_eff += path_prod

        is_direct = g.has_edge(var, TARGET_COLUMN)
        is_indirect = has_path and not is_direct
        spurious_gap = abs(abs(float(pearson_r)) - abs(total_eff))

        if is_direct:
            interp = (
                f"Direct physical driver of failure (structural edge β={direct_eff:+.3f}; "
                f"exploratory Pearson r={pearson_r:+.3f})."
            )
        elif is_indirect:
            interp = (
                f"Indirect upstream cause: correlates at r={pearson_r:+.3f}, acting through "
                f"intermediate sensors (path-summed structural score {total_eff:+.3f})."
            )
        else:
            interp = (
                f"Confounded / non-causal correlate (r={pearson_r:+.3f}) with no discovered "
                f"directed causal path to failure."
            )

        items.append(
            {
                "variable": var,
                "pearson_corr_with_failure": round(float(pearson_r), 4),
                "spearman_corr_with_failure": round(float(spearman_r), 4),
                "direct_causal_effect": round(direct_eff, 4),
                "total_causal_effect": round(total_eff, 4),
                "is_direct_cause": bool(is_direct),
                "is_indirect_cause": bool(is_indirect),
                "spurious_gap": round(float(spurious_gap), 4),
                "interpretation": interp,
            }
        )

    items.sort(key=lambda x: abs(x["total_causal_effect"]), reverse=True)
    return items


def discover_causal_structure(
    df: pd.DataFrame,
    algorithm: AlgorithmType = "hybrid",
    alpha: float = 0.05,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = 42,
    evaluate_ground_truth: bool = True,
) -> Dict[str, Any]:
    """Run causal structure discovery, temporal analysis, bootstrap stability, and DAG benchmarking."""
    work_df = df[ALL_MODEL_COLUMNS].astype(float).copy()
    rng = np.random.default_rng(seed)
    for col in ALL_MODEL_COLUMNS:
        if work_df[col].std() < 1e-8:
            work_df[col] = work_df[col] + rng.normal(0.0, 1e-4, size=len(work_df))

    # 1. Exploratory correlation & partial correlation analysis (strictly non-causal)
    exploratory_corrs = compute_exploratory_correlations(work_df)

    # 2. Temporal precedence analysis on chronologically ordered telemetry
    temporal_links = analyze_temporal_relationships(work_df, ALL_MODEL_COLUMNS, max_lag=1, alpha=alpha)
    temporal_score_map = {(r["source"], r["target"]): abs(r["lag_coefficient"]) for r in temporal_links}

    def _run_once(sample_df: pd.DataFrame) -> List[Tuple[str, str]]:
        std_mat = (
            (sample_df - sample_df.mean()) / sample_df.std().replace(0, 1.0)
        ).to_numpy(dtype=float)
        if algorithm == "pc":
            return _extract_pc_edges(std_mat, ALL_MODEL_COLUMNS, alpha=alpha, temporal_scores=temporal_score_map)
        if algorithm == "notears":
            return _extract_notears_edges(std_mat, ALL_MODEL_COLUMNS)
        if algorithm == "lingam":
            return _extract_lingam_edges(std_mat, ALL_MODEL_COLUMNS)
        # Hybrid: PC skeleton/constraints + NOTEARS continuous acyclicity discovery
        pc_edges = set(_extract_pc_edges(std_mat, ALL_MODEL_COLUMNS, alpha=alpha, temporal_scores=temporal_score_map))
        notears_edges = set(_extract_notears_edges(std_mat, ALL_MODEL_COLUMNS, lambda1=0.07, w_threshold=0.14))
        return list(pc_edges | notears_edges)

    # Subsample up to 2,500 rows per discovery pass for responsive execution on 10k+ datasets
    disc_df = (
        work_df.sample(n=2500, random_state=seed).reset_index(drop=True)
        if len(work_df) > 2500
        else work_df
    )
    full_edges = _run_once(disc_df)
    edge_counts: Dict[Tuple[str, str], int] = {e: 1 for e in full_edges}

    n_boot = max(1, int(n_bootstrap))
    boot_size = min(len(work_df), 2500)
    for _ in range(n_boot):
        boot_idx = rng.integers(0, len(work_df), size=boot_size)
        boot_df = work_df.iloc[boot_idx].reset_index(drop=True)
        for edge in _run_once(boot_df):
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    denom = float(n_boot + 1)
    candidate_pairs = [
        edge for edge, count in edge_counts.items()
        if (count / denom) >= 0.35
    ]
    if not candidate_pairs:
        candidate_pairs = full_edges

    structural_stats = _compute_structural_edge_metrics(work_df, candidate_pairs)
    raw_edges: List[Dict[str, Any]] = []
    for src, dst in candidate_pairs:
        st = structural_stats.get((src, dst), {"weight": 0.0, "raw_effect": 0.0, "p_value": 1.0})
        if abs(st["weight"]) < 0.04 and st["p_value"] > 0.15:
            continue
        conf = round(min(1.0, edge_counts.get((src, dst), 1) / denom), 4)
        raw_edges.append(
            {
                "source": src,
                "target": dst,
                "weight": round(st["weight"], 4),
                "raw_effect": round(st["raw_effect"], 5),
                "confidence": conf,
                "p_value": round(st["p_value"], 6),
                "temporal_lag_support": round(temporal_score_map.get((src, dst), 0.0), 4),
                "evidence_type": "observational",
                "is_direct_to_failure": dst == TARGET_COLUMN,
            }
        )

    dag_edges = _enforce_dag(raw_edges)
    g = nx.DiGraph()
    g.add_nodes_from(ALL_MODEL_COLUMNS)
    for e in dag_edges:
        g.add_edge(e["source"], e["target"])

    comparison = compute_correlation_vs_causation(work_df, dag_edges)
    potential_root_causes = identify_potential_root_causes(dag_edges, exploratory_corrs)
    benchmark = (
        evaluate_against_ground_truth([(e["source"], e["target"]) for e in dag_edges])
        if evaluate_ground_truth
        else None
    )

    avg_conf = round(sum(e["confidence"] for e in dag_edges) / len(dag_edges), 4) if dag_edges else 0.0

    return {
        "algorithm": algorithm,
        "nodes": list(ALL_MODEL_COLUMNS),
        "edges": dag_edges,
        "topological_order": list(nx.topological_sort(g)),
        "exploratory_correlations": exploratory_corrs,
        "correlation_vs_causation": comparison,
        "temporal_relationships": temporal_links,
        "potential_root_causes": potential_root_causes,
        "ground_truth_benchmark": benchmark,
        "assumptions": {
            "causal_sufficiency": (
                "Assumes no unmeasured common causes. NOTE: Synthetic telemetry intentionally includes "
                "hidden confounders (U_ambient_demand, U_maintenance_backlog), which can induce extra "
                "spurious edges among confounded sensors."
            ),
            "causal_faithfulness_and_markov": (
                "Assumes conditional independencies in the data distribution reflect d-separation in the DAG."
            ),
            "acyclicity": (
                "Assumes a Directed Acyclic Graph within each 5-minute observation window; rapid physical "
                "feedback loops are resolved via physical tier ordering and lagged temporal precedence."
            ),
            "parametric_and_stationarity": (
                "PC (Fisher-Z) and NOTEARS assume approximate linearity/Gaussianity over the sampled window; "
                "DirectLiNGAM relies on non-Gaussian additive noise."
            ),
        },
        "limitations": [
            "Causal discovery identifies graph structure only; it does not quantify interventional ATE/CATE (see causal_inference.py).",
            "Unobserved confounders (ambient demand, maintenance backlog) violate causal sufficiency and may produce false-positive edges.",
            "Binary machine_failure violates strict Gaussianity in Fisher-Z tests, mitigated here via bootstrap consensus and physical sink constraints.",
        ],
        "confidence_summary": {
            "average_edge_confidence": avg_conf,
            "bootstrap_resamples": n_boot,
            "alpha": alpha,
            "sample_size_total": int(len(work_df)),
            "sample_size_discovery_pass": int(len(disc_df)),
        },
        "sample_size": int(len(work_df)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
