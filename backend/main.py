"""FastAPI backend entrypoint for CausalTwin – AI That Discovers Why a System Is Failing."""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.causal_discovery import (
    AlgorithmType,
    analyze_temporal_relationships,
    compute_exploratory_correlations,
    evaluate_against_ground_truth,
    identify_potential_root_causes,
)
from backend.causal_graph import build_and_persist_graph, load_or_build_graph
from backend.causal_inference import CausalInferenceEngine
from backend.config import DEFAULT_DB_PATH, DEFAULT_TARGET_FAILURE_PROB, SAMPLE_CSV_PATH
from backend.data_generator import generate_industrial_sensor_data, save_sample_csv
from backend.data_processor import (
    DataValidationError,
    compute_telemetry_snapshot,
    ingest_dataframe,
    normalize_and_validate_dataframe,
    parse_csv_bytes,
)
from backend.database import CausalTwinDB
from backend.demo_scenario import run_live_demonstration
from backend.recommendation_engine import InterventionRecommendationEngine
from backend.schemas import (
    BatchWhatIfRequest,
    CounterfactualRequest,
    DemoScenarioRequest,
    ExperimentalValidationRequest,
    GenerateDataRequest,
    WhatIfRequest,
)
from backend.what_if_simulator import CausalWhatIfSimulator


# In-memory caches keyed by (dataset_id, graph_version, ...) for sub-second dashboard UI
_TWIN_CACHE: Dict[tuple[int, int], CausalWhatIfSimulator] = {}
_CONFIDENCE_CACHE: Dict[tuple[int, int, int], Dict[str, Any]] = {}
_GRAPH_BUNDLE_CACHE: Dict[tuple[int, int, int, int], Dict[str, Any]] = {}
_TELEMETRY_CACHE: Dict[tuple[int, int, int, int], Dict[str, Any]] = {}


def get_db(app: FastAPI) -> CausalTwinDB:
    return app.state.db


def _get_or_fit_simulator(
    db: CausalTwinDB,
    dataset_id: int,
    df: Optional[pd.DataFrame] = None,
) -> tuple[CausalWhatIfSimulator, Any, pd.DataFrame]:
    if df is None:
        df = db.load_readings_df(dataset_id)
    graph = load_or_build_graph(db, dataset_id, df=df)
    cache_key = (dataset_id, graph.version)
    if cache_key not in _TWIN_CACHE:
        sim = CausalWhatIfSimulator(df=df, causal_graph=graph)
        sim.save_artifact(dataset_id)
        _TWIN_CACHE[cache_key] = sim
    return _TWIN_CACHE[cache_key], graph, df


def _bootstrap_default_dataset(db: CausalTwinDB) -> None:
    """Populate initial realistic industrial dataset and causal graph on first launch."""
    if db.list_datasets():
        return
    if SAMPLE_CSV_PATH.exists():
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
        df, _ = normalize_and_validate_dataframe(raw_df)
        source = "sample_csv"
    else:
        save_sample_csv(SAMPLE_CSV_PATH, n_samples=12000, seed=42, regime="mixed")
        df = generate_industrial_sensor_data(n_samples=12000, seed=42, regime="mixed")
        source = "synthetic"

    dataset_id, _ = ingest_dataframe(
        db=db,
        df=df,
        dataset_name="default_industrial_turbine",
        source=source,
    )
    graph, _ = build_and_persist_graph(
        db=db,
        dataset_id=dataset_id,
        df=df,
        algorithm="hybrid",
        n_bootstrap=15,
    )
    sim = CausalWhatIfSimulator(df=df, causal_graph=graph)
    sim.save_artifact(dataset_id)
    _TWIN_CACHE[(dataset_id, graph.version)] = sim


class RecommendRequest(BaseModel):
    dataset_id: int
    baseline_state: Dict[str, float]
    target_failure_prob: float = Field(default=DEFAULT_TARGET_FAILURE_PROB, gt=0.0, lt=1.0)
    target_risk_reduction_pp: Optional[float] = Field(default=None, ge=1.0, le=95.0)
    max_budget_usd: Optional[float] = Field(default=None, gt=0.0)
    locked_variables: List[str] = Field(default_factory=list)


class DiscoverRequest(BaseModel):
    algorithm: AlgorithmType = "hybrid"
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    n_bootstrap: int = Field(default=15, ge=3, le=50)


def create_app(db_path: Optional[str] = None, bootstrap_default: bool = True) -> FastAPI:
    """Factory creating the configured FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = CausalTwinDB(db_path or DEFAULT_DB_PATH)
        app.state.db = db
        if bootstrap_default:
            _bootstrap_default_dataset(db)
        yield
        _TWIN_CACHE.clear()
        _CONFIDENCE_CACHE.clear()
        _GRAPH_BUNDLE_CACHE.clear()
        _TELEMETRY_CACHE.clear()

    fastapi_kwargs: Dict[str, Any] = {
        "title": "CausalTwin API",
        "description": "Causal Digital Twin for industrial root-cause discovery and intervention optimization.",
        "version": "1.0.0",
        "lifespan": lifespan,
    }
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        fastapi_kwargs["telemetry"] = {
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
        }

    app = FastAPI(**fastapi_kwargs)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health_check() -> Dict[str, Any]:
        db = get_db(app)
        datasets = db.list_datasets()
        return {
            "status": "ok",
            "datasets_count": len(datasets),
            "default_dataset_id": datasets[0]["dataset_id"] if datasets else None,
        }

    @app.get("/api/datasets")
    def list_datasets() -> List[Dict[str, Any]]:
        return get_db(app).list_datasets()

    @app.post("/api/datasets/generate")
    def generate_dataset(req: GenerateDataRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            df = generate_industrial_sensor_data(
                n_samples=req.n_samples,
                seed=req.seed,
                regime=req.failure_regime,
            )
            dataset_id, total_rows = ingest_dataframe(
                db=db,
                df=df,
                dataset_name=req.dataset_name,
                source=f"synthetic_{req.failure_regime}",
                append_to_dataset_id=req.append_to_dataset_id,
            )
            full_df = db.load_readings_df(dataset_id)
            graph, discovery = build_and_persist_graph(db=db, dataset_id=dataset_id, df=full_df, algorithm="hybrid", n_bootstrap=10)
            _TWIN_CACHE.pop((dataset_id, graph.version - 1), None)
            sim = CausalWhatIfSimulator(full_df, graph)
            sim.save_artifact(dataset_id)
            _TWIN_CACHE[(dataset_id, graph.version)] = sim
            _GRAPH_BUNDLE_CACHE.clear()

            return {
                "dataset_id": dataset_id,
                "total_rows": total_rows,
                "graph_version": graph.version,
                "graph_diff": discovery.get("graph_diff", {}),
                "summary": db.get_dataset_summary(dataset_id),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/datasets/upload")
    async def upload_csv_dataset(
        file: UploadFile = File(...),
        dataset_name: str = Form("uploaded_telemetry"),
        append_to_dataset_id: Optional[int] = Form(None),
    ) -> Dict[str, Any]:
        db = get_db(app)
        try:
            content = await file.read()
            cleaned_df, warnings = parse_csv_bytes(content)
            dataset_id, total_rows = ingest_dataframe(
                db=db,
                df=cleaned_df,
                dataset_name=dataset_name or (file.filename or "uploaded_telemetry"),
                source="csv_upload",
                append_to_dataset_id=append_to_dataset_id,
            )
            full_df = db.load_readings_df(dataset_id)
            graph, _ = build_and_persist_graph(
                db=db,
                dataset_id=dataset_id,
                df=full_df,
                algorithm="hybrid",
                n_bootstrap=12,
            )
            sim = CausalWhatIfSimulator(full_df, graph)
            sim.save_artifact(dataset_id)
            _TWIN_CACHE[(dataset_id, graph.version)] = sim
            _GRAPH_BUNDLE_CACHE.clear()

            return {
                "dataset_id": dataset_id,
                "total_rows": total_rows,
                "graph_version": graph.version,
                "warnings": warnings,
                "summary": db.get_dataset_summary(dataset_id),
            }
        except DataValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/datasets/{dataset_id}/telemetry")
    def get_telemetry(
        dataset_id: int,
        limit: int = Query(default=250, ge=20, le=5000),
    ) -> Dict[str, Any]:
        db = get_db(app)
        try:
            summary = db.get_dataset_summary(dataset_id)
            stored_graph = db.get_latest_causal_graph(dataset_id)
            g_ver = stored_graph["version"] if stored_graph else 0
            t_key = (dataset_id, int(summary["row_count"]), int(limit), g_ver)
            if t_key in _TELEMETRY_CACHE:
                return _TELEMETRY_CACHE[t_key]

            full_df = db.load_readings_df(dataset_id)
            recent_df = full_df.tail(limit).copy()
            snapshot = compute_telemetry_snapshot(full_df)
            sim, graph, _ = _get_or_fit_simulator(db, dataset_id, df=full_df)
            latest_prob = sim.predict_failure_probability(snapshot["latest_state"])
            health_score = round(max(0.0, min(100.0, (1.0 - latest_prob) * 100.0)), 2)

            # Extract most recent observed failure/high-risk state from actual dataset rows
            fail_rows = full_df[full_df["machine_failure"] == 1]
            if not fail_rows.empty:
                target_row = fail_rows.iloc[-1]
            else:
                target_row = full_df.loc[full_df["temperature"].idxmax()]
            latest_failure_state = {
                col: float(target_row[col])
                for col in [
                    "temperature",
                    "vibration",
                    "pressure",
                    "motor_speed",
                    "operating_hours",
                    "lubrication_quality",
                    "cooling_efficiency",
                ]
            }
            latest_failure_prob = sim.predict_failure_probability(latest_failure_state)

            payload = {
                "summary": summary,
                "snapshot": snapshot,
                "model_failure_prob": round(latest_prob, 4),
                "model_health_score": health_score,
                "latest_failure_state": latest_failure_state,
                "latest_failure_prob": round(latest_failure_prob, 4),
                "latest_failure_index": int(target_row["reading_index"]) if "reading_index" in target_row else int(len(full_df) - 1),
                "graph_version": graph.version,
                "recent_readings": recent_df.to_dict(orient="records"),
            }
            _TELEMETRY_CACHE[(dataset_id, int(summary["row_count"]), int(limit), graph.version)] = payload
            return payload
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/datasets/{dataset_id}/preview")
    def preview_dataset(
        dataset_id: int,
        limit: int = Query(default=100, ge=10, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        db = get_db(app)
        try:
            summary = db.get_dataset_summary(dataset_id)
            full_df = db.load_readings_df(dataset_id)
            sliced = full_df.iloc[offset : offset + limit].copy()
            desc = full_df.drop(columns=["reading_index", "timestamp"], errors="ignore").describe().round(3)
            return {
                "summary": summary,
                "total_rows": int(len(full_df)),
                "rows": sliced.to_dict(orient="records"),
                "statistics": desc.reset_index().rename(columns={"index": "metric"}).to_dict(orient="records"),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/datasets/{dataset_id}/discover")
    def run_discovery(dataset_id: int, req: DiscoverRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            df = db.load_readings_df(dataset_id)
            graph, discovery = build_and_persist_graph(
                db=db,
                dataset_id=dataset_id,
                df=df,
                algorithm=req.algorithm,
                alpha=req.alpha,
                n_bootstrap=req.n_bootstrap,
            )
            sim = CausalWhatIfSimulator(df, graph)
            sim.save_artifact(dataset_id)
            _TWIN_CACHE[(dataset_id, graph.version)] = sim
            _GRAPH_BUNDLE_CACHE.clear()
            return {
                "graph_version": graph.version,
                "dataset_id": dataset_id,
                **discovery,
                "edges": graph.edges_list(),
                "notes": graph.notes,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/datasets/{dataset_id}/graph")
    def get_causal_graph(dataset_id: int) -> Dict[str, Any]:
        db = get_db(app)
        try:
            summary = db.get_dataset_summary(dataset_id)
            df = db.load_readings_df(dataset_id)
            sim, graph, _ = _get_or_fit_simulator(db, dataset_id, df=df)
            exp_count = len(db.get_experimental_validations(dataset_id))
            cache_key = (dataset_id, graph.version, int(summary["row_count"]), exp_count)
            if cache_key in _GRAPH_BUNDLE_CACHE:
                return _GRAPH_BUNDLE_CACHE[cache_key]

            snapshot = compute_telemetry_snapshot(df)
            rec_engine = InterventionRecommendationEngine(df, graph, simulator=sim)
            rc_list = rec_engine.identify_root_causes(snapshot["latest_state"])
            rc_map = {item["variable"]: item["causal_contribution"] for item in rc_list}

            stored = db.get_latest_causal_graph(dataset_id)
            comparison = stored["comparison"] if stored else []
            edges_list = graph.edges_list()
            exploratory_corrs = compute_exploratory_correlations(df)
            temporal_links = analyze_temporal_relationships(df)
            root_cause_roles = identify_potential_root_causes(edges_list, exploratory_corrs)
            benchmark = evaluate_against_ground_truth([(e["source"], e["target"]) for e in edges_list])
            bundle = {
                "graph": graph.to_snapshot_payload(
                    current_state=snapshot["latest_state"],
                    root_cause_scores=rc_map,
                ),
                "correlation_vs_causation": comparison,
                "exploratory_correlations": exploratory_corrs,
                "temporal_relationships": temporal_links,
                "potential_root_causes": root_cause_roles,
                "ground_truth_benchmark": benchmark,
                "assumptions": {
                    "causal_sufficiency": "Assumes no unmeasured common causes (note: synthetic plant includes hidden confounders U_ambient_demand & U_maintenance_backlog).",
                    "causal_faithfulness_and_markov": "Conditional independencies reflect d-separation in the DAG.",
                    "acyclicity": "Instantaneous feedback loops are approximated via causal tier ordering and lagged temporal precedence.",
                },
                "history": db.list_graph_history(dataset_id),
            }
            _GRAPH_BUNDLE_CACHE[cache_key] = bundle
            return bundle
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/datasets/{dataset_id}/inference")
    def get_causal_inference_summary(
        dataset_id: int,
        run_refutation: bool = Query(default=True),
    ) -> Dict[str, Any]:
        db = get_db(app)
        try:
            df = db.load_readings_df(dataset_id)
            graph = load_or_build_graph(db, dataset_id, df=df)
            snapshot = compute_telemetry_snapshot(df)
            engine = CausalInferenceEngine(df, graph)
            effects = engine.summarize_all_effects(
                baseline_state=snapshot["latest_state"],
                run_refutation=run_refutation,
            )
            return {
                "dataset_id": dataset_id,
                "graph_version": graph.version,
                "effects": effects,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/simulate")
    def simulate_what_if(req: WhatIfRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            ds_id = req.dataset_id
            if ds_id is None:
                datasets = db.list_datasets()
                if not datasets:
                    raise HTTPException(status_code=404, detail="No datasets available.")
                ds_id = datasets[0]["dataset_id"]

            sim, _, _ = _get_or_fit_simulator(db, ds_id)
            exp_logs = db.get_experimental_validations(ds_id)
            result = sim.simulate_intervention(
                baseline_state=req.baseline_state,
                interventions=req.interventions,
                interventions_pct=req.interventions_pct,
                pressure_unit=req.pressure_unit,
                experimental_logs=exp_logs,
                n_mc_samples=req.n_mc_samples,
            )
            for d in result["downstream_effects"]:
                if d["was_directly_intervened"]:
                    db.log_intervention(
                        dataset_id=ds_id,
                        source_variable=d["variable"],
                        target_variable="machine_failure",
                        baseline_value=float(d["baseline_value"]),
                        intervened_value=float(d["intervened_value"]),
                        evidence_type="observational",
                        predicted_failure_delta=result["failure_prob_delta"],
                        notes="What-if causal simulation",
                    )
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/simulate/batch")
    def simulate_batch_what_if(req: BatchWhatIfRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            ds_id = req.dataset_id
            if ds_id is None:
                datasets = db.list_datasets()
                if not datasets:
                    raise HTTPException(status_code=404, detail="No datasets available.")
                ds_id = datasets[0]["dataset_id"]

            sim, _, _ = _get_or_fit_simulator(db, ds_id)
            exp_logs = db.get_experimental_validations(ds_id)
            return sim.simulate_batch_scenarios(
                baseline_state=req.baseline_state,
                scenarios=[s.model_dump() for s in req.scenarios],
                pressure_unit=req.pressure_unit,
                experimental_logs=exp_logs,
                n_mc_samples=req.n_mc_samples,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/counterfactual")
    def run_counterfactual(req: CounterfactualRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            ds_id = req.dataset_id
            if ds_id is None:
                datasets = db.list_datasets()
                if not datasets:
                    raise HTTPException(status_code=404, detail="No datasets available.")
                ds_id = datasets[0]["dataset_id"]

            sim, _, _ = _get_or_fit_simulator(db, ds_id)
            exp_logs = db.get_experimental_validations(ds_id)
            return sim.run_counterfactual_analysis(
                observed_state=req.observed_state,
                observed_failure=req.observed_failure,
                counterfactual_interventions=req.counterfactual_interventions,
                counterfactual_interventions_pct=req.counterfactual_interventions_pct,
                pressure_unit=req.pressure_unit,
                experimental_logs=exp_logs,
                n_mc_samples=req.n_mc_samples,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/demo/run")
    def execute_demo_scenario(req: DemoScenarioRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            ds_id = req.dataset_id
            if ds_id is None:
                datasets = db.list_datasets()
                if not datasets:
                    raise HTTPException(status_code=404, detail="No datasets available.")
                ds_id = datasets[0]["dataset_id"]

            result = run_live_demonstration(
                db=db,
                dataset_id=ds_id,
                fault_type=req.fault_type,
                target_failure_prob=req.target_failure_prob,
                seed=req.seed,
            )
            _TWIN_CACHE.clear()
            _CONFIDENCE_CACHE.clear()
            _GRAPH_BUNDLE_CACHE.clear()
            _TELEMETRY_CACHE.clear()
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/recommend")
    def recommend_interventions(req: RecommendRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            sim, graph, df = _get_or_fit_simulator(db, req.dataset_id)
            rec_engine = InterventionRecommendationEngine(df=df, causal_graph=graph, simulator=sim)
            exp_logs = db.get_experimental_validations(req.dataset_id)
            conf_key = (req.dataset_id, graph.version, len(exp_logs))
            cached_conf = _CONFIDENCE_CACHE.get(conf_key)
            plan = rec_engine.recommend(
                baseline_state=req.baseline_state,
                target_failure_prob=req.target_failure_prob,
                target_risk_reduction_pp=req.target_risk_reduction_pp,
                max_budget_usd=req.max_budget_usd,
                locked_variables=req.locked_variables,
                experimental_logs=exp_logs,
                cached_confidence_summary=cached_conf,
            )
            if cached_conf is None and plan.get("confidence_summary"):
                _CONFIDENCE_CACHE[conf_key] = plan["confidence_summary"]
            return plan
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/interventions/validate")
    def record_experimental_validation(req: ExperimentalValidationRequest) -> Dict[str, Any]:
        db = get_db(app)
        try:
            db.get_dataset_summary(req.dataset_id)
            log_id = db.log_intervention(
                dataset_id=req.dataset_id,
                source_variable=req.source_variable,
                target_variable=req.target_variable,
                baseline_value=req.baseline_value,
                intervened_value=req.intervened_value,
                evidence_type="experimental",
                observed_failure_delta=req.observed_failure_delta,
                notes=req.notes or "Experimentally validated operator intervention",
            )
            # Rebuild/update graph snapshot with experimental edge promotion
            df = db.load_readings_df(req.dataset_id)
            graph = load_or_build_graph(db, req.dataset_id, df=df)
            new_ver = db.save_causal_graph(
                dataset_id=req.dataset_id,
                algorithm=graph.algorithm,
                nodes=graph.to_snapshot_payload()["nodes"],
                edges=graph.edges_list(),
                comparison=graph.comparison,
                notes=f"Promoted '{req.source_variable}' to experimental evidence (log #{log_id}).",
            )
            _TWIN_CACHE.clear()
            _CONFIDENCE_CACHE.clear()
            _GRAPH_BUNDLE_CACHE.clear()
            return {
                "log_id": log_id,
                "dataset_id": req.dataset_id,
                "graph_version": new_ver,
                "message": "Experimental validation recorded and causal graph updated.",
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/datasets/{dataset_id}/interventions")
    def get_interventions(dataset_id: int) -> List[Dict[str, Any]]:
        db = get_db(app)
        try:
            db.get_dataset_summary(dataset_id)
            return db.get_interventions_history(dataset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
