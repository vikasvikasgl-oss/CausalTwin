# CausalTwin – AI That Discovers Why a System Is Failing

**CausalTwin** is an intelligent **Causal Digital Twin** system that discovers *why* industrial machinery fails rather than merely predicting failure correlations. It separates exploratory correlation from causal structure, builds a dynamically updatable Structural Causal Model (SCM), performs prospective `do(...)` What-If simulations and retrospective Pearl Step-3 Counterfactual analyses, and recommends the **minimum-cost feasible intervention** with statistical confidence intervals and explicit provenance (observational vs. experimentally validated).

---

## 1. Project Architecture

```text
CausalTwin/
│
├── backend/
│   ├── config.py                 # Sensor bounds, thresholds, operational step caps, costs & causal tiers
│   ├── schemas.py                # Shared Pydantic request/response contracts
│   ├── database.py               # SQLite persistence (datasets, telemetry, versioned graphs, intervention logs)
│   ├── main.py                   # FastAPI REST backend with in-memory caching & startup bootstrapping
│   ├── data_generator.py         # 12,000+ record SCM telemetry generator with hidden confounders
│   ├── data_processor.py         # CSV validation, cleaning, health snapshots & DB ingestion
│   ├── causal_discovery.py       # PC, NOTEARS & DirectLiNGAM discovery, temporal lags, corr-vs-causation & SHD
│   ├── causal_inference.py       # DoWhy Backdoor + Refuters (Placebo / Random Common Cause) & EconML LinearDML
│   ├── causal_graph.py           # Dynamic NetworkX DAG, incremental confidence blending & graph diffs
│   ├── what_if_simulator.py      # Pearl do-calculus What-If simulator & Step-3 Counterfactual engine
│   ├── recommendation_engine.py  # Evidence-weighted root-cause ranking & constrained min-cost optimizer
│   ├── explanation_engine.py     # Plain-language XAI narratives, 95% CIs, assumptions & provenance
│   └── demo_scenario.py          # Live 6-stage progressive fault Demonstration Mode orchestrator
│
├── frontend/
│   ├── app.py                    # Streamlit entrypoint & dark-navy CSS loader
│   ├── dashboard.py              # 8-page industrial AI dashboard (including Demonstration Mode)
│   ├── components/
│   │   ├── api_client.py         # Typed HTTP client with automatic embedded FastAPI fallback
│   │   ├── charts.py             # Plotly DAG, radial gauge, 2x2 monitoring, corr-vs-causation & counterfactual charts
│   │   └── panels.py             # KPI header, machine status banner, abnormal table & recommendation cards
│   └── styles/
│       └── theme.css             # Dark-navy & blue/cyan industrial AI styling
│
├── data/
│   ├── sample_sensor_data.csv    # Pre-generated 12,000-row realistic industrial telemetry dataset
│   └── DATA_DICTIONARY.md        # Feature specs, ground-truth DAG & hidden confounder documentation
│
├── models/                       # Persisted CausalTwin SCM artifacts
├── tests/                        # Unit, integration, error-handling & Streamlit UI tests
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
└── README.md                     # Architecture, methodology, installation & demonstration guide
```

---

## 2. Scientific Methodology

1. **SCM Telemetry & Confounding (`data_generator.py`)**
   - Generates 12,000 chronological 5-minute records across 7 sensors (`temperature`, `vibration`, `pressure`, `motor_speed`, `operating_hours`, `lubrication_quality`, `cooling_efficiency`) plus `machine_failure`.
   - Includes multi-scenario abnormal episodes (`cooling_fouling`, `lubrication_starvation`, `overspeed_overpressure`, `compound_wear`) and two **latent common causes** (`U_ambient_demand`, `U_maintenance_backlog`) omitted from the CSV to induce realistic observational confounding.

2. **Causal Discovery vs. Correlation (`causal_discovery.py`)**
   - Strictly separated from causal effect estimation.
   - Computes exploratory Pearson, Spearman, and precision-matrix Partial Correlations (flagged as non-causal).
   - Discovers DAGs via **PC** (Fisher-Z), **NOTEARS** (continuous acyclicity optimization $\operatorname{tr}(e^{W \circ W}) - d = 0$), **DirectLiNGAM**, or **Hybrid** consensus with bootstrap resampling and lagged temporal precedence ($X_{t-1} \to Y_t \mid Y_{t-1}$).
   - Evaluates recovered DAGs against `GROUND_TRUTH_EDGES` using **Directed Precision/Recall/F1**, **Skeleton F1**, and **Structural Hamming Distance (SHD)**.

3. **Dynamic Causal Graph (`causal_graph.py`)**
   - Maintains versioned `NetworkX` DAG snapshots in SQLite. When new sensor batches arrive, computes structured **graph diffs** (`added_edges`, `removed_edges`, `strengthened_edges`, `weakened_edges`) and promotes edges verified by controlled field trials from `observational` to `experimental`.

4. **Causal Effect Estimation & Refutation (`causal_inference.py`)**
   - Uses **DoWhy** (`CausalModel` backdoor identification + `placebo_treatment_refuter` + `random_common_cause`) and **EconML** (`LinearDML`) to estimate Average & Conditional Treatment Effects with 95% confidence intervals.

5. **What-If & Retrospective Counterfactuals (`what_if_simulator.py`)**
   - **Prospective `do(X = x')`**: Severs incoming edges into intervened variables, preserves upstream non-descendants at baseline, and propagates structural changes exclusively along causal descendants in topological order.
   - **Retrospective Counterfactuals (Pearl's 3 Steps)**: *Abduction* recovers incident-specific exogenous noise residuals $U_i$, *Action* applies a counterfactual intervention, and *Prediction* estimates failure probability & **Probability of Failure Prevention**.

6. **Root-Cause Ranking & Minimum-Cost Optimization (`recommendation_engine.py`)**
   - Ranks root causes by combining counterfactual risk contribution ($\Delta P$), shortest-path bootstrap confidence, and experimental backing.
   - Searches single-sensor and multi-sensor interventions plus continuous bisection refinement under operational constraints (excluding non-intervenable `operating_hours`, enforcing max step limits, optional USD budget, and operator sensor locks) to return the **cheapest intervention** achieving the target failure risk.

---

## 3. Installation & Execution

> **Recommended Python:** Python `3.11`–`3.13` (also verified on Python `3.14.3` via `uv`).

### Step 1: Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Run the Automated Test Suite
```powershell
pytest -v
```

### Step 3: Start the FastAPI Backend (Terminal 1)
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive OpenAPI documentation is served at `http://127.0.0.1:8000/docs`.

### Step 4: Start the Streamlit Dashboard (Terminal 2)
```powershell
streamlit run frontend/app.py
```
Open the URL printed by Streamlit (default `http://localhost:8501`).
*(Note: If Streamlit is launched standalone without Uvicorn, `CausalTwinAPIClient` automatically uses an embedded in-process FastAPI backend so all features remain functional.)*

---

## 4. Demonstration Mode Instructions

1. Open the dashboard and select **Demonstration Mode** from the left sidebar navigation.
2. Choose one of the three industrial failure scenarios:
   - **Cooling System Fouling (Thermal Runaway)**
   - **Lubrication Starvation (Bearing Vibration)**
   - **Motor Overspeed & Overpressure Surge**
3. Set your **Target Failure Risk Limit** (e.g. `0.20`) and click **Run Complete Live Demonstration**.
4. CausalTwin will dynamically execute all 6 live stages against SQLite without any hardcoded outputs:
   - Stream a progressive 80-step degradation episode and update the Dynamic Causal Graph (`graph_diff`).
   - Detect the spike in failure probability and abnormal sensor conditions.
   - Rank causal root causes with supporting evidence.
   - Compare 4 prospective What-If interventions alongside a retrospective Pearl Step-3 Counterfactual (*"Would an earlier intervention have prevented this failure?"*).
   - Recommend the minimum-cost intervention with plain-language explanation, 95% confidence interval, and baseline-vs-intervention risk chart.

*(Programmatic API equivalent: `POST /api/demo/run` with `{"fault_type": "cooling_fouling", "target_failure_prob": 0.20}`.)*

---

## 5. Assumptions & Limitations

- **Causal Sufficiency**: Discovery assumes no unmeasured common causes. In our plant simulation, unobserved `U_ambient_demand` and `U_maintenance_backlog` intentionally create realistic confounding, which can introduce spurious observational edges until controlled experiments validate them.
- **Acyclicity**: Rapid physical feedback loops within a 5-minute sampling window are approximated as a DAG constrained by physical causal tiers and lagged temporal precedence.
- **Observational vs. Experimental Evidence**: Model-based estimates from passive telemetry rely on structural and additive-noise assumptions and should be confirmed with controlled field validations (logged via `Root Cause Analysis -> Log Experimentally Validated Field Intervention`).
