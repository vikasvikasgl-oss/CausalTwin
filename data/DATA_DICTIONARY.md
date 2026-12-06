# CausalTwin Industrial Telemetry Data Dictionary

This document defines every observed feature, unit, operating threshold, hidden confounder, and ground-truth causal mechanism in `sample_sensor_data.csv` (12,000 simulated 5-minute industrial rotating-machine records).

---

## 1. Observed Feature Specifications

| Feature | Type | Unit | Physical Range | Normal Baseline | Warning / Critical Threshold | Controllable (`do()`) | Role in CausalTwin |
|---|---|---|---|---|---|---|---|
| `timestamp` | ISO-8601 String | UTC | Sequential (5-min step) | — | — | No | Chronological telemetry index |
| `operating_hours` | Float | `hrs` | `[0, 15000]` | `~3200 ± 1800` | Warn ≥ `6000` / Crit ≥ `8500` | No (Historical wear) | Root exogenous wear driver degrading lubrication, cooling, and bearings |
| `motor_speed` | Float | `RPM` | `[600, 3600]` | `~1800 ± 280` | Warn ≥ `2350` / Crit ≥ `2750` | Yes (VFD throttle) | Upstream operational load driving heat, vibration, and discharge pressure |
| `lubrication_quality` | Float | `idx` (0–100) | `[10, 100]` | `~84 ± 12` | Warn ≤ `60` / Crit ≤ `42` | Yes (Filtration / top-up) | Protects bearings; degradation causes dry-friction heat and vibration spikes |
| `cooling_efficiency` | Float | `%` (0–100) | `[15, 100]` | `~85 ± 11` | Warn ≤ `64` / Crit ≤ `46` | Yes (Chiller / fan flow) | Controls heat dissipation; fouling drives thermal runaway |
| `temperature` | Float | `°C` | `[20, 145]` | `~68 ± 11.5` | Warn ≥ `85` / Crit ≥ `98` | Yes (Aux cooling) | Core thermal state; causes shaft expansion, pressure rise, and direct failure |
| `vibration` | Float | `mm/s` | `[0.2, 18.0]` | `~3.3 ± 1.5` | Warn ≥ `5.6` / Crit ≥ `7.8` | Yes (Balancing / damping) | Core mechanical stress state; directly drives fatigue/bearing failure |
| `pressure` | Float | `bar` | `[1.0, 22.0]` | `~7.6 ± 1.7` | Warn ≥ `10.6` / Crit ≥ `12.8` | Yes (Relief valve) | Hydraulic/gas load; directly drives seal rupture / overpressure failure |
| `machine_failure` | Binary (`0/1`) | flag | `{0, 1}` | Failure rate `~10–15%` | Target `< 0.10` prob | No (Target outcome) | Observed machine failure event caused by thermal, vibration, and pressure stress |

---

## 2. Underlying Structural Causal Model (Ground-Truth DAG)

The dataset is generated from a known Structural Causal Model so causal discovery algorithms (`PC`, `DirectLiNGAM`, `Hybrid`) can be benchmarked against true causal links:

### Directed Causal Edges (Observed Variables)
1. `operating_hours -> lubrication_quality` (oil oxidation and seal wear over runtime)
2. `operating_hours -> cooling_efficiency` (radiator/heat-exchanger fouling over runtime)
3. `operating_hours -> vibration` (cumulative bearing raceway wear)
4. `motor_speed -> temperature` (frictional and electrical heating under load)
5. `motor_speed -> vibration` (rotational imbalance forces)
6. `motor_speed -> pressure` (centrifugal/compressor discharge head)
7. `lubrication_quality -> temperature` (reduced film thickness increases frictional heat)
8. `lubrication_quality -> vibration` (starved lubrication amplifies mechanical vibration)
9. `cooling_efficiency -> temperature` (lower heat rejection raises operating temperature)
10. `temperature -> pressure` (thermal expansion increases internal system pressure)
11. `temperature -> vibration` (thermal shaft bow and clearance distortion)
12. `temperature -> machine_failure` (direct thermal breakdown)
13. `vibration -> machine_failure` (direct mechanical fatigue / bearing failure)
14. `pressure -> machine_failure` (direct overpressure / seal failure)

---

## 3. Hidden Common Causes (Unobserved Confounders)

Two latent factors are **omitted from the CSV** to induce realistic observational confounding:
- **`U_ambient_demand`**: Unrecorded factory ambient temperature & production demand wave. Simultaneously raises `motor_speed`, lowers `cooling_efficiency`, and raises `temperature`.
- **`U_maintenance_backlog`**: Unrecorded preventive maintenance deferral. Simultaneously degrades `lubrication_quality` and `cooling_efficiency` while increasing `vibration`.

Because of these hidden confounders and multi-step mediators, raw correlation overstates indirect or confounded variables, whereas causal discovery + `do(...)` inference isolates actionable intervention levers.

---

## 4. Simulated Operating & Failure Scenarios (`mixed` regime)

1. **Normal Baseline (~66% of timeline)**: Nominal runtime, speed, cooling, and lubrication with realistic Gaussian + 1.5% heavy-tail sensor jitter.
2. **Cooling Fouling Episode**: Sharp drop in `cooling_efficiency` triggering `temperature` runaway, secondary `pressure`/`vibration` elevation, and thermal failures.
3. **Lubrication Starvation Episode**: Drop in `lubrication_quality` triggering high `vibration` and frictional heating leading to mechanical failures.
4. **Overspeed / Overpressure Surge**: Elevated `motor_speed` driving simultaneous `pressure`, `temperature`, and `vibration` overload failures.
5. **Compound Wear Episode**: High `operating_hours` combined with elevated maintenance backlog degrading both lubrication and cooling simultaneously.
