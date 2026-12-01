> **NUMBER:** the ensemble's decisions are identical to Isolation Forest alone (0 of 900 test rows differ, on both synthetic datasets). The RF only affects severity and the SHAP text. All results below are on **SYNTHETIC** data, one seeded run (`python eval_ids.py` → `results/ids_results.json`).

# Smart Grid IDS — Hybrid ML Intrusion Detection & Real-Time Explainability Engine

[![FastAPI Serving](https://img.shields.io/badge/FastAPI-REST%20%26%20WebSocket-009688)](#12-api-reference--sample-requests)
[![NiceGUI Dashboard](https://img.shields.io/badge/NiceGUI-Interactive%20Frontend-red)](#step-5-launch-nicegui-frontend)
[![Detection Engine](https://img.shields.io/badge/Ensemble-IsoForest%20%2B%20RF-0284c7)](#4-system-architecture)
[![Explainability](https://img.shields.io/badge/Explainability-Tree%20SHAP-blue)](#7-step-by-step-pipeline)
[![Docker Ready](https://img.shields.io/badge/Docker-Multi--Stage%20Compose-2496ED)](#13-deployment--containerization)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#17-citation-license--disclaimer)

| Endpoint / Service | Target / Port | Description |
|---|---|---|
| **FastAPI REST API** | `http://localhost:8000` | Detection, alert-log and metrics service (set `API_KEY` to require an `X-API-Key` header) |
| **Interactive API Docs** | `http://localhost:8000/docs` | OpenAPI / Swagger interactive endpoint documentation |
| **NiceGUI SOC Dashboard** | `http://localhost:8080` | Real-time telemetry monitoring, WebSocket replay, and model controls |
| **WebSocket Telemetry Stream** | `ws://localhost:8000/ws/stream` | Server-push replay of the dataset, one row per delay_ms (100-5000) |

An end-to-end cybersecurity intrusion detection system (IDS) engineered specifically for identifying, grading, and diagnosing flooding (Denial-of-Service / DoS) attacks in smart grid Advanced Metering Infrastructure (AMI). The system elevates the foundational research presented at **ICICCD-2025** (*"Flooding Attack in Smart Grid"*) by turning an offline exploratory script into a small service: an **Isolation Forest detector** (the alert decision), a **Random Forest regressor** that feeds the severity score and the SHAP text, **TreeSHAP attribution** of the packet-rate residual, 4-tier severity triage, an asynchronous **FastAPI** backend with WebSocket streaming, an **aiosqlite** audit trail, and an interactive **NiceGUI** operations console.

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Why It Was Built](#2-why-it-was-built)
- [3. Research Paper → Production Upgrades](#3-research-paper--production-upgrades)
- [4. System Architecture](#4-system-architecture)
- [5. Tech Stack & Libraries](#5-tech-stack--libraries)
- [6. Telemetry Data & Synthetic Engine](#6-telemetry-data--synthetic-engine)
- [7. Step-by-Step Pipeline](#7-step-by-step-pipeline)
- [8. Problems Faced & How We Solved Them](#8-problems-faced--how-we-solved-them)
- [9. Results & Evaluation](#9-results--evaluation)
- [10. Project Structure](#10-project-structure)
- [11. Getting Started](#11-getting-started)
- [12. API Reference & Sample Requests](#12-api-reference--sample-requests)
- [13. Deployment & Containerization](#13-deployment--containerization)
- [14. Threat Modeling & Security Posture](#14-threat-modeling--security-posture)
- [15. Connected Portfolio Projects](#15-connected-portfolio-projects)
- [16. Limitations & Roadmap](#16-limitations--roadmap)
- [17. Citation, License & Disclaimer](#17-citation-license--disclaimer)

---

## 1. What This Project Does

In smart grid cyber-physical architectures, smart meters (SM) stream high-frequency consumption and operational metrics to Data Aggregation Points (DAPs) and supervisory control and data acquisition (SCADA) servers. Flooding attacks overwhelm these constrained channels, dropping mission-critical grid state updates and triggering cascading grid failures.

Given real-time network flow telemetry, the Smart Grid IDS engine provides:

- **Isolation Forest decision, RF severity**: the alert is the `IsolationForest` flag (`contamination=0.05`). A `RandomForestRegressor` residual is blended in with weights 0.6 / 0.4, but the vote reduces to the Isolation Forest alone (see Results), so the RF only changes severity and the SHAP text.
- **Local Explainability (TreeSHAP on the RF)**: Executes exact `TreeExplainer` Shapley decomposition to pinpoint the precise telemetric driver (`top_feature` and `top_shap_value`) of every flagged anomaly.
- **4-Tier Severity Grading**: Dynamically categorizes network anomalies into `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL` by normalizing Isolation Forest density scores against Random Forest residual deviations.
- **Asynchronous Audit Trail**: Logs all detected security events into an asynchronous SQLite database (`aiosqlite`), persisting timestamps, severity ranks, raw telemetry metrics, and SHAP vectors.
- **Interactive SOC Operations Console**: Delivers a full-featured NiceGUI web console equipped with live KPI cards (held-out metrics from a 30% split, see Limitations), an auto-refreshing alert ledger (polled every 2s), dataset playback simulation via WebSockets, and model retraining controls (`POST /train` runs in a worker thread).
- **Self-Healing Data Fallback**: When external network capture CSVs are unmounted, generates a 3,000-sample SYNTHETIC dataset from hand-set normal/attack distributions (it does not reproduce the paper's statistics, see section 6).

---

## 2. Why It Was Built

- **Critical Infrastructure Vulnerability**: Modern electrical grids rely on two-way Internet-of-Things (IoT) communication. Flooding attacks saturate bandwidth between smart meters and utility control centers, causing state estimation blindness, delayed automated switching, and blackout risks.
- **Bridging the Research-to-Production Gap**: Academic papers routinely evaluate standalone models in isolated Jupyter Notebooks. This project converts the theoretical models of the ICICCD-2025 paper into an operational, low-latency microservice.
- **Alert fatigue (not solved here)**: Standalone unsupervised detectors can trigger excessive false alarms in noisy networks. The RF blend was meant to cut them; it does not (decisions are identical to Isolation Forest alone, see Results).
- **Explainability as a Necessity**: Operational grid engineers cannot act on opaque binary flags. Generating real-time SHAP attributions directly exposes whether an alert was triggered by sudden packet transmission surges, payload volume bloat, abnormal meter connection requests, or link-layer latency inflation.

---

## 3. Research Paper → Production Upgrades

This project directly builds upon and productionizes:
> **R. J. Singh, G. Sharma, J. Joshi, "Flooding Attack in Smart Grid," ICICCD-2025, NIIT University, Neemrana.**
>
> **Scope & Individual Contribution:** The ICICCD-2025 conference paper was a 3-author group study comparing standalone Isolation Forest and Random Forest models offline. This repository is my independent productionization of that baseline: architecting the `EnsembleDetector` pipeline (`RobustScaler`, 4-tier severity grading, local `TreeSHAP` explainability), the asynchronous FastAPI + WebSocket + `aiosqlite` backend, the NiceGUI SOC dashboard, Docker Compose orchestration, and the reproducible evaluation harness (`eval_ids.py`).

| Dimension | Research Paper (ICICCD-2025) | This Project (Production IDS) | Architectural Impact |
|---|---|---|---|
| **Model Topology** | Isolation Forest & Random Forest evaluated separately | Weighted Soft-Vote Ensemble: $0.6 \cdot \text{IF} + 0.4 \cdot \text{RF}$ | Numerically identical to Isolation Forest alone (see Results) |
| **Explainability** | None (opaque binary output) | Exact local TreeSHAP attribution per alert | Per-alert attribution on the RF residual (`top_feature`, `top_shap_value`) |
| **Severity Scoring** | Binary anomaly flag (0 / 1) | 4-tier composite severity: `LOW` $\rightarrow$ `MEDIUM` $\rightarrow$ `HIGH` $\rightarrow$ `CRITICAL` | Allows SOC teams to prioritize incident triage based on composite anomaly magnitude |
| **Feature Scaling** | "Scaling (if necessary)", type not stated | `RobustScaler` (median & IQR) | No effect on decisions: Isolation Forest splits are invariant to per-feature affine scaling and the RF gets unscaled inputs (`scaler_check` in `results/ids_results.json`) |
| **Thresholding** | 95th percentile of RF residuals | Configurable percentile (default 95) of out-of-bag residuals, recomputed on each retrain | Does not change the alert decision (see Results) |
| **Serving Architecture**| Offline Python script / notebook | Asynchronous FastAPI REST API + WebSockets (`/ws/stream`) | Enables API serving and streaming replay (latency: see Results) |
| **State Persistence** | Transient memory | Non-blocking async SQLite (`aiosqlite`) | Searchable, auditable security event database with full feature snapshots |
| **User Interface** | Terminal output / static plots | Interactive NiceGUI dashboard with KPI cards and playback | Live SOC situational awareness, simulation slider, and model management |
| **Data Resiliency** | Hard requirement on local CSV | Automatic SYNTHETIC data generation; normal-class means copied from the paper's whole-dataset means, so it does not reproduce the paper's statistics (section 6) | Guarantees standalone operation in air-gapped or test environments |

---

## 4. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               OPERATIONAL TELEMETRY & CLIENTS                          │
│                                                                                        │
│  Smart Meter Telemetry Stream        Batch PCAP Ingestion       Interactive SOC Console│
│  (Packet Rate, Volume, Requests)     (CSV / Network Log)         (NiceGUI :8080)       │
└──────────────────┬─────────────────────────────┬───────────────────────────┬───────────┘
                   │                             │                           │
                   │ POST /detect                │ POST /detect/batch        │ WS /ws/stream
                   ▼                             ▼                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              FASTAPI ASYNCHRONOUS BACKEND (:8000)                      │
│                                                                                        │
│  ┌─────────────────────────┐  ┌──────────────────────────┐  ┌────────────────────────┐ │
│  │  Pydantic V2 Validation │  │  CORS & Config Middleware│  │  Async WebSockets Hub  │ │
│  └────────────┬────────────┘  └─────────────┬────────────┘  └───────────┬────────────┘ │
│               │                             │                           │              │
│               ▼                             ▼                           ▼              │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │                    EnsembleDetector Execution Pipeline                           │  │
│  │                                                                                  │  │
│  │   Input Vector: [Packet_Rate, Data_Volume, Requests_per_SM, Network_Latency]     │  │
│  │                            │                                                     │  │
│  │              ┌─────────────┴─────────────┐                                       │  │
│  │              ▼                           ▼                                       │  │
│  │     RobustScaler Normalization   Feature Slicing [Volume, Req, Lat]              │  │
│  │              │                           │                                       │  │
│  │              ▼                           ▼                                       │  │
│  │     Isolation Forest (w=0.6)     RandomForest Regressor (w=0.4)                  │  │
│  │     Unsupervised Outlier Score   Supervised Expected Rate Prediction             │  │
│  │     if_score ∈ [-0.6, 0.0]       residual = |y_actual - y_predicted|            │  │
│  │              │                           │                                       │  │
│  │              └─────────────┬─────────────┘                                       │  │
│  │                            ▼                                                     │  │
│  │         Weighted Soft Vote: 0.6·if_pred + 0.4·rf_pred ≥ 0.5                      │  │
│  │                            │                                                     │  │
│  │              ┌─────────────┴─────────────┐                                       │  │
│  │              ▼                           ▼                                       │  │
│  │     4-Tier Severity Engine      TreeSHAP Feature Explainer                       │  │
│  │     LOW | MED | HIGH | CRIT     top_feature + top_shap_value                     │  │
│  └────────────────────────────┬─────────────────────────────────────────────────────┘  │
│                               │                                                        │
└───────────────────────────────┼────────────────────────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                             PERSISTENCE & STORAGE TIER                                 │
│                                                                                        │
│   models/saved/ensemble_detector.pkl                     models/alerts.db (SQLite)     │
│   • Persisted Scaler + RF + IF + SHAP TreeExplainer      • Async Non-Blocking Write    │
│   • Auto-restored during FastAPI lifespan startup        • Filterable Alert History    │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Tech Stack & Libraries

| Library / Tool | Version | Purpose | Rationale |
|---|---|---|---|
| **Python** | `>=3.11` | Core execution environment | Modern async runtimes, structural pattern matching, performance gains |
| **FastAPI** | `^0.110.0` | Asynchronous REST & WebSocket backend | Native async/await support, OpenAPI auto-docs |
| **scikit-learn** | `^1.4.0` | Core machine learning models | Robust implementations of `IsolationForest`, `RandomForestRegressor`, `RobustScaler` |
| **SHAP** | `^0.44.0` | Explainable AI (XAI) | Exact $O(TLD^2)$ polynomial-time local attribution via `TreeExplainer` on the RF model |
| **NiceGUI** | `^1.4.21` | Modern SOC dashboard frontend | Python-native reactive web UI combining Vue/Quasar components with zero JS build step |
| **aiosqlite** | `^0.20.0` | Async SQLite database driver | Completely non-blocking database writes to prevent event-loop stalls under load |
| **Pydantic / Settings**| `^2.0.0` | Type enforcement & schema validation | Strict JSON payload boundary validation and type-safe environment configuration |
| **pandas** | `^2.2.0` | Telemetry processing & dataframes | Efficient matrix manipulations and CSV data handling |
| **numpy** | `^1.26.0` | High-performance numerical computing | Array vectorization, synthetic telemetry distribution modeling, clipping |
| **httpx** | `^0.27.0` | Async HTTP client for NiceGUI | Non-blocking inter-service communication between frontend and backend |
| **websockets** | `^12.0` | Real-time network stream transport | Bi-directional streaming for telemetry simulation and live dashboard pushes |
| **joblib** | `^1.3.0` | Ensemble model serialization | Fast binary persistence for complete estimator pipeline bundles |
| **uvicorn** | `^0.29.0` | Production ASGI web server | High-throughput asynchronous server supporting HTTP/1.1 and WebSockets |

---

## 6. Telemetry Data & Synthetic Engine

### Network Feature Definitions

The system ingests 4 primary network flow telemetric attributes defining communications between smart meters and Data Aggregation Points:

| Feature Name | Type | Unit | Operational Normal | Flooding Attack (DoS) Signature |
|---|---|---|---|---|
| `Packet_Transmission_Rate_pps` | Float | packets/sec | $67.0 - 200.0$ | **$280.0 - 399.0$** (Extreme transmission surge) |
| `Data_Volume_KBps` | Float | KB/second | $341.0 - 900.0$ | **$1500.0 - 1890.0$** (Volumetric pipe saturation) |
| `Requests_per_SM` | Float | requests/meter | $8.0 - 60.0$ | **$70.0 - 104.0$** (Command buffer exhaustion) |
| `Network_Latency_ms` | Float | milliseconds | $10.0 - 60.0$ | **$100.0 - 152.0$** (Severe queue buffer delays) |

### Synthetic Generator Parameters (stand-in, not calibrated to the paper)

If the production CSV (`data/flooding_smart_grid_dataset.csv`) is not mounted, the system automatically falls back to an embedded generator ($N = 3{,}000$, $5\%$ attacks). The normal-class means below were copied from the paper's whole-dataset summary statistics (PDF p. 7), which already include the attack rows, so the generated data is wider than the paper's (compare `generator_vs_paper` in `results/ids_results.json`). It is a stand-in, not a reproduction:

$$\text{Normal Traffic} \sim \mathcal{N}\left(\mu = [110, 549, 23, 33], \sigma = [30, 150, 8, 10]\right)$$
$$\text{Attack Traffic} \sim \mathcal{N}\left(\mu = [360, 1750, 92, 135], \sigma = [25, 80, 8, 10]\right)$$

```python
# Exact distribution clipping implemented in backend/data_gen.py
normal = {
    "Packet_Transmission_Rate_pps": rng.normal(110, 30, n_norm).clip(67, 200),
    "Data_Volume_KBps":             rng.normal(549, 150, n_norm).clip(341, 900),
    "Requests_per_SM":              rng.normal(23, 8, n_norm).clip(8, 60),
    "Network_Latency_ms":           rng.normal(33, 10, n_norm).clip(10, 60),
    "Anomaly": 0,
}
```

---

## 7. Step-by-Step Pipeline

```mermaid
flowchart TD
    A[Telemetry Packet Ingestion] --> B{Schema Validation}
    B -->|Pydantic V2| C[RobustScaler Preprocessing]
    C --> D[Isolation Forest Path]
    C --> E[Random Forest Regressor Path]
    D -->|Density Score| F[Ensemble Soft-Vote Engine]
    E -->|Residual Error| F
    F --> G{Ensemble Score ≥ 0.5?}
    G -->|No| H[Classified: Normal Traffic]
    G -->|Yes| I[Classified: Anomaly / Flooding Attack]
    I --> J[4-Tier Severity Evaluation Engine]
    I --> K[TreeSHAP Local Feature Attribution]
    J --> L[aiosqlite Asynchronous Alert Persistence]
    K --> L
    L --> M[NiceGUI Dashboard & WebSocket Broadcast]
```

1. **Ingestion & Validation**: Incoming requests (`/detect` or `/detect/batch`) pass through Pydantic V2 schemas (`GridRecord`), validating positive non-zero boundaries.
2. **Outlier-Resistant Preprocessing**: Features are scaled with `RobustScaler` (median and IQR). This does not change any decision: Isolation Forest is invariant to per-feature affine scaling and the RF input is unscaled.
3. **Dual-Model Inference**:
   - **Isolation Forest**: Evaluates the scaled 4-dimensional vector; isolates anomalies across trees, returning `if_score` and binary classification.
   - **Random Forest Regressor**: Uses secondary features (`Data_Volume_KBps`, `Requests_per_SM`, `Network_Latency_ms`) to predict expected `Packet_Transmission_Rate_pps`. Computes residual error $|y - \hat{y}|$.
4. **Weighted Ensemble Soft-Vote**:
   $$\text{score} = w_{IF} \cdot \text{if\_pred} + w_{RF} \cdot \text{rf\_pred} \quad (w_{IF}=0.6, w_{RF}=0.4)$$
   An alert triggers if $\text{score} \ge 0.5$.
5. **Severity Normalization**:
   Computes composite anomaly metric $c = 0.6 \cdot \text{norm}_{IF} + 0.4 \cdot \text{norm}_{RF}$:
   - $\mathbf{LOW}$ ($c < 0.25$): Minor boundary fluctuation
   - $\mathbf{MEDIUM}$ ($0.25 \le c < 0.50$): Measurable network load drift
   - $\mathbf{HIGH}$ ($0.50 \le c < 0.75$): Clear volumetric saturation
   - $\mathbf{CRITICAL}$ ($c \ge 0.75$): Full Denial-of-Service condition
6. **TreeSHAP Attribution**: `shap.TreeExplainer` decomposes the Random Forest prediction, outputting the highest magnitude feature and direction of impact.
7. **Async Event Logging**: Flagged anomalies are asynchronously inserted into `models/alerts.db` without blocking HTTP response delivery.
8. **Real-Time SOC Broadcast**: NiceGUI polls the alerts API and visualizes incident metrics on live interactive tables.

---

## 8. Problems Faced & How We Solved Them

| Problem | Impact | Architectural Solution |
|---|---|---|
| **High False Positive Rate of Standalone IsoForest** | Isolation Forest false alarms (per-seed counts in the `fp` column of `results/ids_results.csv`) | Tried a 0.6 / 0.4 blend of IF and an RF packet-rate residual. **It did not work**: 0.6 >= 0.5, so IF alone decides and the RF can neither add nor remove an alert |
| **Scaler choice (no-op)** | Assumed mean/std scaling would be distorted by attack rows | Swapped in `RobustScaler`. Checked afterwards: IF predictions are identical with RobustScaler, StandardScaler or no scaler (`scaler_check`), so this changed nothing |
| **Real-Time Explainability Latency Bottleneck** | KernelSHAP is model-agnostic and slower than TreeSHAP in general (not benchmarked here) | Switched to `shap.TreeExplainer` operating directly on the Random Forest regressor. TreeSHAP computes exact Shapley values in polynomial time ($O(TLD^2)$); measured latency: see Results |
| **Event Loop Blocking During Alert Persistence** | Synchronous database writes to SQLite under high batch detection rates blocked the single-threaded FastAPI asyncio event loop | Used `aiosqlite` for the alert log (one new connection per insert; API latency under load not measured). Inference runs in a worker thread (`run_in_threadpool`), so the event loop stays free (latency: see Results) |
| **Data Dependency in Air-Gapped / Demo Environments** | Missing physical CSV dataset files caused instant container crashes on initial startup | Built an embedded statistical fallback generator (`data_gen.py`) that checks for the CSV on startup and automatically synthesizes 3,000 SYNTHETIC records parameterised from the paper (not validated against the real data) |
| **Static Hardcoded Anomaly Percentile Cutoffs** | Not measured: no experiment varies network size or traffic profile | The percentile is configurable and recomputed on each `POST /train`. Now the 95th percentile of out-of-bag residuals (it was in-sample). The RF still cannot change the alert |

---

## 9. Results & Evaluation

### Model Performance Metrics

**All numbers: SYNTHETIC data (`backend/data_gen.py`), seeds 0-9, stratified 70/30 split per seed, every model fit on the train part only. Rerun: `python eval_ids.py` (rewrites `results/ids_results.json` / `.csv` and the table below). The JSON records Python and library versions and the UTC run time. Data date range: n/a, synthetic rows carry no timestamps.**
The real ICICCD-2025 dataset is **not in this repo**, so these numbers say nothing about real smart-grid traffic.

<!-- RESULTS:START (generated by eval_ids.py from results/ids_results.json; do not edit by hand) -->
Mean ± sd over seeds 0-9 (scikit-learn 1.9.1). Test set per seed: 900 rows, 45 attacks.

| Dataset | Model | Precision | Recall | F1 | PR-AUC | Recall @ 5% alert budget |
|---|---|---|---|---|---|---|
| synthetic_easy (attack ranges do not overlap normal) | IF_alone | 0.983 ± 0.030 | 1.000 ± 0.000 | 0.991 ± 0.016 | 1.000 ± 0.000 | 0.998 ± 0.007 |
| synthetic_easy (attack ranges do not overlap normal) | ensemble | 0.983 ± 0.030 | 1.000 ± 0.000 | 0.991 ± 0.016 | - | - |
| synthetic_easy (attack ranges do not overlap normal) | RF_residual_alone | 0.040 ± 0.029 | 0.042 ± 0.032 | 0.041 ± 0.030 | 0.049 ± 0.005 | 0.042 ± 0.027 |
| synthetic_easy (attack ranges do not overlap normal) | pps_95th_rule | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_easy (attack ranges do not overlap normal) | LogReg_supervised | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_easy (attack ranges do not overlap normal) | RF_classifier_supervised | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_overlap (attack means ~1.5 sd above normal) | IF_alone | 0.437 ± 0.078 | 0.444 ± 0.084 | 0.439 ± 0.074 | 0.438 ± 0.086 | 0.440 ± 0.071 |
| synthetic_overlap (attack means ~1.5 sd above normal) | ensemble | 0.437 ± 0.078 | 0.444 ± 0.084 | 0.439 ± 0.074 | - | - |
| synthetic_overlap (attack means ~1.5 sd above normal) | RF_residual_alone | 0.150 ± 0.044 | 0.149 ± 0.052 | 0.149 ± 0.048 | 0.123 ± 0.034 | 0.151 ± 0.047 |
| synthetic_overlap (attack means ~1.5 sd above normal) | pps_95th_rule | 0.391 ± 0.075 | 0.380 ± 0.093 | 0.380 ± 0.070 | 0.375 ± 0.085 | 0.380 ± 0.069 |
| synthetic_overlap (attack means ~1.5 sd above normal) | LogReg_supervised | 0.837 ± 0.076 | 0.682 ± 0.043 | 0.749 ± 0.038 | 0.829 ± 0.044 | 0.751 ± 0.058 |
| synthetic_overlap (attack means ~1.5 sd above normal) | RF_classifier_supervised | 0.847 ± 0.089 | 0.607 ± 0.083 | 0.704 ± 0.074 | 0.783 ± 0.051 | 0.720 ± 0.045 |
<!-- RESULTS:END -->

- Ensemble vs IF alone: 0 rows differ on both datasets in every seed (`ensemble_rows_differing_from_IF_alone_total_over_seeds` in the JSON). `0.6·IF + 0.4·RF ≥ 0.5` is satisfied by IF alone (0.6) and never by RF alone (0.4).
- The RF residual threshold is the 95th percentile of **out-of-bag** residuals (each training row is scored only by trees that never saw it).
- Baselines: `pps_95th_rule` flags packet rate above the train 95th percentile. `LogReg_supervised` and `RF_classifier_supervised` are trained **with labels**, which the Isolation Forest does not need. PR-AUC uses each model's continuous score; `Recall @ 5% alert budget` is the share of attacks among the highest-scoring 5% of test rows. The ensemble has only four score levels, so it has no ranking columns.
- Reading the table: on `synthetic_easy` the one-line packet-rate rule matches the Isolation Forest, so that dataset cannot separate methods. On `synthetic_overlap` the Isolation Forest is only slightly ahead of the packet-rate rule and well behind the supervised baselines; its advantage is that it needs no labelled attacks. The RF residual alone is close to chance.
- Single-record latency (`predict_one`): normal rows (no SHAP), attack rows (SHAP included) and the SHAP call alone, interleaved after a warm-up; see `latency` in `results/ids_results.json`. Machine-dependent; the file records the environment it ran in.
- **Paper (ICICCD-2025, `Readme/Flooding Attack in Smart Grid.pdf` p. 10), not reproducible from this repo:** In the paper PDF itself ($n_{\text{test}}=600$, 80/20 split), the `classification_report` shows Isolation Forest `Anomaly` class (support 29) achieved P 0.54 / R 1.00 / F1 0.70 (the paper's summary table quoted the 2-class weighted average: P 0.98 / R 0.96 / F1 0.96 / Acc 0.96), while the Random Forest residual `Anomaly` class (support 30) had P 0.00 / R 0.00 / F1 0.00 (weighted average: P 0.90 / R 0.95 / F1 0.93 / Acc 0.95).

### Explainability scope

SHAP runs on the RF regressor that predicts `Packet_Transmission_Rate_pps` from the other three features. It explains the pps residual, **not** the alert decision (which comes from the Isolation Forest). No global SHAP ranking has been computed.

---

## 10. Project Structure

```text
Smart Grid IDS/
├── eval_ids.py              # Reproducible evaluation (seeds 0-9 -> results/ and the README results table)
├── results/
│   ├── ids_results.json     # Seeded evaluation metrics & latency benchmark
│   └── ids_results.csv      # Tabular evaluation summary
├── backend/
│   ├── main.py              # FastAPI app definition, CORS middleware, lifespan events
│   ├── config.py            # Pydantic Settings reading .env (hyperparameters, paths)
│   ├── db.py                # Asynchronous SQLite database management via aiosqlite
│   ├── schemas.py           # Pydantic models (GridRecord, DetectionResult, AlertRecord)
│   ├── auth.py              # X-API-Key dependency (no-op when API_KEY is empty)
│   ├── detector.py          # EnsembleDetector core (IsoForest + RF Regressor + TreeSHAP)
│   ├── data_gen.py          # CSV data loader + synthetic empirical dataset generator
│   └── routers/
│       ├── detect.py        # POST /detect and POST /detect/batch endpoints
│       ├── metrics.py       # POST /train, GET /metrics, and GET /health
│       ├── alerts.py        # GET /alerts, GET /alerts/count, and DELETE /alerts/clear
│       └── stream.py        # WS /ws/stream WebSocket real-time telemetry streaming
├── frontend/
│   └── app.py               # NiceGUI interactive SOC dashboard (Dashboard, Sim, Model)
├── data/                    # Storage directory for flooding_smart_grid_dataset.csv
│   └── .gitkeep
├── models/
│   └── saved/               # Serialized model artifact directory
│       └── ensemble_detector.pkl
├── tests/
│   ├── test_smoke.py        # End-to-end pipeline test (train, predict, SHAP, DB)
│   └── test_api.py          # Starlette TestClient REST API endpoint validation suite
├── Readme/                  # Research documentation & published paper assets
│   ├── Flooding Attack in Smart Grid.pdf
│   └── Flooding Attack in Smart Grid raajit.docx
├── Dockerfile               # Multi-stage Docker container (base, backend, frontend)
├── docker-compose.yml       # Production orchestration with healthchecks & volumes
├── Makefile                 # CLI helper tasks (make up, make down, make test)
├── requirements.txt         # Production Python package dependencies
├── SECURITY.md              # Threat model, hardening guide, and model verification
├── .env.example             # Example environment configuration template
└── README.md                # System documentation
```

---

## 11. Getting Started

### Prerequisites

- Python 3.11+
- Git
- Docker & Docker Compose (optional, for containerized run)

### Local Setup (Without Docker)

#### Step 1: Clone Repository & Create Virtual Environment

```bash
git clone https://github.com/RaajitSingh1306/SmartGridIDS.git
cd "Smart Grid IDS"

# Create virtual environment
python -m venv .venv

# Activate environment
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Step 2: Configure Environment

```bash
cp .env.example .env
```

#### Step 3: Run Validation Smoke Tests

```bash
python tests/test_smoke.py
```

#### Step 4: Launch Backend Service

In **Terminal 1**:

```bash
uvicorn backend.main:app --reload --port 8000
```
- API Base: `http://localhost:8000`
- Swagger UI Docs: `http://localhost:8000/docs`

#### Step 5: Launch NiceGUI Frontend

In **Terminal 2**:

```bash
python frontend/app.py
```
- NiceGUI Dashboard: `http://localhost:8080`

---

## 12. API Reference & Sample Requests

### Endpoint Summary

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/detect` | Classify single telemetry record; returns anomaly flag, severity, and SHAP (SHAP for alerts only) |
| `POST` | `/detect/batch` | Evaluates array of records; returns batch summary and anomaly rate |
| `POST` | `/train` | Retrains ensemble model on CSV or synthetic data and saves to disk |
| `GET` | `/metrics` | Active model precision, recall, F1, accuracy on a held-out 30% split of the training data |
| `GET` | `/health` | Service health status and trained model state |
| `GET` | `/alerts` | Query logged alerts (`?limit=50&severity=CRITICAL`) |
| `GET` | `/alerts/count` | Total number of recorded anomaly alerts |
| `DELETE`| `/alerts/clear` | Flushes all records from the SQLite alert database |
| `WS` | `/ws/stream` | WebSocket endpoint streaming simulated traffic packets |

### Sample Request: Single Detection (`POST /detect`)

```bash
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{
    "Packet_Transmission_Rate_pps": 365.4,
    "Data_Volume_KBps": 1780.2,
    "Requests_per_SM": 94.1,
    "Network_Latency_ms": 132.8
  }'
```

### Sample Response (`200 OK`)

One real response from this code (model trained by `POST /train` on the synthetic fallback data, scikit-learn 1.9.1). It is an illustration, not a result; values change with data and library version.

```json
{
  "is_anomaly": true,
  "severity": "HIGH",
  "ensemble_score": 0.6,
  "if_score": -0.641,
  "rf_residual": 7.4953,
  "rf_threshold": 19.7258,
  "if_pred": 1,
  "rf_pred": 0,
  "top_feature": "Requests_per_SM",
  "top_shap_value": 81.1043
}
```

---

## 13. Deployment & Containerization

### Docker Compose Multi-Service Architecture

The system provides a production-grade multi-stage `Dockerfile` and `docker-compose.yml` orchestrating both the FastAPI backend and NiceGUI dashboard with automated healthchecks:

```yaml
version: "3.9"

services:
  backend:
    build:
      context: .
      dockerfile: Dockerfile
      target: backend
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data:ro
      - model_store:/app/models
    env_file: .env
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]
      interval: 10s
      timeout: 5s
      retries: 3
    restart: unless-stopped

  frontend:
    build:
      context: .
      dockerfile: Dockerfile
      target: frontend
    ports:
      - "8080:8080"
    environment:
      - API_BASE=http://backend:8000
      - NICEGUI_PORT=8080
      - API_KEY=${API_KEY:-}
    depends_on:
      backend:
        condition: service_healthy
    restart: unless-stopped

volumes:
  model_store:
```

### Quick Commands

```bash
# Build and start all microservices in the background
make up

# View real-time aggregated logs
make logs

# Stop all microservices
make down
```

---

## 14. Threat Modeling & Security Posture

### Threat Model Matrix

This system sits inside an electrical substation or utility operations network (OT network), ingesting telemetry from smart meters and Data Aggregation Points.

| Threat Scenario | Vector / Impact | Mitigated Status | Mitigation Mechanism |
|---|---|---|---|
| **Adversarial Boundary Evasion** | Attacker crafts low-and-slow packet volume inside Isolation Forest boundary (`synthetic_overlap` recall drops to 0.40) | **Unmitigated (Open)** | Because $w_{IF}=0.6 \ge 0.5$, Isolation Forest alone decides the binary alert; RF residual only adjusts 4-tier severity among flagged alerts |
| **Unauthenticated Retraining** | With `API_KEY` empty (default), anyone who can reach the API can trigger `POST /train` (CPU-bound). `/train` takes no data in the request; poisoning needs write access to `DATA_PATH` | **Open unless `API_KEY` is set** | `backend/auth.py` requires `X-API-Key` on `/train` when `API_KEY` is set. RobustScaler does not help (it has no effect on the IF) |
| **Alert Log Tampering** | Attacker deletes or edits the local SQLite file (`DELETE /alerts/clear` and `POST /alerts/clear` are protected only if `API_KEY` is set) | **Unmitigated (Open)** | Export to an append-only SIEM / syslog / PostgreSQL is roadmap, not implemented |
| **Denial-of-Service on the IDS Engine** | Flooding `/detect` exhausts CPU | **Partially mitigated** | Inference runs in a thread pool, so the event loop stays responsive; there is no rate limiting, so CPU can still be exhausted |

### Production Hardening Checklist

1. **Enable API Key Authentication**: set `API_KEY` in `.env`. Every route except `/health` then requires an `X-API-Key` header (`/ws/stream` takes `?api_key=`). Empty means no auth (lab default).
2. **Restrict CORS Domains**: CORS already allows only `CORS_ORIGINS` (default `http://localhost:8080`). Set it in `.env` to your frontend host.
3. **Deploy Behind TLS Reverse Proxy**: Run Nginx or Traefik with mutual TLS (mTLS) to encrypt telemetry in transit.
4. **Model Artifact Integrity Verification**: Verify SHA-256 checksums before deserializing pickle artifacts (`ensemble_detector.pkl`):

```python
import hashlib, pathlib

expected_hash = "<sha256 of your release artifact>"  # placeholder, not a real hash
actual_hash = hashlib.sha256(pathlib.Path("models/saved/ensemble_detector.pkl").read_bytes()).hexdigest()
assert actual_hash == expected_hash, "Security Alert: Model artifact integrity verification failed!"
```

---

## 15. Connected Portfolio Projects

- **[ThreatMind](https://github.com/RaajitSingh1306/ThreatMind)**: Flagship cybersecurity threat intelligence platform featuring 15-class network intrusion classification, autoencoder zero-day detection, and LangGraph multi-tool agents.
- **[Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)**: Production credit underwriting risk engine with expanding-window walk-forward validation and TreeSHAP explainability.
- **[Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)**: Quantitative trading infrastructure applying machine learning regime classification to options volatility.
- **[SEBI RAG Bot](https://github.com/RaajitSingh1306/sebi-rag-bot)**: Multi-agent regulatory compliance assistant covering financial directives and cybersecurity frameworks.

---

## 16. Limitations & Roadmap

### Current Limitations & Known Weaknesses

- **Synthetic Data Only (Real ICICCD-2025 CSV Not in Repo)**: All committed evaluations run on synthetic data (`backend/data_gen.py` and `eval_ids.py`). The default `synthetic_easy` dataset is linearly separable by construction (non-overlapping clipped intervals).
- **Ensemble Vote Collapses to Isolation Forest Alone**: Because $w_{IF} = 0.6 \ge 0.5$ and $w_{RF} = 0.4 < 0.5$, the rule $0.6 \cdot \text{IF} + 0.4 \cdot \text{RF} \ge 0.5$ triggers if and only if Isolation Forest predicts an anomaly (`0 of 900` test rows differ between `ensemble` and `IF_alone` on both datasets). The Random Forest only affects the 4-tier severity score and SHAP attribution.
- **One Generator Family**: the ten seeds vary the sampling noise of one data generator, not the data-generating process. The spread in the results table is not a confidence interval for real traffic.
- **SHAP Explains the RF Residual, Not the Alert Decision**: `TreeExplainer` runs on the `RandomForestRegressor` predicting `Packet_Transmission_Rate_pps` from the other three features (`Data_Volume_KBps`, `Requests_per_SM`, `Network_Latency_ms`), so it explains the packet-rate residual rather than the Isolation Forest alert decision.
- **Vulnerability to Low-and-Slow / Overlapping Floods**: When attack distributions overlap normal traffic (`synthetic_overlap`, attack means $\approx 1.5\sigma$ above normal), recall drops sharply (see the `synthetic_overlap` rows in Results), and non-volumetric stealth attacks (e.g., False Data Injection / FDIA) are not modeled.
- **No Authentication by Default**: `API_KEY` is empty out of the box, so `/detect`, `/train` and `/alerts/clear` are open until you set it (`SECURITY.md`).
- **Single-Host Database & Flow-Level Ingestion**: Uses local `aiosqlite` storage and pre-extracted flow statistics rather than distributed storage or raw Modbus/DNP3 deep packet inspection (DPI).
- **Reported Metrics Come From One 30% Split**: `POST /train`, `GET /metrics` and the dashboard KPI cards score a separate fit on 70% of the training data against the other 30% (see `train_reported_metrics` in `results/ids_results.json`). That is one split of one dataset, not an independent test; the served model is then refit on all rows.
- **Contamination Equals the True Attack Rate**: `IsolationForest(contamination=0.05)` flags the lowest-scoring 5% of training rows by construction, and the synthetic data has exactly 5% attacks. The paper used `contamination='auto'`. With an unknown attack rate the numbers above would not hold.
- **RF Residual Is Not a Flood Signal Here**: the RF is fitted on all rows, attacks included, and a flood moves all four features together, so the packet rate stays predictable. On held-out rows the mean residual is not higher for attacks (`rf_residual_mean_test` in `results/ids_results.json`).
- **RobustScaler Has No Effect**: IF predictions are identical with RobustScaler, StandardScaler or no scaler (`scaler_check` in `results/ids_results.json`).
- **No Rate Limiting**: inference runs in worker threads, so the event loop stays free, but nothing limits request volume.

### Development Roadmap

- [ ] **False Data Injection (FDIA) Detection**: Extend model to detect subtle state-estimation manipulation and voltage spoofing attacks.
- [ ] **Kafka Distributed Ingestion**: Stream millions of smart meter events per second via an Apache Kafka pipeline directly into worker inference pools.
- [ ] **Distributed PostgreSQL / TimescaleDB Backend**: Support multi-substation telemetry aggregation with automated time-series retention policies.
- [ ] **Automated Incident Playbooks**: Integrate automated SOAR webhooks to dynamically isolate malicious meter IP addresses on Cisco/Fortinet substation firewalls.

---

## 17. Citation, License & Disclaimer

### Academic Citation

If you use this system or its research findings in academic research, please cite the original conference paper:

```bibtex
@inproceedings{singh2025flooding,
  author    = {Raajit J. Singh and Guni Sharma and Jetendra Joshi},
  title     = {Flooding Attack in Smart Grid},
  booktitle = {Proceedings of the International Conference on Intelligent Communication, Control and Devices (ICICCD-2025)},
  year      = {2025},
  publisher = {Springer},
  address   = {NIIT University, Neemrana, India}
}
```

### License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).

### Disclaimer

This software is developed for research, educational, and critical infrastructure cybersecurity demonstration purposes. Deployment in operational electrical distribution networks must follow applicable NERC-CIP cybersecurity standards and undergo utility air-gap validation.
