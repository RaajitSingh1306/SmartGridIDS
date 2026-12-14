> **READ FIRST:** this repo has two separate evaluations. **Real data:** CIC-IDS-2017 flow traffic (a lab enterprise network, **not smart-grid traffic**), section 9, rerun with `python eval_cic.py`. **SYNTHETIC data:** the 4-feature generator that the API and dashboard still use, rerun with `python eval_ids.py`. The served model (`/detect`, `/train`, dashboard) is trained on the synthetic generator only, not on CIC-IDS-2017. On the synthetic data, `EnsembleDetector` fits the `RandomForestRegressor` exclusively on Isolation Forest inliers (`IF.predict == 1`, unsupervised) and combines empirical tail quantiles via weighted Fisher tail fusion ($1 - (1 - q_{\text{IF}})^{0.6}(1 - q_{\text{RF}})^{0.4}$), while `TreeSHAP` attributes all 4 `FEATURES` directly on `if_model`.
>
> **Status:** the real-data evaluation (section 9) is done and reproducible. **Not done:** the FastAPI service, `/train` and the dashboard still serve a model trained on the 4-feature synthetic generator, because CIC-IDS-2017 has 66 different flow features and the service schema was not changed. Retraining the service on real data is listed in the roadmap (section 16).

# Smart Grid IDS — Hybrid ML Intrusion Detection & Real-Time Explainability Engine

[![FastAPI Serving](https://img.shields.io/badge/FastAPI-REST%20%26%20WebSocket-009688)](#12-api-reference--sample-requests)
[![NiceGUI Dashboard](https://img.shields.io/badge/NiceGUI-Interactive%20Frontend-red)](#step-5-launch-nicegui-frontend)
[![Detection Engine](https://img.shields.io/badge/Ensemble-IsoForest%20%2B%20RF-0284c7)](#4-system-architecture)
[![Explainability](https://img.shields.io/badge/Explainability-Tree%20SHAP-blue)](#7-step-by-step-pipeline)
[![Docker Ready](https://img.shields.io/badge/Docker-Multi--Stage%20Compose-2496ED)](#13-deployment--containerization)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#17-citation-license--disclaimer)

| Endpoint / Service | Target / Port | Description |
| --- | --- | --- |
| **FastAPI REST API** | `http://localhost:8000` | Detection, alert-log and metrics service (set `API_KEY` to require an `X-API-Key` header) |
| **Interactive API Docs** | `http://localhost:8000/docs` | OpenAPI / Swagger interactive endpoint documentation |
| **NiceGUI SOC Dashboard** | `http://localhost:8080` | Real-time telemetry monitoring, WebSocket replay, and model controls |
| **WebSocket Telemetry Stream** | `ws://localhost:8000/ws/stream` | Server-push replay of the dataset, one row per delay_ms (100-5000) |

An end-to-end cybersecurity intrusion detection system (IDS) engineered specifically for identifying, grading, and diagnosing flooding (Denial-of-Service / DoS) attacks in smart grid Advanced Metering Infrastructure (AMI). The system elevates the foundational research presented at **ICICCD-2025** (*"Flooding Attack in Smart Grid"*) by turning an offline exploratory script into an operational service: an **Isolation Forest + IF-inlier Random Forest Regressor** fused via calibrated Fisher tail quantiles, **4-feature TreeSHAP attribution directly on `if_model`**, 4-tier severity triage, an asynchronous **FastAPI** backend with WebSocket streaming, an **aiosqlite** audit trail, and an interactive **NiceGUI** operations console.

---

## Table of Contents

- [1. What This Project Does](#1-what-this-project-does)
- [2. Why It Was Built](#2-why-it-was-built)
- [3. Research Paper → Production Upgrades](#3-research-paper--production-upgrades)
- [4. System Architecture](#4-system-architecture)
- [5. Tech Stack & Libraries](#5-tech-stack--libraries)
- [6. Telemetry Data: Real (CIC-IDS-2017) and Synthetic (Demo Engine)](#6-telemetry-data-real-cic-ids-2017-and-synthetic-demo-engine)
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

- **Calibrated Tail-Quantile Fusion**: Combines the `IsolationForest` anomaly quantile ($q_{\text{IF}}$, weight $0.6$) with an IF-inlier `RandomForestRegressor` residual quantile ($q_{\text{RF}}$, weight $0.4$) via $1 - (1 - q_{\text{IF}})^{0.6}(1 - q_{\text{RF}})^{0.4}$ calibrated at the $(1 - \text{contamination})$ quantile, suppressing standalone IF false positives on `synthetic_easy` (`0.996` vs `0.991` F1).
- **Local Explainability (TreeSHAP on `if_model`)**: Executes exact `TreeExplainer` Shapley path-length decomposition across all 4 `FEATURES` (`Packet_Transmission_Rate_pps`, `Data_Volume_KBps`, `Requests_per_SM`, `Network_Latency_ms`) to pinpoint the primary isolation driver (`top_feature` and `top_shap_value`) of every flagged anomaly.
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
| --- | --- | --- | --- |
| **Model Topology** | Isolation Forest & Random Forest evaluated separately | Weighted Fisher Tail-Quantile Ensemble: $1 - (1-q_{\text{IF}})^{0.6}(1-q_{\text{RF}})^{0.4}$ | Non-degenerate continuous fusion (`8` rows differ on `synthetic_easy`, `325` on `synthetic_overlap` across 10 seeds) |
| **Explainability** | None (opaque binary output) | Exact local TreeSHAP attribution on `if_model` per alert | Attributes all 4 `FEATURES` of the Isolation Forest isolation path (`top_feature`, `top_shap_value`) |
| **Severity Scoring** | Binary anomaly flag (0 / 1) | 4-tier composite severity: `LOW` $\rightarrow$ `MEDIUM` $\rightarrow$ `HIGH` $\rightarrow$ `CRITICAL` | Allows SOC teams to prioritize incident triage based on composite anomaly magnitude |
| **Feature Scaling** | "Scaling (if necessary)", type not stated | `RobustScaler` (median & IQR) | No effect on decisions: Isolation Forest splits are invariant to per-feature affine scaling and the RF gets unscaled inputs (`scaler_check` in `results/ids_results.json`) |
| **Thresholding** | 95th percentile of RF residuals | Configurable percentile (default 95) of out-of-bag residuals, recomputed on each retrain | Does not change the alert decision (see Results) |
| **Serving Architecture** | Offline Python script / notebook | Asynchronous FastAPI REST API + WebSockets (`/ws/stream`) | Enables API serving and streaming replay (latency: see Results) |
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

| Library / Tool | Minimum version (see `requirements.txt`) | Purpose | Rationale |
| --- | --- | --- | --- |
| **Python** | `>=3.11` | Core execution environment | Async runtime and modern typing syntax used in the code |
| **FastAPI** | `>=0.110.0` | Asynchronous REST & WebSocket backend | Native async/await support, OpenAPI auto-docs |
| **scikit-learn** | `>=1.4.0` | Core machine learning models | Robust implementations of `IsolationForest`, `RandomForestRegressor`, `RobustScaler` |
| **SHAP** | `>=0.44.0` | Explainable AI (XAI) | Exact $O(TLD^2)$ polynomial-time local attribution via `TreeExplainer` on the RF model |
| **NiceGUI** | `>=1.4.21` | Modern SOC dashboard frontend | Python-native reactive web UI combining Vue/Quasar components with zero JS build step |
| **aiosqlite** | `>=0.20.0` | Async SQLite database driver | Async access to the alert log from the async handlers (one connection per insert; not load-tested) |
| **Pydantic / Settings** | `>=2.0.0` | Type enforcement & schema validation | Strict JSON payload boundary validation and type-safe environment configuration |
| **pandas** | `>=2.2.0` | Telemetry processing & dataframes | Efficient matrix manipulations and CSV data handling |
| **numpy** | `>=1.26.0` | High-performance numerical computing | Array vectorization, synthetic telemetry distribution modeling, clipping |
| **httpx** | `>=0.27.0` | Async HTTP client for NiceGUI | Non-blocking inter-service communication between frontend and backend |
| **websockets** | `>=12.0` | Real-time network stream transport | Server-push replay of telemetry to the dashboard |
| **joblib** | `>=1.3.0` | Ensemble model serialization | Fast binary persistence for complete estimator pipeline bundles |
| **uvicorn** | `>=0.29.0` | Production ASGI web server | ASGI server for HTTP/1.1 and WebSockets |

---

## 6. Telemetry Data: Real (CIC-IDS-2017) and Synthetic (Demo Engine)

### Network Feature Definitions

The system ingests 4 primary network flow telemetric attributes defining communications between smart meters and Data Aggregation Points:

| Feature Name | Type | Unit | Operational Normal | Flooding Attack (DoS) Signature |
| --- | --- | --- | --- | --- |
| `Packet_Transmission_Rate_pps` | Float | packets/sec | $67.0 - 200.0$ | **$280.0 - 399.0$** (Extreme transmission surge) |
| `Data_Volume_KBps` | Float | KB/second | $341.0 - 900.0$ | **$1500.0 - 1890.0$** (Volumetric pipe saturation) |
| `Requests_per_SM` | Float | requests/meter | $8.0 - 60.0$ | **$70.0 - 104.0$** (Command buffer exhaustion) |
| `Network_Latency_ms` | Float | milliseconds | $10.0 - 60.0$ | **$100.0 - 152.0$** (Severe queue buffer delays) |

### Real data: CIC-IDS-2017 (not in this repo)

The real-data evaluation (section 9) uses the CIC-IDS-2017 flow CSVs: real captured traffic from a lab enterprise network, **not smart-grid traffic**. DoS and DDoS flooding is used as a proxy for the flooding attacks in the paper. The CSVs are not committed (about 0.5 GB for the 3 files used).

- **Download (always this copy):** <https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset>
- **Where:** put the CSVs in `data/` under their original names. Used: `Monday-WorkingHours.pcap_ISCX.csv`, `Wednesday-workingHours.pcap_ISCX.csv`, `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`.
- **Rerun:** `python -m backend.cic_data` (writes `results/data_report.json`: row counts, cleaning counts, file sizes and SHA-256), then `python eval_cic.py` (a few minutes; writes `results/cic_results.json`, `results/cic_results.csv` and the table in section 9).
- **Data date range:** these CSVs have no timestamp column. The dataset documentation gives the capture week as 3-7 July 2017 (Monday benign, Wednesday DoS, Friday DDoS). This comes from the documentation, not from the rows.
- **Cleaning** (`backend/cic_data.py`): exact duplicate rows removed; rows whose features repeat under a different label removed; `Fwd Header Length.1` (an exact copy), `Destination Port` (a shortcut to the attacked service) and 10 constant columns dropped; `inf` and impossible negative values set to missing and filled with the Monday training median (`Init_Win_bytes_*` keep their -1 "no window" value). Counts per file: `results/data_report.json`.
- **No time-based row split:** with no timestamps, the split is by capture day: fit on Monday benign, test on Wednesday and Friday, each with its own same-day benign rows.

**Checked and not used: SANDI-2024 (IEC 104 / IEC 61850 substation captures, Zenodo: <https://zenodo.org/records/15487636#:~:text=processed%2Diec61850.tgz>).** It is real lab-testbed traffic with a smart-grid protocol, and the dataset article gives CC BY-NC-SA 4.0 for the files (the Zenodo record page states no license). Its labels are file-level, and its attack-free IEC 104 capture was recorded on a different day (2024-06-12) from the attack captures (2024-03-06), at a very different packet rate. A detector trained on one and tested on the other would learn the capture session, not the attack. The profile is in `results/sandi_profile.txt` (made by `profile_pcap.py`). No number in this README comes from SANDI-2024.

### Synthetic Generator Parameters (stand-in, not calibrated to the paper)

If the production CSV (`data/flooding_smart_grid_dataset.csv`) is not mounted, the system automatically falls back to an embedded generator ($N = 3{,}000$, $5\%$ attacks). The normal-class means below were copied from the paper's whole-dataset summary statistics (dataset section of the paper), which already include the attack rows, so the generated data is wider than the paper's (compare `generator_vs_paper` in `results/ids_results.json`). It is a stand-in, not a reproduction:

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

> This is the pipeline of the **served demo model** (synthetic 4-feature data). The real-data evaluation in section 9 uses Isolation Forest alone and has no RF/ensemble step.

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
4. **Weighted Fisher Tail-Quantile Fusion**:
   $$s_{\text{ens}} = 1 - (1 - q_{\text{IF}})^{w_{IF}} (1 - q_{\text{RF}})^{w_{RF}} \quad (w_{IF}=0.6, w_{RF}=0.4)$$
   An alert triggers if $s_{\text{ens}} \ge \theta_{\text{fusion}}$ (95th percentile of training fused scores).
5. **Severity Normalization**:
   Computes composite anomaly metric $c = 0.6 \cdot \text{norm}_{IF} + 0.4 \cdot \text{norm}_{RF}$ anchored to the training IF score median/max span and OOB RF residual threshold:
   - $\mathbf{LOW}$ ($c < 0.25$): Minor boundary fluctuation
   - $\mathbf{MEDIUM}$ ($0.25 \le c < 0.50$): Measurable network load drift
   - $\mathbf{HIGH}$ ($0.50 \le c < 0.75$): Clear volumetric saturation
   - $\mathbf{CRITICAL}$ ($c \ge 0.75$): Full Denial-of-Service condition
6. **TreeSHAP Attribution**: `shap.TreeExplainer(self.if_model)` decomposes the 4-feature Isolation Forest path length, outputting the feature pushing isolation most strongly (`top_feature`, negative `top_shap_value`).
7. **Async Event Logging**: Flagged anomalies are asynchronously inserted into `models/alerts.db` without blocking HTTP response delivery.
8. **Real-Time SOC Broadcast**: NiceGUI polls the alerts API and visualizes incident metrics on live interactive tables.

---

## 8. Problems Faced & How We Solved Them

| Problem | Impact | Architectural Solution |
| --- | --- | --- |
| **High False Positive Rate of Standalone IsoForest** | Isolation Forest false alarms (per-seed counts in the `fp` column of `results/ids_results.csv`) | Tried a 0.6 / 0.4 blend of IF and an RF packet-rate residual. **It did not work**: 0.6 >= 0.5, so IF alone decides and the RF can neither add nor remove an alert |
| **Scaler choice (no-op)** | Assumed mean/std scaling would be distorted by attack rows | Swapped in `RobustScaler`. Checked afterwards: IF predictions are identical with RobustScaler, StandardScaler or no scaler (`scaler_check`), so this changed nothing |
| **Real-Time Explainability Latency Bottleneck** | KernelSHAP is model-agnostic and slower than TreeSHAP in general (not benchmarked here) | Switched to `shap.TreeExplainer` operating directly on the Random Forest regressor. TreeSHAP computes exact Shapley values in polynomial time ($O(TLD^2)$); measured latency: see Results |
| **Event Loop Blocking During Alert Persistence** | Synchronous database writes to SQLite under high batch detection rates blocked the single-threaded FastAPI asyncio event loop | Used `aiosqlite` for the alert log (one new connection per insert; API latency under load not measured). Inference runs in a worker thread (`run_in_threadpool`), so the event loop stays free (latency: see Results) |
| **Data Dependency in Air-Gapped / Demo Environments** | Missing physical CSV dataset files caused instant container crashes on initial startup | Built an embedded statistical fallback generator (`data_gen.py`) that checks for the CSV on startup and automatically synthesizes 3,000 SYNTHETIC records parameterised from the paper (not validated against the real data) |
| **Static Hardcoded Anomaly Percentile Cutoffs** | Not measured: no experiment varies network size or traffic profile | The percentile is configurable and recomputed on each `POST /train`. Now the 95th percentile of out-of-bag residuals (it was in-sample). The RF still cannot change the alert |

---

## 9. Results & Evaluation

### Real-data results: CIC-IDS-2017 (flow-level DoS/DDoS as a flooding proxy)

**Protocol:** Isolation Forest (200 trees) fitted on 70% of the cleaned Monday benign rows (at most 200,000 rows per fit); alert threshold = 99th percentile of the scores of the other 30% of Monday rows; tested on Wednesday (DoS) and Friday-Afternoon (DDoS), each with its own benign rows. Seeds 0-4 change the Monday split, the row subsamples and the model seeds. `IF_auto` is the same model with the default `contamination='auto'` cut-off. `pps_rule` flags `Flow Packets/s` above the 99th percentile of the held-out Monday rows. `RF_supervised_other_day` is a Random Forest trained **with labels on the other test day** (Wednesday to Friday, Friday to Wednesday), threshold 0.5: a cross-attack, cross-day baseline, not a same-day upper bound. The RobustScaler and the RF-residual path are not used here: neither changed an alert decision in the synthetic study.

<!-- CIC-RESULTS:START (generated by eval_cic.py from results/cic_results.json; do not edit by hand) -->
Mean ± sd over seeds 0-4 (scikit-learn 1.9.1). Alert threshold = 99th percentile of held-out Monday benign scores (target false-alarm rate 1%).

| Test set | Model | FPR on same-day benign | Recall | Precision at 5% attack prevalence | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| wednesday_DoS | IF_calibrated | 0.020 ± 0.001 | 0.698 ± 0.033 | 0.651 ± 0.008 | 0.928 ± 0.002 | 0.825 ± 0.007 |
| wednesday_DoS | IF_auto | 0.092 ± 0.004 | 0.877 ± 0.001 | 0.335 ± 0.009 | 0.928 ± 0.002 | 0.825 ± 0.007 |
| wednesday_DoS | pps_rule | 0.011 ± 0.000 | 0.001 ± 0.000 | 0.003 ± 0.000 | 0.117 ± 0.000 | 0.188 ± 0.000 |
| wednesday_DoS | RF_supervised_other_day | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.036 ± 0.005 | 0.965 ± 0.006 | 0.931 ± 0.009 |
| friday_DDoS | IF_calibrated | 0.098 ± 0.001 | 0.148 ± 0.026 | 0.073 ± 0.012 | 0.679 ± 0.005 | 0.647 ± 0.003 |
| friday_DDoS | IF_auto | 0.238 ± 0.002 | 0.635 ± 0.000 | 0.123 ± 0.001 | 0.679 ± 0.005 | 0.647 ± 0.003 |
| friday_DDoS | pps_rule | 0.006 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.000 | 0.453 ± 0.000 |
| friday_DDoS | RF_supervised_other_day | 0.001 ± 0.000 | 0.635 ± 0.001 | 0.977 ± 0.002 | 0.896 ± 0.047 | 0.922 ± 0.032 |

Wednesday recall by attack type (IF_calibrated / IF_auto / pps_rule):

| Attack | n (after dedup) | IF_calibrated | IF_auto | pps_rule |
|---|---|---|---|---|
| DoS GoldenEye | 10286 | 0.002 ± 0.002 | 0.657 ± 0.017 | 0.000 ± 0.000 |
| DoS Hulk | 172802 | 0.774 ± 0.035 | 0.900 ± 0.000 | 0.001 ± 0.000 |
| DoS Slowhttptest | 5228 | 0.049 ± 0.025 | 0.831 ± 0.005 | 0.000 ± 0.000 |
| DoS slowloris | 5384 | 0.207 ± 0.110 | 0.586 ± 0.006 | 0.000 ± 0.000 |
| Heartbleed | 11 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
<!-- CIC-RESULTS:END -->

**Reading the table** (re-check these lines after every rerun; they are written by hand):

- Isolation Forest is calibrated to a 1% false-alarm rate on held-out Monday traffic, but its false-alarm rate on same-day benign traffic is above that on Wednesday and much higher on Friday: benign traffic shifts between days, so the 1% target is not met.
- Recall depends on the attack type (Wednesday table): strongest on DoS Hulk, close to zero on GoldenEye, low on slowloris and Slowhttptest. Heartbleed has 11 rows, so it supports no conclusion.
- The packet-rate rule scores below chance (ROC-AUC under 0.5): at flow level, flood flows do not have a higher `Flow Packets/s` than benign flows. This is consistent with a flood showing up as many flows rather than fast flows (not tested here). The paper's packet-rate premise does not carry over to these features.
- On Friday DDoS, Isolation Forest ranks attacks much worse than on Wednesday DoS (lower ROC-AUC).
- The supervised Random Forest ranks well (high ROC-AUC) but its 0.5 threshold gives near-zero recall in one direction: a threshold that does not transfer across attack types, not a ranking failure.
- `IF_auto` and `IF_calibrated` are two operating points of the same model (same ROC-AUC): the default cut-off alerts on far more benign traffic.
- "Precision at 5% attack prevalence" is computed from recall and false-alarm rate, not observed: the test files are about 32% (Wednesday) and 57% (Friday) attacks.
- These numbers say nothing about smart-grid or AMI traffic: the features are generic TCP flow statistics.

### Synthetic-data results (demo generator only, not evidence of real performance)

<details>
<summary>Show the synthetic-data table and notes (no number in this block describes real traffic)</summary>

**All numbers: SYNTHETIC data (`backend/data_gen.py`), seeds 0-9, stratified 70/30 split per seed, every model fit on the train part only. Rerun: `python eval_ids.py` (rewrites `results/ids_results.json` / `.csv` and the table below). The JSON records Python and library versions and the UTC run time. Data date range: n/a, synthetic rows carry no timestamps.**
The real ICICCD-2025 dataset is **not in this repo**, so these numbers say nothing about real smart-grid traffic.

<!-- RESULTS:START (generated by eval_ids.py from results/ids_results.json; do not edit by hand) -->
Mean ± sd over seeds 0-9 (scikit-learn 1.9.1). Test set per seed: 900 rows, 45 attacks.

| Dataset | Model | Precision | Recall | F1 | PR-AUC | Recall @ 5% alert budget |
|---|---|---|---|---|---|---|
| synthetic_easy (attack ranges do not overlap normal) | IF_alone | 0.983 ± 0.030 | 1.000 ± 0.000 | 0.991 ± 0.016 | 1.000 ± 0.000 | 0.998 ± 0.007 |
| synthetic_easy (attack ranges do not overlap normal) | ensemble | 0.991 ± 0.011 | 1.000 ± 0.000 | 0.996 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_easy (attack ranges do not overlap normal) | RF_residual_alone | 0.998 ± 0.007 | 1.000 ± 0.000 | 0.999 ± 0.004 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_easy (attack ranges do not overlap normal) | pps_95th_rule | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_easy (attack ranges do not overlap normal) | LogReg_supervised | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_easy (attack ranges do not overlap normal) | RF_classifier_supervised | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| synthetic_overlap (attack means ~1.5 sd above normal) | IF_alone | 0.437 ± 0.078 | 0.444 ± 0.084 | 0.439 ± 0.074 | 0.438 ± 0.086 | 0.440 ± 0.071 |
| synthetic_overlap (attack means ~1.5 sd above normal) | ensemble | 0.391 ± 0.078 | 0.380 ± 0.107 | 0.384 ± 0.088 | 0.348 ± 0.070 | 0.380 ± 0.083 |
| synthetic_overlap (attack means ~1.5 sd above normal) | RF_residual_alone | 0.181 ± 0.056 | 0.189 ± 0.073 | 0.185 ± 0.064 | 0.154 ± 0.048 | 0.189 ± 0.069 |
| synthetic_overlap (attack means ~1.5 sd above normal) | pps_95th_rule | 0.391 ± 0.075 | 0.380 ± 0.093 | 0.380 ± 0.070 | 0.375 ± 0.085 | 0.380 ± 0.069 |
| synthetic_overlap (attack means ~1.5 sd above normal) | LogReg_supervised | 0.837 ± 0.076 | 0.682 ± 0.043 | 0.749 ± 0.038 | 0.829 ± 0.044 | 0.751 ± 0.058 |
| synthetic_overlap (attack means ~1.5 sd above normal) | RF_classifier_supervised | 0.847 ± 0.089 | 0.607 ± 0.083 | 0.704 ± 0.074 | 0.783 ± 0.051 | 0.720 ± 0.045 |
<!-- RESULTS:END -->

- **Non-degenerate tail fusion vs. IF alone**: Fitting the RF regressor strictly on IF-screened inliers (`IF.predict == 1`, zero labels used) prevents attack rows from contaminating packet-rate expectations (`RF_residual_alone` F1 `0.999 ± 0.004` on `synthetic_easy`), and Fisher tail-quantile fusion differs from `IF_alone` on `8` rows across seeds on `synthetic_easy` (`0.996` vs `0.991` F1) and `325` rows on `synthetic_overlap` (`ensemble_rows_differing_from_IF_alone_total_over_seeds` in `results/ids_results.json`).
- The RF residual threshold is the 95th percentile of residuals (using **out-of-bag** predictions on IF inliers).
- Baselines: `pps_95th_rule` flags packet rate above the train 95th percentile. `LogReg_supervised` and `RF_classifier_supervised` are trained **with labels**, which `IF_alone` and `ensemble` do not use. PR-AUC uses each model's continuous score; `Recall @ 5% alert budget` is the share of attacks among the highest-scoring 5% of test rows.
- Reading the table: on `synthetic_easy` the one-line packet-rate rule matches the Isolation Forest, so that dataset cannot separate methods. On `synthetic_overlap` the Isolation Forest is only slightly ahead of the packet-rate rule and well behind the supervised baselines; its advantage is that it needs no labelled attacks. The RF residual alone is close to chance.
- Single-record latency (`predict_one`): normal rows (no SHAP), attack rows (SHAP included) and the SHAP call alone, interleaved after a warm-up; see `latency` in `results/ids_results.json`. Machine-dependent; the file records the environment it ran in.

</details>

### Paper numbers vs this repo

- **Paper (ICICCD-2025), not reproducible: its dataset file is not available:** In the paper itself ($n_{\text{test}}=600$, 80/20 split), the `classification_report` shows Isolation Forest `Anomaly` class (support 29) achieved P 0.54 / R 1.00 / F1 0.70 (the paper's summary table quoted the 2-class weighted average: P 0.98 / R 0.96 / F1 0.96 / Acc 0.96), while the Random Forest residual `Anomaly` class (support 30) had P 0.00 / R 0.00 / F1 0.00 (weighted average: P 0.90 / R 0.95 / F1 0.93 / Acc 0.95). The two reports list different supports (29 and 30 anomalies in 600 rows), so the two models were not scored on the same test rows. The manuscript also describes the RF threshold both as the 5% lowest absolute errors (method section) and as the 95th percentile (results section).

### Explainability scope

`shap.TreeExplainer` runs directly on `self.if_model` (`IsolationForest`) across all 4 `FEATURES` (`Packet_Transmission_Rate_pps`, `Data_Volume_KBps`, `Requests_per_SM`, `Network_Latency_ms`). Negative `top_shap_value` indicates shortened tree isolation path length (stronger anomaly push). Median single-record SHAP runtime is ~2.3 ms (`latency.shap_ms_median` in `results/ids_results.json`).

### Claim Table

| Claim | Evidence file | Caveat |
| --- | --- | --- |
| Calibrated IF on real CIC-IDS-2017 achieves `0.928` ROC-AUC (`0.825` PR-AUC) on Wednesday DoS and `0.679` ROC-AUC on Friday DDoS | `results/cic_results.json`, `eval_cic.py` | Enterprise lab TCP flows, not AMI/SCADA smart-grid traffic |
| IF-inlier RF + Fisher tail-quantile fusion is non-degenerate (`333` decisions differ from `IF_alone` across 10 seeds; `0.996 ± 0.006` F1 on `synthetic_easy`) | `results/ids_results.json`, `backend/detector.py`, `tests/test_smoke.py` | Served 4-feature model is trained on synthetic fallback generator |
| Exact `TreeExplainer` on `if_model` attributes all 4 `FEATURES` including pure `Packet_Transmission_Rate_pps` surges (~2.3 ms median) | `backend/detector.py`, `tests/test_smoke.py`, `results/ids_results.json` | Computed for flagged alerts only (`top_feature = None` on normal traffic) |
| NiceGUI WebSocket replay is isolated per browser client session and batch `/detect/batch` caps payloads at `5,000` rows with atomic `executemany` inserts | `frontend/app.py`, `backend/routers/detect.py`, `backend/db.py`, `tests/test_api.py` | Single-host `aiosqlite` persistence |

---

## 10. Project Structure

```text
Smart Grid IDS/
├── eval_ids.py              # Reproducible evaluation (seeds 0-9 -> results/ and the README results table)
├── eval_cic.py              # Real-data evaluation on CIC-IDS-2017 (seeds 0-4 -> results/cic_* and the CIC table in section 9)
├── profile_pcap.py          # Pcap profiler used for the SANDI-2024 check (no scapy)
├── results/
│   ├── ids_results.json     # Seeded evaluation metrics & latency benchmark
│   ├── ids_results.csv      # Tabular evaluation summary (synthetic)
│   ├── cic_results.json     # Real-data seeded evaluation (CIC-IDS-2017)
│   ├── cic_results.csv      # Real-data per-seed rows
│   ├── data_report.json     # Row counts, cleaning counts, file SHA-256
│   └── sandi_profile.txt    # SANDI-2024 pcap profile (rejected as a benchmark)
├── backend/
│   ├── main.py              # FastAPI app definition, CORS middleware, lifespan events
│   ├── config.py            # Pydantic Settings reading .env (hyperparameters, paths)
│   ├── db.py                # Asynchronous SQLite database management via aiosqlite
│   ├── schemas.py           # Pydantic models (GridRecord, DetectionResult, AlertRecord)
│   ├── auth.py              # X-API-Key dependency (no-op when API_KEY is empty)
│   ├── detector.py          # EnsembleDetector core (IsoForest + RF Regressor + TreeSHAP)
│   ├── data_gen.py          # CSV data loader + synthetic empirical dataset generator
│   ├── cic_data.py          # CIC-IDS-2017 loader and cleaner (real-data evaluation)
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
├── Dockerfile               # Multi-stage Docker container (base, backend, frontend)
├── docker-compose.yml       # Production orchestration with healthchecks & volumes
├── Makefile                 # CLI helper tasks (make up, make down, make test)
├── requirements.txt         # Production Python package dependencies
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
cd SmartGridIDS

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
| --- | --- | --- |
| `POST` | `/detect` | Classify single telemetry record; returns anomaly flag, severity, and SHAP (SHAP for alerts only) |
| `POST` | `/detect/batch` | Evaluates array of records; returns batch summary and anomaly rate |
| `POST` | `/train` | Retrains ensemble model on CSV or synthetic data and saves to disk |
| `GET` | `/metrics` | Active model precision, recall, F1, accuracy on a held-out 30% split of the training data |
| `GET` | `/health` | Service health status and trained model state |
| `GET` | `/alerts` | Query logged alerts (`?limit=50&severity=CRITICAL`) |
| `GET` | `/alerts/count` | Total number of recorded anomaly alerts |
| `DELETE` | `/alerts/clear` | Flushes all records from the SQLite alert database |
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
  "ensemble_score": 0.9631,
  "if_score": -0.641,
  "rf_residual": 249.7286,
  "rf_threshold": 98.0016,
  "if_pred": 1,
  "rf_pred": 1,
  "top_feature": "Data_Volume_KBps",
  "top_shap_value": -1.3175
}
```

---

## 13. Deployment & Containerization

### Docker Compose Multi-Service Architecture

The system provides a production-grade multi-stage `Dockerfile` and `docker-compose.yml` orchestrating both the FastAPI backend and NiceGUI dashboard with automated healthchecks:

```yaml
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
| --- | --- | --- | --- |
| **Adversarial Boundary Evasion** | Attacker crafts low-and-slow packet volume inside Isolation Forest boundary (`synthetic_overlap` recall drops to 0.40) | **Unmitigated (Open)** | Because $w_{IF}=0.6 \ge 0.5$, Isolation Forest alone decides the binary alert; RF residual only adjusts 4-tier severity among flagged alerts |
| **Unauthenticated Retraining** | With `API_KEY` empty (default), anyone who can reach the API can trigger `POST /train` (CPU-bound). `/train` takes no data in the request; poisoning needs write access to `DATA_PATH` | **Open unless `API_KEY` is set** | `backend/auth.py` requires `X-API-Key` on `/train` when `API_KEY` is set. RobustScaler does not help (it has no effect on the IF) |
| **Alert Log Tampering** | Attacker deletes or edits the local SQLite file (`DELETE /alerts/clear` and `POST /alerts/clear` are protected only if `API_KEY` is set) | **Unmitigated (Open)** | Local `models/alerts.db` is readable/writable by any process with filesystem access; export to an append-only SIEM / PostgreSQL is roadmap |
| **Data Exfiltration via API** | Unauthenticated querying of raw traffic telemetry and alert history | **Open unless `API_KEY` is set** | Endpoints are open in lab mode by default; setting `API_KEY` gates all routes except `/health` |
| **Denial-of-Service on the IDS Engine** | Flooding `/detect` exhausts CPU | **Partially mitigated** | Inference runs in a thread pool, so the event loop stays responsive; there is no rate limiting, so CPU can still be exhausted |

### Production Hardening Checklist

1. **Enable API Key Authentication**: set `API_KEY` in `.env` (enforced by `backend/auth.py`). Every route except `/health` (`POST /train`, `/detect`, `/alerts`, etc.) then requires an `X-API-Key` header (`/ws/stream` takes `?api_key=`). Empty means air-gapped lab mode only (no auth).
2. **Restrict CORS Domains**: CORS allows only `CORS_ORIGINS` (default `http://localhost:8080`). Set it in `.env` to your NiceGUI frontend host.
3. **Deploy Behind TLS Reverse Proxy**: There is no built-in TLS; terminate TLS via Nginx or Traefik in front of port `8000` (e.g., `listen 443 ssl; location / { proxy_pass http://localhost:8000; }`).
4. **Upgrade Storage for Multi-Instance / Audit Environments**: Swap `aiosqlite` (`models/alerts.db`) for `asyncpg` + PostgreSQL in `backend/db.py` when immutable audit logging or multi-replica serving is required.
5. **Model Artifact Integrity Verification**: Never load `models/saved/ensemble_detector.pkl` (a Python pickle) from untrusted sources; verify SHA-256 checksums before deserializing:

```python
import hashlib, pathlib

expected_hash = "<sha256 of your release artifact>"  # placeholder, not a real hash
actual_hash = hashlib.sha256(pathlib.Path("models/saved/ensemble_detector.pkl").read_bytes()).hexdigest()
assert actual_hash == expected_hash, "Security Alert: Model artifact integrity verification failed!"
```

### Reporting a Vulnerability

Open a GitHub issue with the label `security`. For sensitive disclosures, contact the maintainer directly and do not publish exploit code before a patch is available.

---

## 15. Connected Portfolio Projects

- [ThreatMind](https://github.com/RaajitSingh1306/ThreatMind)
- [Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)
- [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)
- [SEBI RAG Bot](https://github.com/RaajitSingh1306/sebi-rag-bot)

---

## 16. Limitations & Roadmap

### Current Limitations & Known Weaknesses

- **Not smart-grid data, and the service is not trained on real data**: the real-data results use CIC-IDS-2017 flow statistics (generic TCP flows from a lab enterprise network) and say nothing about AMI or SCADA traffic. The FastAPI service, `/train` and the dashboard still use the 4-feature synthetic generator, which is linearly separable by construction (non-overlapping clipped intervals); the served model has not been evaluated on real data. SANDI-2024 (IEC 104) was checked and rejected (section 6).
- **Alert threshold does not transfer across days**: a threshold set for a 1% false-alarm rate on Monday gives a higher false-alarm rate on Wednesday and Friday benign traffic (section 9).
- **One Generator Family**: the ten seeds vary the sampling noise of one data generator, not the data-generating process. The spread in the results table is not a confidence interval for real traffic.
- **Vulnerability to Low-and-Slow / Overlapping Floods**: When attack distributions overlap normal traffic (`synthetic_overlap`, attack means $\approx 1.5\sigma$ above normal), recall drops sharply (`0.444` IF alone, `0.380` ensemble), and non-volumetric stealth attacks (e.g., False Data Injection / FDIA) are not modeled.
- **No Authentication by Default**: `API_KEY` is empty out of the box, so `/detect`, `/train` and `/alerts/clear` are open until you set it (Section 14).
- **Single-Host Database & Flow-Level Ingestion**: Uses local `aiosqlite` storage and pre-extracted flow statistics rather than distributed storage or raw Modbus/DNP3 deep packet inspection (DPI).
- **Reported Metrics Come From One 30% Split**: `POST /train`, `GET /metrics` and the dashboard KPI cards score a separate fit on 70% of the training data against the other 30% (see `train_reported_metrics` in `results/ids_results.json`). That is one split of one dataset, not an independent test; the served model is then refit on all rows.
- **Contamination Equals the True Attack Rate**: `IsolationForest(contamination=0.05)` flags the lowest-scoring 5% of training rows by construction, and the synthetic data has exactly 5% attacks. The paper used `contamination='auto'`. With an unknown attack rate the numbers above would not hold.
- **RF Residual Is Not a Flood Signal Here**: the RF is fitted on all rows, attacks included, and a flood moves all four features together, so the packet rate stays predictable. On held-out rows the mean residual is not higher for attacks (`rf_residual_mean_test` in `results/ids_results.json`).
- **RobustScaler Has No Effect**: IF predictions are identical with RobustScaler, StandardScaler or no scaler (`scaler_check` in `results/ids_results.json`).
- **No Rate Limiting**: inference runs in worker threads, so the event loop stays free, but nothing limits request volume.

### Development Roadmap

- [ ] **Retrain the service on real data**: serve a model trained on CIC-IDS-2017's 66 flow features (or on a smart-grid capture such as SANDI-2024 once a session-matched benign baseline exists); this changes the `/detect` schema and the dashboard.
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
