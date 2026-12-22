> **READ FIRST:** this repo has two separate evaluations. **Real data:** CIC-IDS-2017 flow traffic (a lab enterprise network, **not smart-grid traffic**), section 7, rerun with `python eval_cic.py`. **SYNTHETIC data:** the 4-feature generator that the API and dashboard still use, rerun with `python eval_ids.py`. The served model (`/detect`, `/train`, dashboard) is trained on the synthetic generator only, not on CIC-IDS-2017. On the synthetic data, `EnsembleDetector` fits the `RandomForestRegressor` exclusively on Isolation Forest inliers (`IF.predict == 1`, unsupervised) and combines empirical tail quantiles via weighted Fisher tail fusion ($1 - (1 - q_{\text{IF}})^{0.6}(1 - q_{\text{RF}})^{0.4}$), while `TreeSHAP` attributes all 4 `FEATURES` directly on `if_model`.
>
> **Status:** the real-data evaluation (section 7) is done and reproducible. **Not done:** the FastAPI service, `/train`, and the dashboard still serve a model trained on the 4-feature synthetic generator, because CIC-IDS-2017 has 66 different flow features and the service schema was not changed. Retraining the service on real data is listed in the roadmap (section 13).

# Smart Grid IDS — Hybrid ML Intrusion Detection & Real-Time Explainability Engine

[![FastAPI Serving](https://img.shields.io/badge/FastAPI-REST%20%26%20WebSocket-009688)](#10-api-reference--sample-requests)
[![NiceGUI Dashboard](https://img.shields.io/badge/NiceGUI-Interactive%20Frontend-red)](#9-getting-started--verification)
[![Detection Engine](https://img.shields.io/badge/Ensemble-IsoForest%20%2B%20RF-0284c7)](#3-system-architecture--pipeline)
[![Explainability](https://img.shields.io/badge/Explainability-Tree%20SHAP-blue)](#3-system-architecture--pipeline)
[![Docker Ready](https://img.shields.io/badge/Docker-Multi--Stage%20Compose-2496ED)](#11-deployment--security-posture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

| Endpoint / Service | Target / Port | Description |
| --- | --- | --- |
| **FastAPI REST API** | `http://localhost:8000` | Detection, alert-log, and metrics service (set `API_KEY` to require `X-API-Key`) |
| **Interactive API Docs** | `http://localhost:8000/docs` | OpenAPI / Swagger interactive endpoint documentation |
| **NiceGUI SOC Dashboard** | `http://localhost:8080` | Real-time telemetry monitoring, WebSocket replay, and model controls |
| **WebSocket Telemetry Stream** | `ws://localhost:8000/ws/stream` | Server-push replay of the dataset, one row per `delay_ms` (100–5000) |

An end-to-end cybersecurity intrusion detection system (IDS) for identifying, grading, and diagnosing flooding (Denial-of-Service / DoS) attacks in smart grid Advanced Metering Infrastructure (AMI). Building on **ICICCD-2025** (*"Flooding Attack in Smart Grid"*), this repository turns an offline exploratory script into an operational service: an **Isolation Forest + IF-inlier Random Forest Regressor** fused via calibrated Fisher tail quantiles, **4-feature TreeSHAP attribution directly on `if_model`**, 4-tier severity triage, an asynchronous **FastAPI** backend with WebSocket streaming, an **aiosqlite** audit trail, and an interactive **NiceGUI** operations console.

---

## Quick Start & Repo Layout

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000   # FastAPI backend (Swagger at /docs)
python frontend/app.py                         # NiceGUI SOC dashboard (:8080)
python eval_ids.py --check && python -m pytest -q
```

| Path | Role |
| --- | --- |
| `backend/` | FastAPI app (`main.py`), `EnsembleDetector`, `data_gen.py`, `cic_data.py`, `aiosqlite` log (`db.py`), and `routers/` |
| `frontend/app.py` | NiceGUI interactive SOC dashboard & WebSocket replay |
| `eval_ids.py` / `eval_cic.py` | Reproducible synthetic & CIC-IDS-2017 benchmarks + README table sync |
| `profile_pcap.py` | Pure-Python streaming pcap profiler |
| `results/` | Saved JSON/CSV evaluation outputs and data reports |
| `tests/` | Smoke, API, auth, and README-sync pytest suite |

---

## Table of Contents

- [1. Overview & Key Capabilities](#1-overview--key-capabilities)
- [2. Research Paper → Production Upgrades](#2-research-paper--production-upgrades)
- [3. System Architecture & Pipeline](#3-system-architecture--pipeline)
- [4. Tech Stack & Libraries](#4-tech-stack--libraries)
- [5. Telemetry Data: Real (CIC-IDS-2017) & Synthetic Fallback](#5-telemetry-data-real-cic-ids-2017--synthetic-fallback)
- [6. Engineering Challenges & Solutions](#6-engineering-challenges--solutions)
- [7. Results & Evaluation](#7-results--evaluation)
- [8. Project Structure](#8-project-structure)
- [9. Getting Started & Verification](#9-getting-started--verification)
- [10. API Reference & Sample Requests](#10-api-reference--sample-requests)
- [11. Deployment & Security Posture](#11-deployment--security-posture)
- [12. Connected Portfolio Projects](#12-connected-portfolio-projects)
- [13. Limitations & Roadmap](#13-limitations--roadmap)
- [14. Citation, License & Disclaimer](#14-citation-license--disclaimer)

---

## 1. Overview & Key Capabilities

In smart grid cyber-physical architectures, smart meters (SM) stream operational telemetry to Data Aggregation Points (DAPs) and SCADA servers. Flooding attacks saturate these constrained channels, dropping grid state updates. Given real-time network flow telemetry, the Smart Grid IDS engine provides:

- **Calibrated Fisher Tail-Quantile Fusion**: Combines the `IsolationForest` anomaly quantile ($q_{\text{IF}}$, weight $0.6$) with an IF-inlier `RandomForestRegressor` residual quantile ($q_{\text{RF}}$, weight $0.4$) via $s_{\text{ens}} = 1 - (1 - q_{\text{IF}})^{0.6}(1 - q_{\text{RF}})^{0.4}$ calibrated at the $(1 - \text{contamination})$ quantile. This produces non-degenerate ensemble decisions (`8` rows differ from `IF_alone` on `synthetic_easy`, reducing mean FP from `0.8` to `0.4` and raising F1 from `0.991` to `0.996`; `325` rows differ on `synthetic_overlap`).
- **Local Explainability (TreeSHAP on `if_model`)**: Executes exact `TreeExplainer` Shapley path-length decomposition on `self.if_model` across all 4 `FEATURES` (`Packet_Transmission_Rate_pps`, `Data_Volume_KBps`, `Requests_per_SM`, `Network_Latency_ms`) to expose `top_feature` and `top_shap_value` (~2.3 ms median per flagged alert).
- **4-Tier Severity Grading**: Categorizes anomalies into `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL` via composite normalized IF density and OOB RF residual scores.
- **Asynchronous Audit Trail & SOC Console**: Persists flagged events in `aiosqlite` (`models/alerts.db`) and serves a reactive NiceGUI console with live KPI cards (held-out 30% split), 2s alert polling, WebSocket dataset replay, and worker-thread retraining (`POST /train`).
- **Self-Healing Data Fallback**: When no CSV is mounted, `backend/data_gen.py` synthesizes a 3,000-sample fallback dataset (`5%` attacks) so the service and tests run air-gapped.

---

## 2. Research Paper → Production Upgrades

> **R. J. Singh, G. Sharma, J. Joshi, "Flooding Attack in Smart Grid," ICICCD-2025, NIIT University, Neemrana.**
>
> **Scope & Individual Contribution:** The ICICCD-2025 paper was a 3-author group study comparing standalone Isolation Forest and Random Forest models offline. This repository is my independent productionization: `EnsembleDetector` (IF-inlier RF + Fisher tail-quantile fusion + 4-feature `if_model` TreeSHAP), 4-tier severity grading, FastAPI + WebSocket + `aiosqlite` backend, NiceGUI SOC dashboard, Docker Compose orchestration, and reproducible evaluation harnesses (`eval_ids.py`, `eval_cic.py`).

| Dimension | Research Paper (ICICCD-2025) | This Project (Production IDS) | Architectural Impact |
| --- | --- | --- | --- |
| **Model Topology** | IF & RF evaluated separately | IF-inlier RF + Fisher Tail-Quantile Fusion: $1 - (1-q_{\text{IF}})^{0.6}(1-q_{\text{RF}})^{0.4}$ | Non-degenerate continuous fusion (`333` decisions differ from `IF_alone` across 10 seeds) |
| **Explainability** | None | Exact local `TreeExplainer` on `if_model` | Attributes all 4 `FEATURES` of the IF isolation path (`top_feature`, `top_shap_value`) |
| **Severity Scoring** | Binary flag (0 / 1) | 4-tier composite severity (`LOW` → `CRITICAL`) | Prioritizes incident triage by composite IF + RF magnitude |
| **Feature Scaling** | "Scaling (if necessary)" | `RobustScaler` (median & IQR) | Invariant for IF splits; RF receives unscaled inputs (`scaler_check` in `results/ids_results.json`) |
| **Thresholding** | 95th percentile of RF residuals | $(1 - \text{contamination})$ quantile of training fused scores + OOB 95th percentile RF residual | Both IF and RF quantiles actively drive `s_ens` and `POST /train` recalibration |
| **Serving & Storage** | Offline script / notebook | Async FastAPI + WebSockets + `aiosqlite` + NiceGUI | Real-time API, streaming replay, and persistent audit log |
| **Data Resiliency** | Local CSV required | Automatic synthetic fallback generator | Runs standalone in air-gapped or CI environments |

---

## 3. System Architecture & Pipeline

> Pipeline below describes the **served 4-feature demo model** (synthetic data). The real-data CIC-IDS-2017 evaluation (Section 7) uses Isolation Forest alone on 66 flow features.

```mermaid
flowchart TD
    A[Telemetry Ingestion: POST /detect or /detect/batch] --> B[Pydantic V2 GridRecord Validation]
    B --> C[RobustScaler Preprocessing]
    C --> D[Isolation Forest if_model - 4 FEATURES]
    B --> E[IF-Inlier RandomForestRegressor - 3 Secondary Features]
    D -->|Empirical Tail Quantile q_IF, w=0.6| F[Fisher Tail-Quantile Fusion]
    E -->|OOB Residual Quantile q_RF, w=0.4| F
    F --> G{"s_ens >= theta_fusion?"}
    G -->|No| H[Normal Traffic]
    G -->|Yes| I[Anomaly / Flooding Alert]
    I --> J[4-Tier Severity Engine]
    I --> K[TreeSHAP on if_model - 4 FEATURES]
    J --> L[aiosqlite Async Persistence - models/alerts.db]
    K --> L
    L --> M[NiceGUI SOC Console & WS /ws/stream]
```

1. **Ingestion & Preprocessing**: `/detect` and `/detect/batch` (capped at 5,000 rows) validate `GridRecord` payloads via Pydantic V2; `RobustScaler` scales IF inputs.
2. **Dual-Model Scoring & Fisher Tail Fusion**: `if_model` scores all 4 features; `rf_model` (fit exclusively on `IF.predict == 1` training inliers) predicts `Packet_Transmission_Rate_pps` from `[Data_Volume_KBps, Requests_per_SM, Network_Latency_ms]` to yield residual $|y - \hat{y}|$. Empirical tail quantiles $q_{\text{IF}}$ and $q_{\text{RF}}$ fuse into $s_{\text{ens}} = 1 - (1 - q_{\text{IF}})^{0.6}(1 - q_{\text{RF}})^{0.4}$ and trigger an alert when $s_{\text{ens}} \ge \theta_{\text{fusion}}$ (calibrated at the $(1 - \text{contamination})$ training quantile).
3. **4-Tier Severity & `if_model` TreeSHAP**: Composite metric $c = 0.6 \cdot \text{norm}_{IF} + 0.4 \cdot \text{norm}_{RF}$ assigns `LOW` ($<0.25$), `MEDIUM` ($<0.50$), `HIGH` ($<0.75$), or `CRITICAL` ($\ge 0.75$). For flagged alerts, `shap.TreeExplainer(self.if_model)` attributes all 4 `FEATURES` (negative `top_shap_value` = stronger anomaly push).
4. **Async Persistence & Broadcast**: Flagged alerts write asynchronously to `models/alerts.db` (`aiosqlite`) while NiceGUI polls `/alerts` and `/metrics` or replays telemetry over `WS /ws/stream`.

---

## 4. Tech Stack & Libraries

| Library / Tool | Version (`requirements.txt`) | Purpose |
| --- | --- | --- |
| **Python** | `>=3.11` | Core runtime (tested on 3.12 in CI) |
| **FastAPI / Uvicorn** | `>=0.110.0` / `>=0.29.0` | Async REST API, OpenAPI docs, WebSockets |
| **scikit-learn** | `>=1.4.0` | `IsolationForest`, `RandomForestRegressor`, `RobustScaler` |
| **SHAP** | `>=0.44.0` | Exact $O(TLD^2)$ local `TreeExplainer` on `if_model` (4 `FEATURES`) |
| **NiceGUI / httpx / websockets** | `>=1.4.21` / `>=0.27.0` / `>=12.0` | Python-native SOC dashboard & async API/WS clients |
| **aiosqlite / Pydantic / Settings** | `>=0.20.0` / `>=2.0.0` | Async SQLite alert ledger & schema/env validation |
| **pandas / numpy / joblib** | `>=2.2.0` / `>=1.26.0` / `>=1.3.0` | Data processing, synthetic generation, model serialization |

---

## 5. Telemetry Data: Real (CIC-IDS-2017) & Synthetic Fallback

| Feature Name | Unit | Operational Normal | Flooding Attack (DoS) |
| --- | --- | --- | --- |
| `Packet_Transmission_Rate_pps` | packets/sec | $67.0 - 200.0$ | **$280.0 - 399.0$** |
| `Data_Volume_KBps` | KB/sec | $341.0 - 900.0$ | **$1500.0 - 1890.0$** |
| `Requests_per_SM` | req/meter | $8.0 - 60.0$ | **$70.0 - 104.0$** |
| `Network_Latency_ms` | ms | $10.0 - 60.0$ | **$100.0 - 152.0$** |

- **Real data (CIC-IDS-2017, not committed)**: Lab enterprise TCP flow CSVs (~0.5 GB for Monday benign, Wednesday DoS, Friday DDoS from [Kaggle](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset), placed in `data/`). Cleaned via `backend/cic_data.py` (deduplication, dropping conflicting/constant columns, `Destination Port`, and `Fwd Header Length.1`; filling `inf`/negatives with Monday medians) and evaluated with `python -m backend.cic_data && python eval_cic.py`. Date range from documentation: 3–7 July 2017 (no row timestamps; split by capture day).
- **Checked and rejected (SANDI-2024)**: IEC 104 / IEC 61850 substation captures ([Zenodo](https://zenodo.org/records/15487636)) have file-level labels and attack-free vs. attack captures recorded on different dates (2024-06-12 vs 2024-03-06) at very different packet rates; profiled in `results/sandi_profile.txt` (`profile_pcap.py`) and excluded.
- **Synthetic fallback (`backend/data_gen.py`)**: Used when `data/flooding_smart_grid_dataset.csv` is absent ($N = 3{,}000$, $5\%$ attacks; normal $\mu=[110, 549, 23, 33], \sigma=[30, 150, 8, 10]$; attack $\mu=[360, 1750, 92, 135], \sigma=[25, 80, 8, 10]$). Normal means were copied from the paper's whole-dataset summary, so it is a stand-in rather than a reproduction (`generator_vs_paper` in `results/ids_results.json`).

---

## 6. Engineering Challenges & Solutions

| Challenge | Root Cause / Impact | Implemented Solution |
| --- | --- | --- |
| **Degenerate 0.6/0.4 Binary Vote** | A naive $0.6 \cdot \text{if\_pred} + 0.4 \cdot \text{rf\_pred} \ge 0.5$ vote collapsed to `if_pred` alone; RF could never alter decisions | Replaced with IF-inlier RF fitting (`IF.predict == 1`) + Fisher tail-quantile fusion ($s_{\text{ens}} = 1 - (1-q_{\text{IF}})^{0.6}(1-q_{\text{RF}})^{0.4} \ge \theta_{\text{fusion}}$), yielding `333` non-degenerate decision differences across 10 seeds |
| **3-Feature SHAP Blind Spot** | Running `TreeExplainer` on the 3-feature RF regressor excluded `Packet_Transmission_Rate_pps` | Switched `shap.TreeExplainer` directly onto `self.if_model` across all 4 `FEATURES` (~2.3 ms median latency per alert) |
| **In-Sample RF Residual Bias** | Fitting RF on contaminated rows and thresholding in-sample residuals distorted `rf_threshold` | Fit RF on IF-screened inliers only and compute the 95th-percentile threshold from **out-of-bag (OOB)** residuals (`POST /train` recomputes both) |
| **Event Loop Blocking & Air-Gapped Boot** | Synchronous SQLite/ML calls stall FastAPI; missing CSVs crash startup | Inference runs in `run_in_threadpool`, alerts use `aiosqlite`, and `data_gen.py` provides automatic synthetic fallback |

---

## 7. Results & Evaluation

### Real-data results: CIC-IDS-2017 (flow-level DoS/DDoS as a flooding proxy)

**Protocol:** Isolation Forest (200 trees) fitted on 70% of cleaned Monday benign rows ($\le 200{,}000$ rows); alert threshold = 99th percentile of the remaining 30% Monday rows; tested on Wednesday (DoS) and Friday-Afternoon (DDoS) with same-day benign rows. `RF_supervised_other_day` is a cross-day supervised baseline trained with labels on the opposite test day.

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

**Takeaways:** Benign traffic shifts across days (Wednesday FPR `0.020`, Friday `0.098` vs `0.01` target); Wednesday recall is strong on DoS Hulk (`0.774` calibrated) but near-zero on GoldenEye (`0.002`); `pps_rule` scores below chance (`0.117` / `0.333` ROC-AUC), showing flow-level packet rate does not transfer from the paper's premise.

### Synthetic-data results (demo generator only, not evidence of real performance)

<details>
<summary>Show the synthetic-data table and notes (no number in this block describes real traffic)</summary>

**All numbers: SYNTHETIC data (`backend/data_gen.py`), seeds 0–9, stratified 70/30 split per seed, every model fit on train only. Rerun: `python eval_ids.py`.**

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

- On `synthetic_easy`, `ensemble` improves F1 over `IF_alone` (`0.996` vs `0.991`), though a univariate `pps_95th_rule` also hits `1.000`. On `synthetic_overlap`, unsupervised `IF_alone` (`0.439` F1) and `ensemble` (`0.384` F1) trail supervised baselines (`0.749` LogReg) as expected without labels.
- Median `predict_one` latency (`results/ids_results.json`): `41.41 ms` normal (no SHAP), `43.31 ms` attack (with `2.33 ms` `if_model` TreeSHAP).

</details>

### Claim Table

| Claim | Evidence | Caveat |
| --- | --- | --- |
| Calibrated IF on CIC-IDS-2017 achieves `0.928` ROC-AUC (`0.825` PR-AUC) on Wednesday DoS and `0.679` ROC-AUC on Friday DDoS | `results/cic_results.json`, `eval_cic.py` | Enterprise lab TCP flows, not AMI/SCADA smart-grid traffic |
| IF-inlier RF + Fisher tail-quantile fusion is non-degenerate (`333` decisions differ from `IF_alone` across 10 seeds; `0.996 ± 0.006` F1 on `synthetic_easy`) | `results/ids_results.json`, `backend/detector.py`, `tests/test_smoke.py` | Served 4-feature model is trained on synthetic fallback generator |
| Exact `TreeExplainer` on `if_model` attributes all 4 `FEATURES` including pure `Packet_Transmission_Rate_pps` surges (`2.33 ms` median) | `backend/detector.py`, `tests/test_smoke.py`, `results/ids_results.json` | Computed for flagged alerts only (`top_feature = None` on normal traffic) |
| NiceGUI WebSocket replay is isolated per browser session and `/detect/batch` caps payloads at `5,000` rows with atomic `executemany` inserts | `frontend/app.py`, `backend/routers/detect.py`, `backend/db.py`, `tests/test_api.py` | Single-host `aiosqlite` persistence |

---

## 8. Project Structure

```text
Smart Grid IDS/
├── .github/workflows/ci.yml   # GitHub Actions CI (eval_ids.py --check + pytest)
├── backend/
│   ├── main.py                # FastAPI app, CORS, lifespan model restore
│   ├── config.py              # Pydantic Settings (.env)
│   ├── db.py                  # Async SQLite ledger (aiosqlite)
│   ├── schemas.py             # GridRecord, DetectionResult, AlertRecord
│   ├── auth.py                # Optional X-API-Key dependency
│   ├── detector.py            # EnsembleDetector (IF + IF-inlier RF + Fisher fusion + if_model TreeSHAP)
│   ├── data_gen.py            # CSV loader + synthetic fallback generator
│   ├── cic_data.py            # CIC-IDS-2017 loader and cleaner
│   └── routers/               # detect.py, metrics.py, alerts.py, stream.py
├── frontend/app.py            # NiceGUI interactive SOC dashboard
├── results/                   # ids_results.{json,csv}, cic_results.{json,csv}, data_report.json, sandi_profile.txt
├── tests/
│   ├── test_smoke.py          # Pipeline, SHAP, fusion non-degeneracy, README sync
│   ├── test_api.py            # FastAPI TestClient endpoint & auth suite
│   └── test_cic_readme.py     # CIC README block & metadata verification
├── eval_ids.py                # Seeded synthetic eval & README sync (--check)
├── eval_cic.py                # Seeded CIC-IDS-2017 eval & README sync
├── profile_pcap.py            # SANDI-2024 pcap profiler
├── fresh_clone_test.sh        # Clean-clone verification script
├── Dockerfile                 # Multi-stage build (backend, frontend)
├── docker-compose.yml         # Service orchestration with healthchecks
├── Makefile                   # make up, make down, make logs, make test
├── requirements.txt           # Production Python dependencies
├── .env.example               # Environment template
├── LICENSE                    # MIT License
└── README.md
```

---

## 9. Getting Started & Verification

### Local Setup (Without Docker)

```bash
git clone https://github.com/RaajitSingh1306/SmartGridIDS.git
cd SmartGridIDS   # or cd "Smart Grid IDS" if cloned into a spaced folder

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Run the backend and frontend in two terminals:

```bash
# Terminal 1 — FastAPI Backend (:8000, Swagger at /docs)
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — NiceGUI SOC Dashboard (:8080)
python frontend/app.py
```

### Verification & CI

GitHub Actions (`.github/workflows/ci.yml`) and `fresh_clone_test.sh` verify README result-table integrity and the full test suite on every push:

```bash
pip install pytest
python eval_ids.py --check && python -m pytest -q
# Or via Makefile:
make test
```

---

## 10. API Reference & Sample Requests

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/detect` | Classify single record; returns anomaly flag, severity, and `if_model` TreeSHAP (alerts only) |
| `POST` | `/detect/batch` | Evaluate up to 5,000 records; returns batch summary and anomaly rate |
| `POST` | `/train` | Retrain ensemble on CSV or synthetic data and persist to disk |
| `GET` | `/metrics` | Active model precision, recall, F1, accuracy on a held-out 30% training split |
| `GET` | `/health` | Service health status and trained model state |
| `GET` | `/alerts` | Query logged alerts (`?limit=50&severity=CRITICAL`) |
| `GET` | `/alerts/count` | Total number of recorded anomaly alerts |
| `DELETE` / `POST` | `/alerts/clear` | Flush all records from `models/alerts.db` |
| `WS` | `/ws/stream` | Stream simulated telemetry packets |

```bash
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"Packet_Transmission_Rate_pps": 365.4, "Data_Volume_KBps": 1780.2, "Requests_per_SM": 94.1, "Network_Latency_ms": 132.8}'
```

---

## 11. Deployment & Security Posture

Use `docker-compose.yml` and `Dockerfile` (multi-stage `backend` on `:8000` with `/health` check and `frontend` on `:8080` with `model_store` volume):

```bash
make up    # Build and start backend + frontend in background
make logs  # Tail service logs
make down  # Stop containers
```

### Security & Hardening Summary

- **Authentication**: `API_KEY` is empty by default (air-gapped lab mode). Setting `API_KEY` in `.env` enforces `X-API-Key` on all routes except `/health` (and `?api_key=` on `/ws/stream`).
- **Evasion & Rate Limits**: Low-and-slow overlapping floods degrade recall (`0.384` F1 on `synthetic_overlap`), and there is no built-in rate limiting on `/detect` or `/train` (inference runs in `run_in_threadpool` to keep the event loop responsive).
- **Production Hardening**: Restrict `CORS_ORIGINS`, terminate TLS behind Nginx/Traefik, verify SHA-256 checksums before loading `models/saved/ensemble_detector.pkl`, and swap `aiosqlite` for `asyncpg`/PostgreSQL for multi-instance immutable audit logs. Report vulnerabilities via a GitHub issue labeled `security`.

---

## 12. Connected Portfolio Projects

- [ThreatMind](https://github.com/RaajitSingh1306/ThreatMind)
- [Credit Default Predictor](https://github.com/RaajitSingh1306/Credit-Default-Predictor)
- [Volatility Intelligence Platform](https://github.com/RaajitSingh1306/volatility-intelligence-platform)
- [SEBI RAG Bot](https://github.com/RaajitSingh1306/sebi-rag-bot)

---

## 13. Limitations & Roadmap

### Known Limitations

- **Synthetic Served Model vs. Real Flow Data**: CIC-IDS-2017 results reflect generic lab TCP flows, not AMI/SCADA traffic; the served API/dashboard uses the 4-feature synthetic generator (`synthetic_easy` is linearly separable; `synthetic_overlap` drops to `0.384` F1).
- **Cross-Day Threshold Drift & Contamination**: A 1% Monday FPR threshold drifts higher on Wednesday (`0.020`) and Friday (`0.098`); `IsolationForest(contamination=0.05)` assumes the true synthetic attack rate.
- **RF Residual & Scaler Nuances**: On `synthetic_easy`, `rf_residual_mean_test` is much higher for attacks (`246.63` vs `23.84` normal, `rf_threshold = 105.77`), but on `synthetic_overlap` `RF_residual_alone` drops to `0.185` F1. `RobustScaler` has no effect on IF splits (`scaler_check` = `1.0` agreement).
- **Single-Host State**: Uses local `aiosqlite`, one 30% split for `/metrics`, and no rate limiting.

### Roadmap

- [ ] **Retrain Service on Real Flow / Smart-Grid Data** (updating `/detect` schema and dashboard for 66-feature flows or session-matched substation captures)
- [ ] **False Data Injection (FDIA) Detection** for stealthy state-estimation manipulation
- [ ] **Kafka Ingestion & PostgreSQL/TimescaleDB** for distributed multi-substation telemetry
- [ ] **Automated SOAR Playbooks** for firewall isolation webhooks

---

## 14. Citation, License & Disclaimer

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

This project is licensed under the [MIT License](LICENSE). Developed for research, educational, and cybersecurity demonstration purposes; operational utility deployment requires NERC-CIP compliance and air-gap validation.
