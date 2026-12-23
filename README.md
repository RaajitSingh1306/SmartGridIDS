# Smart Grid IDS — Hybrid ML Intrusion Detection

**Status:** Partial   ·   **Demo:** none (local FastAPI `:8000` + NiceGUI `:8080` dashboard; synthetic fallback for demo)   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/SmartGridIDS)

Detects network flooding anomalies using an unsupervised **Isolation Forest** + **TreeSHAP** explainability engine, evaluated on real **CIC-IDS-2017** flow-level DoS/DDoS traffic (Monday benign baseline → Wednesday DoS / Friday DDoS) alongside a separate synthetic telemetry generator. On Wednesday DoS, calibrated Isolation Forest reaches **ROC-AUC 0.928 ± 0.002** (`0.698` recall, `0.020` FPR); on Friday DDoS it drops to **ROC-AUC 0.679 ± 0.005** (`0.148` recall, `0.098` FPR), **barely beating the single-feature oriented `pps_rule` on ROC-AUC (`0.679` vs `0.667`) and losing on PR-AUC (`0.647` vs `0.687`)** (`pps_rule` uses the *other* day's labels to set its direction while Isolation Forest uses none).

## Problem

Smart-grid and OT network operators need to spot flooding/DoS anomalies in real time without labelled attack signatures and see *which* flow features triggered an alert. This project supports **anomaly triage and explainable alerting** via a FastAPI service and NiceGUI SOC dashboard.

## Dataset

- **Real benchmark:** CIC-IDS-2017 (`Monday`, `Wednesday`, `Friday-Afternoon` CSVs from <https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset>), used as a flow-level DoS/DDoS flooding proxy.
- **Synthetic demo fallback:** `backend/data_gen.py` generates `synthetic_easy` and `synthetic_overlap` streams strictly for UI demos and regression tests (not real-world evidence).
- **Target:** Binary anomaly (`BENIGN` vs DoS/DDoS attack flows).
- **License:** CIC-IDS-2017 academic/research terms.

## Data transformations

- **Cleaning:** Deduplicates flows and handles invalid/infinite values (`eval_cic.py`).
- **Real-data split:** Unsupervised **temporal/day-based split** — Isolation Forest (200 trees) fits on 70% of cleaned Monday benign rows (≤200,000); alert threshold = 99th percentile of held-out 30% Monday benign scores (target 1% FPR). Tested on Wednesday DoS and Friday DDoS with same-day benign rows.
- **Leakage checks:** Attack labels are never seen by `IF_calibrated` / `IF_auto` during training or threshold calibration. `RF_supervised_other_day` is explicitly labelled as a cross-day supervised reference.

## Data limitations

- **Not actual smart-grid traffic:** CIC-IDS-2017 is enterprise IT traffic, used only as a flooding proxy.
- **Cross-day benign shift:** False-positive rate rises from 1% target on Monday to `2.0%` on Wednesday and `9.8%` on Friday (`IF_calibrated`).
- **Synthetic results ≠ real performance:** `synthetic_easy` numbers are trivially separable and kept collapsed separately below.

## Approach

- **Baselines:** `pps_rule` (packet rate per second), `IF_auto`, and `RF_supervised_other_day` (supervised cross-day upper bound).
- **Primary unsupervised model:** Calibrated `IsolationForest` (`IF_calibrated`) with **TreeSHAP** explanations on flagged rows.
- **Why chosen:** Requires no attack labels at training time and provides fast per-alert feature attribution (`43.3 ms` median with `2.3 ms` TreeSHAP).

## System design and implementation

```mermaid
flowchart LR
    A[CIC-IDS-2017 / data_gen.py] --> B[Clean & Scale<br/>eval_cic.py / eval_ids.py]
    B --> C[Isolation Forest + TreeSHAP<br/>backend/]
    C --> D[FastAPI :8000]
    D --> E[NiceGUI Dashboard :8080]
```

| Layer | Stack |
| --- | --- |
| ML & Explainability | Python, scikit-learn (`IsolationForest`, `RandomForest`), SHAP (`TreeExplainer`) |
| Serving & UI | FastAPI, uvicorn, NiceGUI, Docker |
| Verification | pytest (includes README block assertions in `tests/test_cic_readme.py` & `test_smoke.py`) |

## Repository layout

```text
Smart Grid IDS/
├── backend/       # FastAPI serving layer, data_gen.py, IDS models
├── frontend/      # NiceGUI SOC dashboard (:8080)
├── models/        # Saved model artifacts
├── results/       # cic_results.json/csv, ids_results.json/csv, data_report.json
├── eval_cic.py    # Real CIC-IDS-2017 evaluation & CIC-RESULTS block generator
├── eval_ids.py    # Synthetic evaluation & RESULTS block generator
└── tests/         # Offline pytest suite (including README sync tests)
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run offline verification & tests (checks README tables match results/*.json)
python -m pytest -q

# 3. Run API & dashboard locally (two terminals)
uvicorn backend.main:app --port 8000
python frontend/app.py

# 4. Re-run CIC-IDS-2017 eval (requires raw CSVs in data/)
python eval_cic.py data/
```

**Expected output:** `pytest -q` passes all tests including `test_readme_cic_block_matches_json` and `test_readme_results_block_matches_json`.

## Results and findings

### Real-data results: CIC-IDS-2017 (flow-level DoS/DDoS as a flooding proxy)

**Protocol:** Isolation Forest (200 trees) fitted on 70% of cleaned Monday benign rows ($\le 200{,}000$ rows); alert threshold = 99th percentile of the remaining 30% Monday rows; tested on Wednesday (DoS) and Friday-Afternoon (DDoS) with same-day benign rows. `RF_supervised_other_day` is a cross-day supervised baseline trained with labels on the opposite test day.

<!-- CIC-RESULTS:START (generated by eval_cic.py from results/cic_results.json; do not edit by hand) -->
Mean ± sd over seeds 0-4 (scikit-learn 1.9.1). Alert threshold = 99th percentile of held-out Monday benign scores (target false-alarm rate 1%).

| Test set | Model | FPR on same-day benign | Recall | Precision at 5% attack prevalence | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| wednesday_DoS | IF_calibrated | 0.020 ± 0.001 | 0.698 ± 0.033 | 0.651 ± 0.008 | 0.928 ± 0.002 | 0.825 ± 0.007 |
| wednesday_DoS | IF_auto | 0.092 ± 0.004 | 0.877 ± 0.001 | 0.335 ± 0.009 | 0.928 ± 0.002 | 0.825 ± 0.007 |
| wednesday_DoS | pps_rule | 0.006 ± 0.000 | 0.017 ± 0.000 | 0.132 ± 0.003 | 0.883 ± 0.000 | 0.777 ± 0.000 |
| wednesday_DoS | RF_supervised_other_day | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.036 ± 0.005 | 0.965 ± 0.006 | 0.931 ± 0.009 |
| friday_DDoS | IF_calibrated | 0.098 ± 0.001 | 0.148 ± 0.026 | 0.073 ± 0.012 | 0.679 ± 0.005 | 0.647 ± 0.003 |
| friday_DDoS | IF_auto | 0.238 ± 0.002 | 0.635 ± 0.000 | 0.123 ± 0.001 | 0.679 ± 0.005 | 0.647 ± 0.003 |
| friday_DDoS | pps_rule | 0.003 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.000 | 0.667 ± 0.000 | 0.687 ± 0.000 |
| friday_DDoS | RF_supervised_other_day | 0.001 ± 0.000 | 0.635 ± 0.001 | 0.977 ± 0.002 | 0.896 ± 0.047 | 0.922 ± 0.032 |

Wednesday recall by attack type (IF_calibrated / IF_auto / pps_rule):

| Attack | n (after dedup) | IF_calibrated | IF_auto | pps_rule |
|---|---|---|---|---|
| DoS GoldenEye | 10286 | 0.002 ± 0.002 | 0.657 ± 0.017 | 0.158 ± 0.002 |
| DoS Hulk | 172802 | 0.774 ± 0.035 | 0.900 ± 0.000 | 0.002 ± 0.000 |
| DoS Slowhttptest | 5228 | 0.049 ± 0.025 | 0.831 ± 0.005 | 0.000 ± 0.000 |
| DoS slowloris | 5384 | 0.207 ± 0.110 | 0.586 ± 0.006 | 0.221 ± 0.004 |
| Heartbleed | 11 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
<!-- CIC-RESULTS:END -->

**What didn't work:**
- **Packet-rate baseline (`pps_rule`) orientation:** The original `pps_rule` pointed in the wrong direction and scored `0.117` / `0.333` ROC-AUC — a bug discovered from inspecting test results. It is now oriented using the *other* test day's labels (the same protocol as `RF_supervised_other_day`: Wednesday from Friday, Friday from Wednesday), with the threshold taken from the matching tail of Monday calibration packet rates. Note that **`pps_rule` uses labels (from the other day) to set direction, whereas Isolation Forest uses no attack labels**. On Friday DDoS, Isolation Forest barely beats this one-feature rule.
- **Calibrated IF on low-rate/stealth attacks:** near-zero recall on `DoS GoldenEye` (`0.002`) and `DoS Slowhttptest` (`0.049`).
- **Friday DDoS shift:** benign FPR jumped to `0.098` (nearly 10× the 1% target) while recall dropped to `0.148`.

### Synthetic-data results (demo generator only, not evidence of real performance)

<details>
<summary>Show the synthetic-data table and notes (no number in this block describes real traffic)</summary>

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

</details>

## Project limitations

- **Enterprise IT proxy:** No real SCADA/Modbus/DNP3/IEC 61850 packet captures evaluated.
- **Static Monday threshold:** Does not adapt to day-to-day traffic drift.
- **Overlaps with ThreatMind:** Both use CIC-IDS-2017; Smart Grid IDS focuses on unsupervised anomaly detection + NiceGUI.

## Possible upgrades

1. **Test on real OT/ICS datasets** (e.g., SWaT, WADI, or IEC 61850 packet captures).
2. **Adaptive online thresholding** using rolling benign quantile estimation to curb Friday FPR drift.
3. **Add flow-sequence / temporal features** to improve recall on slow-rate attacks (`GoldenEye`, `Slowhttptest`).
4. **Integrate packet-level features** via `profile_pcap.py` for live interface capture.
5. **Unify benchmarking** with `ThreatMind` on identical deduplicated day-based splits.

## License

[MIT License](LICENSE). Research and educational project only.
