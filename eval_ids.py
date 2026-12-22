"""
eval_ids.py : ONE seeded run (seeds 0-9) -> results/ids_results.json + results/ids_results.csv
              + the generated results table in README.md (between the RESULTS markers).
Rerun:  python eval_ids.py
All data here is SYNTHETIC (backend/data_gen.py). The real ICICCD-2025 CSV is not in this repo.
Per seed: regenerate the data, stratified 70/30 split, fit every model on the train part only.
"""
import json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import sklearn, shap
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score,
                             average_precision_score)
from backend.data_gen import generate_synthetic
from backend.detector import EnsembleDetector, FEATURES, RF_TARGET

SEEDS = list(range(10))
BUDGET = 0.05                      # alert budget: the 5% highest-scoring test rows
DATASETS = ("synthetic_easy", "synthetic_overlap")
MODELS = ("IF_alone", "ensemble", "RF_residual_alone", "pps_95th_rule",
          "LogReg_supervised", "RF_classifier_supervised")
METRICS = ("precision", "recall", "f1", "pr_auc", "recall_at_budget")
DESC = {"synthetic_easy": "synthetic_easy (attack ranges do not overlap normal)",
        "synthetic_overlap": "synthetic_overlap (attack means ~1.5 sd above normal)"}
START, END = "<!-- RESULTS:START", "<!-- RESULTS:END -->"


def hard_variant(seed, n=3000, rate=0.05):
    """Overlapping attacks: attack means pulled to ~1.5 sd above normal means (low-and-slow flood)."""
    rng = np.random.default_rng(seed)
    n_attacks = int(n * rate)
    n_normal = n - n_attacks

    def make_normal(mean, std, count):
        return rng.normal(mean, std, count)

    normal_df = pd.DataFrame({
        FEATURES[0]: make_normal(110, 30, n_normal),
        FEATURES[1]: make_normal(549, 150, n_normal),
        FEATURES[2]: make_normal(23, 8, n_normal),
        FEATURES[3]: make_normal(33, 10, n_normal),
        "Anomaly": 0,
    })
    attack_df = pd.DataFrame({
        FEATURES[0]: make_normal(155, 30, n_attacks),
        FEATURES[1]: make_normal(775, 150, n_attacks),
        FEATURES[2]: make_normal(35, 8, n_attacks),
        FEATURES[3]: make_normal(48, 10, n_attacks),
        "Anomaly": 1,
    })
    return (
        pd.concat([normal_df, attack_df], ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def flag_metrics(y, y_pred):
    """Compute binary classification metrics and confusion-matrix counts."""
    return dict(
        precision=round(precision_score(y, y_pred, zero_division=0), 4),
        recall=round(recall_score(y, y_pred, zero_division=0), 4),
        f1=round(f1_score(y, y_pred, zero_division=0), 4),
        accuracy=round(accuracy_score(y, y_pred), 4),
        tp=int(((y == 1) & (y_pred == 1)).sum()),
        fp=int(((y == 0) & (y_pred == 1)).sum()),
        fn=int(((y == 1) & (y_pred == 0)).sum()),
        tn=int(((y == 0) & (y_pred == 0)).sum()),
    )


def rank_metrics(y, scores):
    """Compute PR-AUC and recall within the top BUDGET fraction of scores."""
    top_k = int(np.ceil(BUDGET * len(y)))
    top_indices = np.argsort(-scores, kind="stable")[:top_k]
    return dict(
        pr_auc=round(float(average_precision_score(y, scores)), 4),
        recall_at_budget=round(float(y[top_indices].sum() / y.sum()), 4),
    )


def run_one(df, name, seed):
    """Run one stratified 70/30 train/test evaluation across all models for a single seed."""
    train_df, test_df = train_test_split(df, test_size=0.3, stratify=df.Anomaly, random_state=seed)
    detector = EnsembleDetector()
    detector.train(train_df)                                   # fit on train only
    y_test = test_df.Anomaly.values.astype(int)
    y_train = train_df.Anomaly.values.astype(int)
    X = test_df[FEATURES].values.astype(float)
    X_test_scaled = detector.scaler.transform(X)
    fused, if_raw, residuals = detector.score_arrays(X)
    if_scores = -if_raw
    if_preds = (detector.if_model.predict(X_test_scaled) == -1).astype(int)
    rf_preds = (residuals > detector.rf_threshold).astype(int)
    ensemble_preds = (fused >= detector.fusion_threshold).astype(int)
    pps_threshold = np.percentile(train_df[RF_TARGET].values, 95)  # univariate rule baseline
    pps_scores = test_df[RF_TARGET].values.astype(float)
    X_train = train_df[FEATURES].values.astype(float)
    scaler = StandardScaler().fit(X_train)
    logreg = LogisticRegression(max_iter=1000).fit(scaler.transform(X_train), y_train)
    logreg_scores = logreg.predict_proba(scaler.transform(X))[:, 1]
    rf_clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_train, y_train)
    rf_clf_scores = rf_clf.predict_proba(X)[:, 1]
    cases = (
        ("IF_alone", if_preds, rank_metrics(y_test, if_scores)),
        ("ensemble", ensemble_preds, rank_metrics(y_test, fused)),
        ("RF_residual_alone", rf_preds, rank_metrics(y_test, residuals)),
        ("pps_95th_rule", (pps_scores > pps_threshold).astype(int), rank_metrics(y_test, pps_scores)),
        ("LogReg_supervised", (logreg_scores >= 0.5).astype(int), rank_metrics(y_test, logreg_scores)),
        ("RF_classifier_supervised", (rf_clf_scores >= 0.5).astype(int), rank_metrics(y_test, rf_clf_scores)),
    )
    rows = [
        dict(
            seed=seed,
            dataset=name,
            model=model_name,
            n_test=len(test_df),
            n_attacks=int(y_test.sum()),
            **flag_metrics(y_test, preds),
            **ranking,
        )
        for model_name, preds, ranking in cases
    ]
    return rows, int((ensemble_preds != if_preds).sum()), detector, test_df, residuals


def summarise(rows):
    """Aggregate per-seed metrics into mean and sample std by dataset and model."""
    df = pd.DataFrame(rows)
    summary = {}
    for dataset_name in DATASETS:
        summary[dataset_name] = {}
        for model_name in MODELS:
            group = df[(df.dataset == dataset_name) & (df.model == model_name)]
            cell = {}
            for col in METRICS + ("fp",):
                values = group[col].astype(float)
                mean = None if values.isna().all() else round(float(values.mean()), 4)
                sd = None if values.isna().all() or len(values) < 2 else round(float(values.std(ddof=1)), 4)
                cell[col] = dict(mean=mean, sd=sd)
            summary[dataset_name][model_name] = cell
    return summary


def render_block(out):
    """Markdown results table from the saved JSON (also used by tests/test_smoke.py)."""
    summary = out["summary"]
    first_row = out["results"][0]

    def format_cell(metric):
        return "-" if metric["mean"] is None else f"{metric['mean']:.3f} ± {metric['sd']:.3f}"

    lines = [
        START + " (generated by eval_ids.py from results/ids_results.json; do not edit by hand) -->",
        f"Mean ± sd over seeds {out['seeds'][0]}-{out['seeds'][-1]} "
        f"(scikit-learn {out['env']['scikit_learn']}). Test set per seed: {first_row['n_test']} rows, {first_row['n_attacks']} attacks.",
        "",
        "| Dataset | Model | Precision | Recall | F1 | PR-AUC | Recall @ 5% alert budget |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset_name in DATASETS:
        for model_name in MODELS:
            metrics = summary[dataset_name][model_name]
            lines.append(
                f"| {DESC[dataset_name]} | {model_name} | "
                + " | ".join(format_cell(metrics[metric_name]) for metric_name in METRICS)
                + " |"
            )
    lines.append(END)
    return "\n".join(lines)


def update_readme(out, path="README.md"):
    """Replace the generated synthetic-results block between RESULTS markers in README.md."""
    readme_path = Path(path)
    if not readme_path.exists():
        return "README.md not found: table not written"
    text = readme_path.read_text(encoding="utf-8")              # universal newlines
    raw = readme_path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    if START not in text or END not in text:
        return "RESULTS markers not found in README.md: table not written"
    start_idx = text.index(START)
    end_idx = text.index(END) + len(END)
    updated = text[:start_idx] + render_block(out) + text[end_idx:]
    with open(readme_path, "w", encoding="utf-8", newline="") as handle:
        handle.write(updated.replace("\n", eol))
    return "README.md results table updated"


def main():
    """Run seeded synthetic benchmarks, latency/diagnostic checks, and persist outputs."""
    rows, diffs, rf_res = [], {n: 0 for n in DATASETS}, {"normal": [], "attack": [], "thr": []}
    train_reported = {}
    for seed in SEEDS:
        easy, hard = generate_synthetic(seed=seed), hard_variant(seed)
        for name, df in (("synthetic_easy", easy), ("synthetic_overlap", hard)):
            run_rows, diff, detector, test_df, residuals = run_one(df, name, seed)
            rows += run_rows
            diffs[name] += diff
            if seed == SEEDS[0]:
                train_reported[name] = detector.train_metrics    # what POST /train reports (30% held-out split)
            if name == "synthetic_easy":
                y_test = test_df.Anomaly.values
                rf_res["normal"].append(residuals[y_test == 0].mean())
                rf_res["attack"].append(residuals[y_test == 1].mean())
                rf_res["thr"].append(detector.rf_threshold)
                if seed == SEEDS[0]:
                    first_easy_df, lat_detector, lat_test_df = easy, detector, test_df  # diagnostics + latency use the first seed
        print("seed", seed, "done", flush=True)

    # latency (ms): warm-up, then normal and attack records interleaved so drift hits both equally
    normal_records = lat_test_df[lat_test_df.Anomaly == 0][FEATURES].to_dict("records")
    attack_records = lat_test_df[lat_test_df.Anomaly == 1][FEATURES].to_dict("records")
    for rec in normal_records[:30]:
        lat_detector.predict_one(rec)
    normal_latencies, attack_latencies = [], []
    for _ in range(3):
        for normal_rec, attack_rec in zip(normal_records, attack_records):
            start_time = time.perf_counter()
            lat_detector.predict_one(normal_rec)
            normal_latencies.append((time.perf_counter() - start_time) * 1e3)
            start_time = time.perf_counter()
            lat_detector.predict_one(attack_rec)
            attack_latencies.append((time.perf_counter() - start_time) * 1e3)
    X_shap_scaled = lat_detector.scaler.transform(lat_test_df[FEATURES].values.astype(float)[:100])
    shap_latencies = []
    for i in range(100):
        start_time = time.perf_counter()
        lat_detector.shap_explainer.shap_values(X_shap_scaled[i:i + 1], check_additivity=False)
        shap_latencies.append((time.perf_counter() - start_time) * 1e3)

    def percentile(values, pct):
        return round(float(np.percentile(values, pct)), 2)

    latency = dict(
        predict_one_normal_ms_median=percentile(normal_latencies, 50),
        predict_one_normal_ms_p95=percentile(normal_latencies, 95),
        predict_one_attack_ms_median=percentile(attack_latencies, 50),
        predict_one_attack_ms_p95=percentile(attack_latencies, 95),
        shap_ms_median=percentile(shap_latencies, 50),
        shap_ms_p95=percentile(shap_latencies, 95),
        n_per_group=len(normal_latencies),
    )

    # ---- checks that back README claims (first seed) ------------------------------------
    X_easy = first_easy_df[FEATURES].values.astype(float)
    scaler_preds = {}
    for scaler_name, scaler in (("robust", RobustScaler()), ("standard", StandardScaler()), ("none", None)):
        X_variant = X_easy if scaler is None else scaler.fit_transform(X_easy)
        scaler_preds[scaler_name] = (
            IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
            .fit(X_variant)
            .predict(X_variant)
        )
    scaler_check = dict(
        rows=len(X_easy),
        seed=SEEDS[0],
        robust_vs_standard_agree=float((scaler_preds["robust"] == scaler_preds["standard"]).mean()),
        robust_vs_none_agree=float((scaler_preds["robust"] == scaler_preds["none"]).mean()),
    )
    PAPER = {
        "Packet_Transmission_Rate_pps": (110.30, 44.93),
        "Data_Volume_KBps": (548.93, 228.36),
        "Requests_per_SM": (22.97, 13.64),
        "Network_Latency_ms": (33.33, 16.23),
    }  # paper summary statistics, whole dataset
    generator_vs_paper = {
        feature: dict(
            paper_mean=PAPER[feature][0],
            paper_std=PAPER[feature][1],
            synth_mean=round(float(first_easy_df[feature].mean()), 2),
            synth_std=round(float(first_easy_df[feature].std()), 2),
        )
        for feature in FEATURES
    }
    rf_residual_mean_test = dict(
        normal=round(float(np.mean(rf_res["normal"])), 2),
        attack=round(float(np.mean(rf_res["attack"])), 2),
        rf_threshold=round(float(np.mean(rf_res["thr"])), 2),
        mean_over_seeds=len(SEEDS),
    )
    env = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scikit_learn=sklearn.__version__,
        shap=shap.__version__,
        run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    rows_json = [{k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()} for row in rows]
    payload = dict(
        seeds=SEEDS,
        env=env,
        data="SYNTHETIC (backend/data_gen.py, n=3000, 5% attacks); overlap variant = eval_ids.hard_variant",
        data_date_range="n/a (synthetic rows have no timestamps)",
        split="per seed: stratified 70/30, every model fit on the train part only",
        alert_budget_fraction=BUDGET,
        ensemble_rows_differing_from_IF_alone_total_over_seeds=diffs,
        train_reported_metrics=train_reported,
        scaler_check=scaler_check,
        generator_vs_paper=generator_vs_paper,
        rf_residual_mean_test=rf_residual_mean_test,
        latency_model="synthetic_easy, first seed",
        latency=latency,
        summary=summarise(rows),
        results=rows_json,
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/ids_results.json").write_text(json.dumps(payload, indent=2) + "\n", newline="\n")
    pd.DataFrame(rows).to_csv("results/ids_results.csv", index=False, lineterminator="\n")
    print(render_block(payload))
    print(diffs)
    print(latency)
    print(update_readme(payload))


def check_sync() -> int:
    """Verify README generated results tables match the saved JSON artifacts."""
    out = json.loads(Path("results/ids_results.json").read_text(encoding="utf-8"))
    readme = Path("README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    if render_block(out) not in readme:
        print("FAIL: README.md results table does not match results/ids_results.json")
        return 1
    if Path("results/cic_results.json").exists():
        import eval_cic
        cic = json.loads(Path("results/cic_results.json").read_text(encoding="utf-8"))
        if hasattr(eval_cic, "render_block") and eval_cic.render_block(cic) not in readme:
            print("FAIL: README.md CIC-IDS-2017 table does not match results/cic_results.json")
            return 1
    print("PASS: Smart Grid IDS README tables match saved results JSON.")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check_sync())
    main()
