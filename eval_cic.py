"""
eval_cic.py : ONE seeded run on REAL data (CIC-IDS-2017) -> results/cic_results.json + .csv.

Rerun:  python eval_cic.py          (data/ must hold the 3 CSVs; see backend/cic_data.py for the source link)
Protocol: fit Isolation Forest on Monday benign rows only (70%); alert threshold = 99th percentile of the
other 30% of Monday scores; test on Wednesday (DoS) and Friday-Afternoon (DDoS), each with its own same-day
benign rows. The CSVs carry no timestamps, so the split is by capture day, not by row time.
"""
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from backend import cic_data

SEEDS = [0, 1, 2, 3, 4]
FPR = 0.01            # alert budget on benign traffic (threshold = 99th pct of held-out Monday scores)
FIT_ROWS = 200_000    # cap on Monday rows used to fit the Isolation Forest
SUP_ROWS = 150_000    # cap on rows used to fit the supervised baseline
TESTS = {"wednesday_DoS": "wednesday", "friday_DDoS": "friday_ddos"}
OTHER = {"wednesday_DoS": "friday_ddos", "friday_DDoS": "wednesday"}   # supervised baseline trains on the OTHER day
MODELS = ("IF_calibrated", "IF_auto", "pps_rule", "RF_supervised_other_day")
METRICS = ("fpr", "recall", "precision_at_5pct_prevalence", "roc_auc", "pr_auc")
START, END = "<!-- CIC-RESULTS:START", "<!-- CIC-RESULTS:END -->"


def flag_metrics(y, flag):
    """Compute FPR, recall, precision, and precision calibrated to 5% attack prevalence."""
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    n_positives = int((y == 1).sum())
    n_negatives = int((y == 0).sum())
    tpr = tp / n_positives
    fpr = fp / n_negatives
    denom = tpr * 0.05 + fpr * 0.95
    return dict(
        fpr=fpr,
        recall=tpr,
        precision=(tp / (tp + fp)) if tp + fp else float("nan"),
        precision_at_5pct_prevalence=(tpr * 0.05 / denom) if denom > 0 else float("nan"),
    )


def rank_metrics(y, scores):
    """Compute ROC-AUC and PR-AUC for continuous anomaly scores."""
    return dict(
        roc_auc=float(roc_auc_score(y, scores)),
        pr_auc=float(average_precision_score(y, scores)),
    )


def prep(df, feature_cols, medians):
    """Fill missing values with training medians and return a float numpy array."""
    return df[feature_cols].fillna(medians).to_numpy(dtype=float)


def run(data_dir="data"):
    """Execute the multi-seed CIC-IDS-2017 benchmark across Wednesday DoS and Friday DDoS."""
    data, reports = cic_data.load_all(data_dir)
    monday_df = data["monday"]
    feature_cols = [c for c in monday_df.columns if c != "Label"]
    pps_col_idx = feature_cols.index("Flow Packets/s")
    rows, types = [], []
    for seed in SEEDS:
        seed_start = time.time()
        rng = np.random.default_rng(seed)
        perm_indices = rng.permutation(len(monday_df))
        split_idx = int(0.7 * len(monday_df))
        fit_df, cal_df = monday_df.iloc[perm_indices[:split_idx]], monday_df.iloc[perm_indices[split_idx:]]
        medians = fit_df[feature_cols].median()
        X_fit, X_cal = prep(fit_df, feature_cols, medians), prep(cal_df, feature_cols, medians)
        if len(X_fit) > FIT_ROWS:
            X_fit = X_fit[rng.choice(len(X_fit), FIT_ROWS, replace=False)]
        if_model = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1).fit(X_fit)
        if_threshold = float(np.quantile(-if_model.score_samples(X_cal), 1 - FPR))
        auto_threshold = float(-if_model.offset_)            # contamination="auto": offset_ = -0.5
        supervised_models = {}
        pps_orientation = {}
        for test_name in TESTS:
            train_df = data[OTHER[test_name]]
            y_other_full = (train_df["Label"] != "BENIGN").astype(int).to_numpy()
            other_pps_raw = prep(train_df, feature_cols, medians)[:, pps_col_idx]
            other_auc = float(roc_auc_score(y_other_full, other_pps_raw))
            sign = 1.0 if other_auc >= 0.5 else -1.0
            pps_orientation[test_name] = dict(sign=sign, other_day=OTHER[test_name], other_day_raw_auc=round(other_auc, 4))
            if len(train_df) > SUP_ROWS:
                train_df = train_df.iloc[rng.choice(len(train_df), SUP_ROWS, replace=False)]
            y_train = (train_df["Label"] != "BENIGN").astype(int).to_numpy()
            supervised_models[test_name] = (
                RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
                .fit(prep(train_df, feature_cols, medians), y_train)
            )
        for test_name, data_key in TESTS.items():
            df = data[data_key]
            labels = df["Label"].to_numpy()
            y = (labels != "BENIGN").astype(int)
            X = prep(df, feature_cols, medians)
            if_scores = -if_model.score_samples(X)
            sign = pps_orientation[test_name]["sign"]
            pps_scores = sign * X[:, pps_col_idx]
            pps_threshold = float(np.quantile(sign * X_cal[:, pps_col_idx], 1 - FPR))
            rf_scores = supervised_models[test_name].predict_proba(X)[:, 1]
            cases = (
                ("IF_calibrated", if_scores >= if_threshold, if_scores, if_threshold),
                ("IF_auto", if_scores > auto_threshold, if_scores, auto_threshold),
                ("pps_rule", pps_scores > pps_threshold, pps_scores, pps_threshold),
                ("RF_supervised_other_day", rf_scores >= 0.5, rf_scores, 0.5),
            )
            for model_name, preds, scores, threshold in cases:
                rows.append(
                    dict(
                        seed=seed,
                        test=test_name,
                        model=model_name,
                        n_test=len(y),
                        n_attacks=int(y.sum()),
                        n_benign=int((y == 0).sum()),
                        threshold=threshold,
                        pps_sign=(sign if model_name == "pps_rule" else None),
                        **flag_metrics(y, preds),
                        **rank_metrics(y, scores),
                    )
                )
                if test_name == "wednesday_DoS" and model_name != "RF_supervised_other_day":
                    for attack_name in sorted(set(labels) - {"BENIGN"}):
                        attack_mask = labels == attack_name
                        types.append(
                            dict(
                                seed=seed,
                                model=model_name,
                                attack=attack_name,
                                n=int(attack_mask.sum()),
                                recall=float(preds[attack_mask].mean()),
                            )
                        )
        print("seed", seed, "done in", round(time.time() - seed_start), "s", flush=True)
    return rows, types, reports, feature_cols, pps_orientation


def summarise(rows, types):
    """Aggregate per-seed metrics by test set/model and Wednesday recall by attack type."""
    df = pd.DataFrame(rows)
    summary = {}
    for test_name in TESTS:
        summary[test_name] = {}
        for model_name in MODELS:
            group = df[(df.test == test_name) & (df.model == model_name)]
            summary[test_name][model_name] = {
                col: dict(mean=round(float(group[col].mean()), 4), sd=round(float(group[col].std(ddof=1)), 4))
                for col in METRICS
            }
    types_df = pd.DataFrame(types)
    by_attack = {}
    for (model_name, attack_name), group in types_df.groupby(["model", "attack"]):
        by_attack.setdefault(attack_name, {"n": int(group["n"].iloc[0])})[model_name] = dict(
            mean=round(float(group["recall"].mean()), 4),
            sd=round(float(group["recall"].std(ddof=1)), 4),
        )
    return summary, by_attack


def render_block(out):
    """Render the Markdown CIC-IDS-2017 results tables from the saved JSON payload."""
    summary, by_attack = out["summary"], out["wednesday_attack_types"]

    def format_cell(metric):
        return "-" if metric["mean"] != metric["mean"] else f"{metric['mean']:.3f} \u00b1 {metric['sd']:.3f}"

    lines = [
        START + " (generated by eval_cic.py from results/cic_results.json; do not edit by hand) -->",
        f"Mean \u00b1 sd over seeds {out['seeds'][0]}-{out['seeds'][-1]} (scikit-learn {out['env']['scikit_learn']}). "
        f"Alert threshold = 99th percentile of held-out Monday benign scores (target false-alarm rate {out['fpr_budget']:.0%}).",
        "",
        "| Test set | Model | FPR on same-day benign | Recall | Precision at 5% attack prevalence | ROC-AUC | PR-AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    for test_name in TESTS:
        for model_name in MODELS:
            metrics = summary[test_name][model_name]
            lines.append(
                f"| {test_name} | {model_name} | "
                + " | ".join(format_cell(metrics[metric_name]) for metric_name in METRICS)
                + " |"
            )
    lines += [
        "",
        "Wednesday recall by attack type (IF_calibrated / IF_auto / pps_rule):",
        "",
        "| Attack | n (after dedup) | IF_calibrated | IF_auto | pps_rule |",
        "|---|---|---|---|---|",
    ]
    for attack_name, attack_stats in sorted(by_attack.items()):
        lines.append(
            f"| {attack_name} | {attack_stats['n']} | "
            + " | ".join(format_cell(attack_stats[model_name]) for model_name in ("IF_calibrated", "IF_auto", "pps_rule"))
            + " |"
        )
    lines.append(END)
    return "\n".join(lines)


def update_readme(out, path="README.md"):
    """Replace the generated CIC-IDS-2017 block between CIC-RESULTS markers in README.md."""
    readme_path = Path(path)
    if not readme_path.exists():
        return "README.md not found: table not written"
    raw = readme_path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if START not in text or END not in text:
        return "CIC-RESULTS markers not found in README.md: table not written"
    start_idx = text.index(START)
    end_idx = text.index(END) + len(END)
    with open(readme_path, "w", encoding="utf-8", newline="") as handle:
        handle.write((text[:start_idx] + render_block(out) + text[end_idx:]).replace("\n", eol))
    return "README.md CIC results table updated"


def main(data_dir="data"):
    """Run CIC-IDS-2017 evaluation, write JSON/CSV artifacts, and update README.md."""
    rows, types, reports, feature_cols, pps_orientation = run(data_dir)
    summary, by_attack = summarise(rows, types)
    env = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scikit_learn=sklearn.__version__,
        run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    payload = dict(
        seeds=SEEDS,
        env=env,
        dataset="CIC-IDS-2017 (real captured traffic, enterprise testbed; NOT smart-grid traffic)",
        source=cic_data.KAGGLE_URL,
        data_date_range="no timestamp column in these CSVs; capture week 3-7 July 2017 per dataset documentation (not derived from rows)",
        protocol="fit IF on Monday benign (70%); threshold = 99th pct of other 30% of Monday scores; test Wed DoS and Fri DDoS with same-day benign; pps_rule sign oriented from the OTHER test day's labels (note: original wrong direction was discovered from test results)",
        fpr_budget=FPR,
        n_features=len(feature_cols),
        features=feature_cols,
        pps_rule_orientation=pps_orientation,
        supervised_baseline="RF trained on the OTHER test day (Wed->Fri, Fri->Wed), threshold 0.5",
        data_files=reports,
        summary=summary,
        wednesday_attack_types=by_attack,
        results=[{k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()} for row in rows],
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/cic_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(rows).to_csv("results/cic_results.csv", index=False, lineterminator="\n")
    print(render_block(payload))
    print(update_readme(payload))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
