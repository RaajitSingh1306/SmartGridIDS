"""
eval_ids.py : ONE seeded run -> results/ids_results.json + results/ids_results.csv
Rerun:  python eval_ids.py
All data here is SYNTHETIC (backend/data_gen.py). The real ICICCD-2025 CSV is not in this repo.
"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from backend.data_gen import generate_synthetic
from backend.detector import EnsembleDetector, FEATURES, RF_FEATURES, RF_TARGET

SEED = 42

def hard_variant(seed=SEED, n=3000, rate=0.05):
    """Overlapping attacks: attack means pulled to ~1.5 sd above normal means (low-and-slow flood)."""
    rng = np.random.default_rng(seed)
    na = int(n * rate); nn = n - na
    mk = lambda m, s, k: rng.normal(m, s, k)
    norm = pd.DataFrame({FEATURES[0]: mk(110, 30, nn), FEATURES[1]: mk(549, 150, nn),
                         FEATURES[2]: mk(23, 8, nn), FEATURES[3]: mk(33, 10, nn), "Anomaly": 0})
    att = pd.DataFrame({FEATURES[0]: mk(155, 30, na), FEATURES[1]: mk(775, 150, na),
                        FEATURES[2]: mk(35, 8, na), FEATURES[3]: mk(48, 10, na), "Anomaly": 1})
    return pd.concat([norm, att], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

def m(y, p):
    return dict(precision=round(precision_score(y, p, zero_division=0), 4),
                recall=round(recall_score(y, p, zero_division=0), 4),
                f1=round(f1_score(y, p, zero_division=0), 4),
                accuracy=round(accuracy_score(y, p), 4),
                tp=int(((y == 1) & (p == 1)).sum()), fp=int(((y == 0) & (p == 1)).sum()),
                fn=int(((y == 1) & (p == 0)).sum()), tn=int(((y == 0) & (p == 0)).sum()))

def run(df, name):
    tr, te = train_test_split(df, test_size=0.3, stratify=df.Anomaly, random_state=SEED)
    d = EnsembleDetector(); d.train(tr)                     # fit on train only
    X = te[FEATURES].values.astype(float); Xs = d.scaler.transform(X)
    Xr = te[RF_FEATURES].values.astype(float); y = te[RF_TARGET].values
    if_p = (d.if_model.predict(Xs) == -1).astype(int)
    rf_p = (np.abs(y - d.rf_model.predict(Xr)) > d.rf_threshold).astype(int)
    ens = (d.if_weight * if_p + d.rf_weight * rf_p >= 0.5).astype(int)
    lab = te.Anomaly.values.astype(int)
    rows = [dict(dataset=name, model=k, n_test=len(te), n_attacks=int(lab.sum()), **m(lab, v))
            for k, v in (("IF_alone", if_p), ("RF_alone", rf_p), ("ensemble", ens))]
    return rows, int((ens != if_p).sum()), d, te

rows = []; diffs = {}
easy, hard = generate_synthetic(seed=SEED), hard_variant()
for name, df in (("synthetic_easy", easy), ("synthetic_overlap", hard)):
    r, diff, d, te = run(df, name); rows += r; diffs[name] = diff

# latency (median / p95 ms) on the easy-variant model, 300 single records
recs = te[FEATURES].to_dict("records")[:300]
t_pred, t_shap = [], []
for rec in recs:
    t = time.perf_counter(); d.predict_one(rec); t_pred.append((time.perf_counter() - t) * 1e3)
xr = np.array([[rec[f] for f in RF_FEATURES] for rec in recs[:100]])
for i in range(100):
    t = time.perf_counter(); d.shap_explainer.shap_values(xr[i:i+1], check_additivity=False); t_shap.append((time.perf_counter() - t) * 1e3)
lat = dict(predict_one_ms_median=round(float(np.median(t_pred)), 2), predict_one_ms_p95=round(float(np.percentile(t_pred, 95)), 2),
           shap_ms_median=round(float(np.median(t_shap)), 2), shap_ms_p95=round(float(np.percentile(t_shap, 95)), 2))

out = dict(seed=SEED, data="SYNTHETIC (backend/data_gen.py, n=3000, 5% attacks); overlap variant = eval_ids.hard_variant",
           split="stratified 70/30, detector fit on train only",
           ensemble_rows_differing_from_IF_alone=diffs, latency=lat, results=rows)
Path("results").mkdir(exist_ok=True)
Path("results/ids_results.json").write_text(json.dumps(out, indent=2))
pd.DataFrame(rows).to_csv("results/ids_results.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(diffs); print(lat)

