"""
eval_ids.py : ONE seeded run -> results/ids_results.json + results/ids_results.csv
Rerun:  python eval_ids.py
All data here is SYNTHETIC (backend/data_gen.py). The real ICICCD-2025 CSV is not in this repo.
"""
import json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import sklearn, shap
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler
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
in_sample = {}
for name, df in (("synthetic_easy", easy), ("synthetic_overlap", hard)):
    r, diff, d, te = run(df, name); rows += r; diffs[name] = diff
    in_sample[name] = d.train_metrics          # what POST /train and GET /metrics report (30% held-out split of the training rows)
    if name == "synthetic_easy":
        lat_d, lat_te = d, te                  # latency below is measured on the easy-variant model

# latency (median / p95 ms) on the easy-variant model, 300 single records
recs = lat_te[FEATURES].to_dict("records")[:300]
t_pred, t_shap = [], []
for rec in recs:
    t = time.perf_counter(); lat_d.predict_one(rec); t_pred.append((time.perf_counter() - t) * 1e3)
xr = np.array([[rec[f] for f in RF_FEATURES] for rec in recs[:100]])
for i in range(100):
    t = time.perf_counter(); lat_d.shap_explainer.shap_values(xr[i:i+1], check_additivity=False); t_shap.append((time.perf_counter() - t) * 1e3)
t_att = []
for rec in lat_te[lat_te.Anomaly == 1][FEATURES].to_dict("records"):   # alerts: SHAP is computed
    t = time.perf_counter(); lat_d.predict_one(rec); t_att.append((time.perf_counter() - t) * 1e3)
lat = dict(predict_one_attack_ms_median=round(float(np.median(t_att)), 2), predict_one_attack_ms_p95=round(float(np.percentile(t_att, 95)), 2),
           predict_one_ms_median=round(float(np.median(t_pred)), 2), predict_one_ms_p95=round(float(np.percentile(t_pred, 95)), 2),
           shap_ms_median=round(float(np.median(t_shap)), 2), shap_ms_p95=round(float(np.percentile(t_shap, 95)), 2))

# ---- checks that back README claims --------------------------------------------------
Xe = easy[FEATURES].values.astype(float)
sc_pred = {}
for nm, sc in (("robust", RobustScaler()), ("standard", StandardScaler()), ("none", None)):
    Z = Xe if sc is None else sc.fit_transform(Xe)
    sc_pred[nm] = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(Z).predict(Z)
scaler_check = dict(rows=len(Xe),
                    robust_vs_standard_agree=float((sc_pred["robust"] == sc_pred["standard"]).mean()),
                    robust_vs_none_agree=float((sc_pred["robust"] == sc_pred["none"]).mean()))
PAPER = {"Packet_Transmission_Rate_pps": (110.30, 44.93), "Data_Volume_KBps": (548.93, 228.36),
         "Requests_per_SM": (22.97, 13.64), "Network_Latency_ms": (33.33, 16.23)}   # paper PDF p.7, whole dataset
generator_vs_paper = {f: dict(paper_mean=PAPER[f][0], paper_std=PAPER[f][1],
                              synth_mean=round(float(easy[f].mean()), 2), synth_std=round(float(easy[f].std()), 2))
                      for f in FEATURES}
res_te = np.abs(lat_te[RF_TARGET].values - lat_d.rf_model.predict(lat_te[RF_FEATURES].values))
rf_residual_mean_test = dict(normal=round(float(res_te[lat_te.Anomaly.values == 0].mean()), 2),
                             attack=round(float(res_te[lat_te.Anomaly.values == 1].mean()), 2),
                             rf_threshold=round(float(lat_d.rf_threshold), 2))
env = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
           scikit_learn=sklearn.__version__, shap=shap.__version__,
           run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))

out = dict(seed=SEED, env=env,
           data="SYNTHETIC (backend/data_gen.py, n=3000, 5% attacks); overlap variant = eval_ids.hard_variant",
           data_date_range="n/a (synthetic rows have no timestamps)",
           split="stratified 70/30, detector fit on train only",
           ensemble_rows_differing_from_IF_alone=diffs,
           train_reported_metrics=in_sample, scaler_check=scaler_check,
           generator_vs_paper=generator_vs_paper, rf_residual_mean_test=rf_residual_mean_test,
           latency_model="synthetic_easy", latency=lat, results=rows)
Path("results").mkdir(exist_ok=True)
Path("results/ids_results.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
pd.DataFrame(rows).to_csv("results/ids_results.csv", index=False, lineterminator="\n")
print(pd.DataFrame(rows).to_string(index=False)); print(diffs); print(lat)

