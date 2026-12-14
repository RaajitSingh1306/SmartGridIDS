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
from backend.detector import EnsembleDetector, FEATURES, RF_FEATURES, RF_TARGET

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
    na = int(n * rate); nn = n - na
    mk = lambda m, s, k: rng.normal(m, s, k)
    norm = pd.DataFrame({FEATURES[0]: mk(110, 30, nn), FEATURES[1]: mk(549, 150, nn),
                         FEATURES[2]: mk(23, 8, nn), FEATURES[3]: mk(33, 10, nn), "Anomaly": 0})
    att = pd.DataFrame({FEATURES[0]: mk(155, 30, na), FEATURES[1]: mk(775, 150, na),
                        FEATURES[2]: mk(35, 8, na), FEATURES[3]: mk(48, 10, na), "Anomaly": 1})
    return pd.concat([norm, att], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def flag_metrics(y, p):
    return dict(precision=round(precision_score(y, p, zero_division=0), 4),
                recall=round(recall_score(y, p, zero_division=0), 4),
                f1=round(f1_score(y, p, zero_division=0), 4),
                accuracy=round(accuracy_score(y, p), 4),
                tp=int(((y == 1) & (p == 1)).sum()), fp=int(((y == 0) & (p == 1)).sum()),
                fn=int(((y == 1) & (p == 0)).sum()), tn=int(((y == 0) & (p == 0)).sum()))


def rank_metrics(y, s):
    k = int(np.ceil(BUDGET * len(y)))
    top = np.argsort(-s, kind="stable")[:k]
    return dict(pr_auc=round(float(average_precision_score(y, s)), 4),
                recall_at_budget=round(float(y[top].sum() / y.sum()), 4))


def run_one(df, name, seed):
    tr, te = train_test_split(df, test_size=0.3, stratify=df.Anomaly, random_state=seed)
    d = EnsembleDetector(); d.train(tr)                        # fit on train only
    lab = te.Anomaly.values.astype(int); ytr = tr.Anomaly.values.astype(int)
    X = te[FEATURES].values.astype(float); Xs = d.scaler.transform(X)
    fused, if_raw, res = d.score_arrays(X)
    s_if = -if_raw
    if_p = (d.if_model.predict(Xs) == -1).astype(int)
    rf_p = (res > d.rf_threshold).astype(int)
    ens = (fused >= d.fusion_threshold).astype(int)
    thr_pps = np.percentile(tr[RF_TARGET].values, 95)          # univariate rule baseline
    s_pps = te[RF_TARGET].values.astype(float)
    sc = StandardScaler().fit(tr[FEATURES].values.astype(float))
    lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[FEATURES].values.astype(float)), ytr)
    s_lr = lr.predict_proba(sc.transform(X))[:, 1]
    rfc = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(tr[FEATURES].values.astype(float), ytr)
    s_rfc = rfc.predict_proba(X)[:, 1]
    cases = (("IF_alone", if_p, rank_metrics(lab, s_if)), ("ensemble", ens, rank_metrics(lab, fused)),
             ("RF_residual_alone", rf_p, rank_metrics(lab, res)),
             ("pps_95th_rule", (s_pps > thr_pps).astype(int), rank_metrics(lab, s_pps)),
             ("LogReg_supervised", (s_lr >= 0.5).astype(int), rank_metrics(lab, s_lr)),
             ("RF_classifier_supervised", (s_rfc >= 0.5).astype(int), rank_metrics(lab, s_rfc)))
    rows = [dict(seed=seed, dataset=name, model=k, n_test=len(te), n_attacks=int(lab.sum()),
                 **flag_metrics(lab, p), **rk) for k, p, rk in cases]
    return rows, int((ens != if_p).sum()), d, te, res


def summarise(rows):
    df = pd.DataFrame(rows)
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        for mo in MODELS:
            g = df[(df.dataset == ds) & (df.model == mo)]
            cell = {}
            for c in METRICS + ("fp",):
                v = g[c].astype(float)
                mean = None if v.isna().all() else round(float(v.mean()), 4)
                sd = None if v.isna().all() or len(v) < 2 else round(float(v.std(ddof=1)), 4)
                cell[c] = dict(mean=mean, sd=sd)
            out[ds][mo] = cell
    return out


def render_block(out):
    """Markdown results table from the saved JSON (also used by tests/test_smoke.py)."""
    s = out["summary"]; r0 = out["results"][0]
    cell = lambda c: "-" if c["mean"] is None else f"{c['mean']:.3f} ± {c['sd']:.3f}"
    lines = [START + " (generated by eval_ids.py from results/ids_results.json; do not edit by hand) -->",
             f"Mean ± sd over seeds {out['seeds'][0]}-{out['seeds'][-1]} "
             f"(scikit-learn {out['env']['scikit_learn']}). Test set per seed: {r0['n_test']} rows, {r0['n_attacks']} attacks.",
             "", "| Dataset | Model | Precision | Recall | F1 | PR-AUC | Recall @ 5% alert budget |",
             "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for mo in MODELS:
            c = s[ds][mo]
            lines.append(f"| {DESC[ds]} | {mo} | " + " | ".join(cell(c[k]) for k in METRICS) + " |")
    lines.append(END)
    return "\n".join(lines)


def update_readme(out, path="README.md"):
    p = Path(path)
    if not p.exists():
        return "README.md not found: table not written"
    t = p.read_text(encoding="utf-8")                           # universal newlines
    raw = p.read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    if START not in t or END not in t:
        return "RESULTS markers not found in README.md: table not written"
    a = t.index(START); b = t.index(END) + len(END)
    new = t[:a] + render_block(out) + t[b:]
    with open(p, "w", encoding="utf-8", newline="") as h:
        h.write(new.replace("\n", eol))
    return "README.md results table updated"


def main():
    rows, diffs, rf_res = [], {n: 0 for n in DATASETS}, {"normal": [], "attack": [], "thr": []}
    train_reported = {}
    for seed in SEEDS:
        easy, hard = generate_synthetic(seed=seed), hard_variant(seed)
        for name, df in (("synthetic_easy", easy), ("synthetic_overlap", hard)):
            r, diff, d, te, res = run_one(df, name, seed)
            rows += r; diffs[name] += diff
            if seed == SEEDS[0]:
                train_reported[name] = d.train_metrics           # what POST /train reports (30% held-out split)
            if name == "synthetic_easy":
                lab = te.Anomaly.values
                rf_res["normal"].append(res[lab == 0].mean()); rf_res["attack"].append(res[lab == 1].mean())
                rf_res["thr"].append(d.rf_threshold)
                if seed == SEEDS[0]:
                    easy0, lat_d, lat_te = easy, d, te            # diagnostics + latency use the first seed
        print("seed", seed, "done", flush=True)

    # latency (ms): warm-up, then normal and attack records interleaved so drift hits both equally
    norm_recs = lat_te[lat_te.Anomaly == 0][FEATURES].to_dict("records")
    att_recs = lat_te[lat_te.Anomaly == 1][FEATURES].to_dict("records")
    for rec in norm_recs[:30]:
        lat_d.predict_one(rec)
    t_norm, t_att = [], []
    for _ in range(3):
        for rn, ra in zip(norm_recs, att_recs):
            t = time.perf_counter(); lat_d.predict_one(rn); t_norm.append((time.perf_counter() - t) * 1e3)
            t = time.perf_counter(); lat_d.predict_one(ra); t_att.append((time.perf_counter() - t) * 1e3)
    xs = lat_d.scaler.transform(lat_te[FEATURES].values.astype(float)[:100])
    t_shap = []
    for i in range(100):
        t = time.perf_counter(); lat_d.shap_explainer.shap_values(xs[i:i+1], check_additivity=False); t_shap.append((time.perf_counter() - t) * 1e3)
    q = lambda a, p: round(float(np.percentile(a, p)), 2)
    lat = dict(predict_one_normal_ms_median=q(t_norm, 50), predict_one_normal_ms_p95=q(t_norm, 95),
               predict_one_attack_ms_median=q(t_att, 50), predict_one_attack_ms_p95=q(t_att, 95),
               shap_ms_median=q(t_shap, 50), shap_ms_p95=q(t_shap, 95), n_per_group=len(t_norm))

    # ---- checks that back README claims (first seed) ------------------------------------
    Xe = easy0[FEATURES].values.astype(float)
    sc_pred = {}
    for nm, sc in (("robust", RobustScaler()), ("standard", StandardScaler()), ("none", None)):
        Z = Xe if sc is None else sc.fit_transform(Xe)
        sc_pred[nm] = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(Z).predict(Z)
    scaler_check = dict(rows=len(Xe), seed=SEEDS[0],
                        robust_vs_standard_agree=float((sc_pred["robust"] == sc_pred["standard"]).mean()),
                        robust_vs_none_agree=float((sc_pred["robust"] == sc_pred["none"]).mean()))
    PAPER = {"Packet_Transmission_Rate_pps": (110.30, 44.93), "Data_Volume_KBps": (548.93, 228.36),
             "Requests_per_SM": (22.97, 13.64), "Network_Latency_ms": (33.33, 16.23)}   # paper summary statistics, whole dataset
    generator_vs_paper = {f: dict(paper_mean=PAPER[f][0], paper_std=PAPER[f][1],
                                  synth_mean=round(float(easy0[f].mean()), 2), synth_std=round(float(easy0[f].std()), 2))
                          for f in FEATURES}
    rf_residual_mean_test = dict(normal=round(float(np.mean(rf_res["normal"])), 2),
                                 attack=round(float(np.mean(rf_res["attack"])), 2),
                                 rf_threshold=round(float(np.mean(rf_res["thr"])), 2), mean_over_seeds=len(SEEDS))
    env = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
               scikit_learn=sklearn.__version__, shap=shap.__version__,
               run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    rows_json = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
    out = dict(seeds=SEEDS, env=env,
               data="SYNTHETIC (backend/data_gen.py, n=3000, 5% attacks); overlap variant = eval_ids.hard_variant",
               data_date_range="n/a (synthetic rows have no timestamps)",
               split="per seed: stratified 70/30, every model fit on the train part only",
               alert_budget_fraction=BUDGET,
               ensemble_rows_differing_from_IF_alone_total_over_seeds=diffs,
               train_reported_metrics=train_reported, scaler_check=scaler_check,
               generator_vs_paper=generator_vs_paper, rf_residual_mean_test=rf_residual_mean_test,
               latency_model="synthetic_easy, first seed", latency=lat,
               summary=summarise(rows), results=rows_json)
    Path("results").mkdir(exist_ok=True)
    Path("results/ids_results.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    pd.DataFrame(rows).to_csv("results/ids_results.csv", index=False, lineterminator="\n")
    print(render_block(out)); print(diffs); print(lat); print(update_readme(out))


def check_sync() -> int:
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
