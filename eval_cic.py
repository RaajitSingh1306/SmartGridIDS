# eval_cic.py : ONE seeded run on REAL data (CIC-IDS-2017) -> results/cic_results.json + .csv
# Rerun:  python eval_cic.py          (data/ must hold the 3 CSVs; see backend/cic_data.py for the source link)
# Protocol: fit Isolation Forest on Monday benign rows only (70%); alert threshold = 99th percentile of the
# other 30% of Monday scores; test on Wednesday (DoS) and Friday-Afternoon (DDoS), each with its own same-day
# benign rows. The CSVs carry no timestamps, so the split is by capture day, not by row time.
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
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    p, n = int((y == 1).sum()), int((y == 0).sum())
    tpr, fpr = tp / p, fp / n
    den = tpr * 0.05 + fpr * 0.95
    return dict(fpr=fpr, recall=tpr, precision=(tp / (tp + fp)) if tp + fp else float("nan"),
                precision_at_5pct_prevalence=(tpr * 0.05 / den) if den > 0 else float("nan"))


def rank_metrics(y, s):
    return dict(roc_auc=float(roc_auc_score(y, s)), pr_auc=float(average_precision_score(y, s)))


def prep(df, feats, med):
    return df[feats].fillna(med).to_numpy(dtype=float)


def run(data_dir="data"):
    data, reps = cic_data.load_all(data_dir)
    mon = data["monday"]
    feats = [c for c in mon.columns if c != "Label"]
    pps_j = feats.index("Flow Packets/s")
    rows, types = [], []
    for seed in SEEDS:
        t0 = time.time(); rng = np.random.default_rng(seed)
        perm = rng.permutation(len(mon)); k = int(0.7 * len(mon))
        fit_df, cal_df = mon.iloc[perm[:k]], mon.iloc[perm[k:]]
        med = fit_df[feats].median()
        Xfit, Xcal = prep(fit_df, feats, med), prep(cal_df, feats, med)
        if len(Xfit) > FIT_ROWS:
            Xfit = Xfit[rng.choice(len(Xfit), FIT_ROWS, replace=False)]
        ifm = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1).fit(Xfit)
        thr_if = float(np.quantile(-ifm.score_samples(Xcal), 1 - FPR))
        thr_auto = float(-ifm.offset_)                       # contamination="auto": offset_ = -0.5
        thr_pps = float(np.quantile(Xcal[:, pps_j], 1 - FPR))
        sup = {}
        for test, key in TESTS.items():
            tr = data[OTHER[test]]
            if len(tr) > SUP_ROWS:
                tr = tr.iloc[rng.choice(len(tr), SUP_ROWS, replace=False)]
            ytr = (tr["Label"] != "BENIGN").astype(int).to_numpy()
            sup[test] = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(prep(tr, feats, med), ytr)
        for test, key in TESTS.items():
            df = data[key]; lab = df["Label"].to_numpy(); y = (lab != "BENIGN").astype(int)
            X = prep(df, feats, med)
            s_if = -ifm.score_samples(X); s_pps = X[:, pps_j]; s_rf = sup[test].predict_proba(X)[:, 1]
            cases = (("IF_calibrated", s_if >= thr_if, s_if, thr_if), ("IF_auto", s_if > thr_auto, s_if, thr_auto),
                     ("pps_rule", s_pps > thr_pps, s_pps, thr_pps), ("RF_supervised_other_day", s_rf >= 0.5, s_rf, 0.5))
            for name, flag, score, thr in cases:
                rows.append(dict(seed=seed, test=test, model=name, n_test=len(y), n_attacks=int(y.sum()),
                                 n_benign=int((y == 0).sum()), threshold=thr,
                                 **flag_metrics(y, flag), **rank_metrics(y, score)))
                if test == "wednesday_DoS" and name != "RF_supervised_other_day":
                    for a in sorted(set(lab) - {"BENIGN"}):
                        m = lab == a
                        types.append(dict(seed=seed, model=name, attack=a, n=int(m.sum()), recall=float(flag[m].mean())))
        print("seed", seed, "done in", round(time.time() - t0), "s", flush=True)
    return rows, types, reps, feats


def summarise(rows, types):
    df = pd.DataFrame(rows); out = {}
    for test in TESTS:
        out[test] = {}
        for mo in MODELS:
            g = df[(df.test == test) & (df.model == mo)]
            out[test][mo] = {c: dict(mean=round(float(g[c].mean()), 4), sd=round(float(g[c].std(ddof=1)), 4)) for c in METRICS}
    td = pd.DataFrame(types); by = {}
    for (mo, a), g in td.groupby(["model", "attack"]):
        by.setdefault(a, {"n": int(g["n"].iloc[0])})[mo] = dict(mean=round(float(g["recall"].mean()), 4), sd=round(float(g["recall"].std(ddof=1)), 4))
    return out, by


def render_block(out):
    s, by = out["summary"], out["wednesday_attack_types"]
    cell = lambda c: "-" if c["mean"] != c["mean"] else f"{c['mean']:.3f} \u00b1 {c['sd']:.3f}"
    L = [START + " (generated by eval_cic.py from results/cic_results.json; do not edit by hand) -->",
         f"Mean \u00b1 sd over seeds {out['seeds'][0]}-{out['seeds'][-1]} (scikit-learn {out['env']['scikit_learn']}). "
         f"Alert threshold = 99th percentile of held-out Monday benign scores (target false-alarm rate {out['fpr_budget']:.0%}).",
         "", "| Test set | Model | FPR on same-day benign | Recall | Precision at 5% attack prevalence | ROC-AUC | PR-AUC |",
         "|---|---|---|---|---|---|---|"]
    for t in TESTS:
        for m in MODELS:
            c = s[t][m]
            L.append(f"| {t} | {m} | " + " | ".join(cell(c[k]) for k in METRICS) + " |")
    L += ["", "Wednesday recall by attack type (IF_calibrated / IF_auto / pps_rule):", "",
          "| Attack | n (after dedup) | IF_calibrated | IF_auto | pps_rule |", "|---|---|---|---|---|"]
    for a, v in sorted(by.items()):
        L.append(f"| {a} | {v['n']} | " + " | ".join(cell(v[m]) for m in ("IF_calibrated", "IF_auto", "pps_rule")) + " |")
    L.append(END)
    return "\n".join(L)


def update_readme(out, path="README.md"):
    p = Path(path)
    if not p.exists():
        return "README.md not found: table not written"
    raw = p.read_bytes(); eol = "\r\n" if b"\r\n" in raw else "\n"
    t = raw.decode("utf-8").replace("\r\n", "\n")
    if START not in t or END not in t:
        return "CIC-RESULTS markers not found in README.md: table not written"
    a = t.index(START); b = t.index(END) + len(END)
    with open(p, "w", encoding="utf-8", newline="") as h:
        h.write((t[:a] + render_block(out) + t[b:]).replace("\n", eol))
    return "README.md CIC results table updated"


def main(data_dir="data"):
    rows, types, reps, feats = run(data_dir)
    summ, by = summarise(rows, types)
    env = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
               pandas=pd.__version__, scikit_learn=sklearn.__version__, run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    out = dict(seeds=SEEDS, env=env, dataset="CIC-IDS-2017 (real captured traffic, enterprise testbed; NOT smart-grid traffic)",
               source=cic_data.KAGGLE_URL,
               data_date_range="no timestamp column in these CSVs; capture week 3-7 July 2017 per dataset documentation (not derived from rows)",
               protocol="fit IF on Monday benign (70%); threshold = 99th pct of other 30% of Monday scores; test Wed DoS and Fri DDoS with same-day benign",
               fpr_budget=FPR, n_features=len(feats), features=feats,
               supervised_baseline="RF trained on the OTHER test day (Wed->Fri, Fri->Wed), threshold 0.5",
               data_files=reps, summary=summ, wednesday_attack_types=by,
               results=[{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows])
    Path("results").mkdir(exist_ok=True)
    Path("results/cic_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(rows).to_csv("results/cic_results.csv", index=False, lineterminator="\n")
    print(render_block(out)); print(update_readme(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
