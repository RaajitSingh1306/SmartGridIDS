# CIC-IDS-2017 loader and cleaner (replaces the synthetic generator for evaluation).
# The CSVs are NOT in the repo (size). Download the 8 *.pcap_ISCX.csv files from Kaggle:
#   https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
# and put them in data/ . These CSVs have no timestamp column. Capture week per the dataset
# documentation (not derived from rows): 3-7 July 2017 (Mon benign, Wed DoS, Fri DDoS).
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_URL = "https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset"
FILES = {
    "monday": "Monday-WorkingHours.pcap_ISCX.csv",
    "wednesday": "Wednesday-workingHours.pcap_ISCX.csv",
    "friday_ddos": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
# constant in all three files (quality log, 2026-12-01)
ZERO_VAR = ["Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "CWE Flag Count",
            "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
            "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate"]
# "Fwd Header Length.1" is an exact copy; Destination Port is a shortcut (port 80 ~ the attack)
DROP_COLS = ["Fwd Header Length.1", "Destination Port"]
# -1 means "no TCP window seen" in these two columns; every other negative is invalid
SENTINEL = ("Init_Win_bytes_forward", "Init_Win_bytes_backward")


def read_raw(path):
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["Label"] = df["Label"].astype(str).str.strip()
    return df


def clean(df):
    # order: exact dedup -> drop rows whose features repeat under another label
    #        -> drop columns -> inf / invalid negatives become NaN (imputed later from TRAIN rows)
    rep = {"raw_rows": int(len(df))}
    d = df.drop_duplicates()
    rep["exact_dup_removed"] = int(len(df) - len(d))
    fc = [c for c in d.columns if c != "Label"]
    conflict = d.duplicated(subset=fc, keep=False)
    rep["label_conflict_rows_removed"] = int(conflict.sum())
    d = d[~conflict]
    d = d.drop(columns=[c for c in DROP_COLS + ZERO_VAR if c in d.columns]).reset_index(drop=True)
    rep["rows_after"] = int(len(d))
    rep["labels_after"] = {k: int(v) for k, v in d["Label"].value_counts().items()}
    feats = [c for c in d.columns if c != "Label"]
    X = d[feats].replace([np.inf, -np.inf], np.nan)
    neg = [c for c in feats if c not in SENTINEL]
    X[neg] = X[neg].mask(X[neg] < 0)
    bad = X.isna().any(axis=1)
    rep["rows_with_nan_after_invalidation_by_label"] = {
        k: int(v) for k, v in d.loc[bad, "Label"].value_counts().items()}
    rep["sentinel_min"] = {c: float(X[c].min()) for c in SENTINEL if c in X}
    X["Label"] = d["Label"].values
    return X, rep


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all(data_dir="data"):
    data, reps = {}, {}
    for key, name in FILES.items():
        p = Path(data_dir) / name
        if not p.exists():
            raise SystemExit("missing " + str(p) + "\nDownload CIC-IDS-2017 from " + KAGGLE_URL +
                             " into " + str(data_dir) + "/")
        X, rep = clean(read_raw(p))
        rep.update(file=name, bytes=p.stat().st_size, sha256=_sha256(p))
        data[key], reps[key] = X, rep
    return data, reps


def main(data_dir="data", out="results/data_report.json"):
    data, reps = load_all(data_dir)
    cols = {tuple(v.columns) for v in data.values()}
    report = dict(
        dataset="CIC-IDS-2017 (MachineLearningCVE-style CSVs, Kaggle copy)",
        source=KAGGLE_URL,
        date_range="no timestamp column in these CSVs; capture week 3-7 July 2017 per dataset "
                   "documentation (not derived from the rows)",
        feature_columns_identical=len(cols) == 1,
        n_features=len(next(iter(cols))) - 1,
        env=dict(python=sys.version.split()[0], platform=platform.platform(),
                 numpy=np.__version__, pandas=pd.__version__,
                 run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")),
        files=reps)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: {x: v[x] for x in ("raw_rows", "exact_dup_removed",
                                            "label_conflict_rows_removed", "rows_after", "labels_after",
                                            "rows_with_nan_after_invalidation_by_label", "sentinel_min")}
                      for k, v in reps.items()}, indent=2))
    print("feature_columns_identical:", report["feature_columns_identical"],
          "| n_features:", report["n_features"], "| wrote", out)


if __name__ == "__main__":
    main()
