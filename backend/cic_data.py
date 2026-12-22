"""CIC-IDS-2017 loader and cleaner (replaces the synthetic generator for evaluation).

The CSVs are NOT in the repo (size). Download the 8 *.pcap_ISCX.csv files from Kaggle:
  https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
and put them in data/. These CSVs have no timestamp column. Capture week per the dataset
documentation (not derived from rows): 3-7 July 2017 (Mon benign, Wed DoS, Fri DDoS).
"""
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
    """Read a raw CIC-IDS-2017 CSV and strip whitespace from column names and labels."""
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["Label"] = df["Label"].astype(str).str.strip()
    return df


def clean(df):
    """Deduplicate, drop conflicting/constant columns, and mask inf/invalid negatives to NaN."""
    # order: exact dedup -> drop rows whose features repeat under another label
    #        -> drop columns -> inf / invalid negatives become NaN (imputed later from TRAIN rows)
    report = {"raw_rows": int(len(df))}
    deduped = df.drop_duplicates()
    report["exact_dup_removed"] = int(len(df) - len(deduped))
    feature_cols = [c for c in deduped.columns if c != "Label"]
    conflict_mask = deduped.duplicated(subset=feature_cols, keep=False)
    report["label_conflict_rows_removed"] = int(conflict_mask.sum())
    cleaned = deduped[~conflict_mask]
    cleaned = cleaned.drop(columns=[c for c in DROP_COLS + ZERO_VAR if c in cleaned.columns]).reset_index(drop=True)
    report["rows_after"] = int(len(cleaned))
    report["labels_after"] = {k: int(v) for k, v in cleaned["Label"].value_counts().items()}
    feature_cols = [c for c in cleaned.columns if c != "Label"]
    X = cleaned[feature_cols].replace([np.inf, -np.inf], np.nan)
    non_sentinel_cols = [c for c in feature_cols if c not in SENTINEL]
    X[non_sentinel_cols] = X[non_sentinel_cols].mask(X[non_sentinel_cols] < 0)
    has_nan = X.isna().any(axis=1)
    report["rows_with_nan_after_invalidation_by_label"] = {
        k: int(v) for k, v in cleaned.loc[has_nan, "Label"].value_counts().items()
    }
    report["sentinel_min"] = {c: float(X[c].min()) for c in SENTINEL if c in X}
    X["Label"] = cleaned["Label"].values
    return X, report


def _sha256(file_path):
    """Compute the SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_all(data_dir="data"):
    """Load, clean, and checksum the Monday, Wednesday, and Friday CIC-IDS-2017 CSVs."""
    data, reports = {}, {}
    for key, name in FILES.items():
        file_path = Path(data_dir) / name
        if not file_path.exists():
            raise SystemExit(
                "missing " + str(file_path) + "\nDownload CIC-IDS-2017 from " + KAGGLE_URL
                + " into " + str(data_dir) + "/"
            )
        X, report = clean(read_raw(file_path))
        report.update(file=name, bytes=file_path.stat().st_size, sha256=_sha256(file_path))
        data[key], reports[key] = X, report
    return data, reports


def main(data_dir="data", out="results/data_report.json"):
    """Generate the CIC-IDS-2017 data quality report JSON."""
    data, reports = load_all(data_dir)
    col_sets = {tuple(df.columns) for df in data.values()}
    report = dict(
        dataset="CIC-IDS-2017 (MachineLearningCVE-style CSVs, Kaggle copy)",
        source=KAGGLE_URL,
        date_range="no timestamp column in these CSVs; capture week 3-7 July 2017 per dataset "
                   "documentation (not derived from the rows)",
        feature_columns_identical=len(col_sets) == 1,
        n_features=len(next(iter(col_sets))) - 1,
        env=dict(python=sys.version.split()[0], platform=platform.platform(),
                 numpy=np.__version__, pandas=pd.__version__,
                 run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")),
        files=reports,
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        k: {
            x: v[x] for x in (
                "raw_rows", "exact_dup_removed", "label_conflict_rows_removed",
                "rows_after", "labels_after", "rows_with_nan_after_invalidation_by_label",
                "sentinel_min",
            )
        }
        for k, v in reports.items()
    }, indent=2))
    print("feature_columns_identical:", report["feature_columns_identical"],
          "| n_features:", report["n_features"], "| wrote", out)


if __name__ == "__main__":
    main()
