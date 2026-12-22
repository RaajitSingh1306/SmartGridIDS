"""
EnsembleDetector — weighted Fisher tail-quantile fusion of Isolation Forest and IF-inlier RF Regressor.

  q_if  = empirical CDF of (-IF.score_samples) on training data  ∈ [0, 1)
  q_rf  = empirical CDF of |y - y_hat| from IF-inlier RF         ∈ [0, 1)
  score = 1 - (1 - q_if)^w_IF * (1 - q_rf)^w_RF
  anomaly if score >= fusion_threshold  ((1 - contamination) quantile of training scores)

Key design properties:
  - RF Regressor is fitted exclusively on Isolation Forest inliers (`IF.predict == 1`, purely
    unsupervised, zero labels used), preventing attack contamination from teaching the RF to
    predict flood-level packet rates.
  - Weighted Fisher tail fusion avoids both the degenerate 0.6*if_pred + 0.4*rf_pred >= 0.5
    step-function trap and linear rank dilution on multivariate attacks.
  - Exact TreeSHAP runs on `self.if_model` across all 4 `FEATURES`, directly attributing the
    unsupervised isolation anomaly path rather than the auxiliary 3-feature RF regressor.
  - 4-level severity anchored to training IF score quantiles (`offset_` / median / max) + OOB RF residual threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

FEATURES = [
    "Packet_Transmission_Rate_pps",
    "Data_Volume_KBps",
    "Requests_per_SM",
    "Network_Latency_ms",
]
RF_TARGET = "Packet_Transmission_Rate_pps"
RF_FEATURES = [f for f in FEATURES if f != RF_TARGET]


class EnsembleDetector:
    """Unsupervised IF + IF-inlier RF ensemble with Fisher tail-quantile fusion and TreeSHAP."""

    def __init__(
        self,
        if_n_estimators: int = 200,
        rf_n_estimators: int = 200,
        if_contamination: float = 0.05,
        threshold_percentile: float = 95.0,
        if_weight: float = 0.6,
    ):
        """Initialize ensemble hyperparameters and untrained model state."""
        self.if_n_estimators = if_n_estimators
        self.rf_n_estimators = rf_n_estimators
        self.if_contamination = if_contamination
        self.threshold_pct = threshold_percentile
        self.if_weight = if_weight
        self.rf_weight = 1.0 - if_weight

        self.scaler: Optional[RobustScaler] = None
        self.if_model: Optional[IsolationForest] = None
        self.rf_model: Optional[RandomForestRegressor] = None
        self.rf_threshold: Optional[float] = None
        self.fusion_threshold: Optional[float] = None
        self.if_ecdf_: Optional[np.ndarray] = None
        self.rf_ecdf_: Optional[np.ndarray] = None
        self.if_floor_: float = 0.4
        self.if_ceil_: float = 0.7
        self.shap_explainer = None
        self.train_metrics: dict = {}
        self.is_trained: bool = False

    # ── Training ──────────────────────────────────────────────────────────────

    def _fit(self, df: pd.DataFrame) -> None:
        """Fit scaler, Isolation Forest, IF-inlier RF regressor, fusion threshold, and TreeSHAP."""
        X_all = df[FEATURES].values.astype(float)
        X_rf = df[RF_FEATURES].values.astype(float)
        y = df[RF_TARGET].values.astype(float)

        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(X_all)

        # Isolation Forest — unsupervised, all 4 features
        self.if_model = IsolationForest(
            n_estimators=self.if_n_estimators,
            contamination=self.if_contamination,
            random_state=42,
        )
        self.if_model.fit(X_scaled)
        if_train_scores = -self.if_model.score_samples(X_scaled)
        self.if_ecdf_ = np.sort(if_train_scores)
        if_cutoff = -float(self.if_model.offset_)
        self.if_floor_ = float(np.median(if_train_scores))
        self.if_ceil_ = float(max(np.max(if_train_scores), if_cutoff + 0.10))

        # Random Forest Regressor — fitted strictly on IF-screened normal inliers (unsupervised)
        inliers = self.if_model.predict(X_scaled) == 1
        if int(inliers.sum()) < 20:
            inliers = np.ones(len(X_all), dtype=bool)
        self.rf_model = RandomForestRegressor(
            n_estimators=self.rf_n_estimators,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
            oob_score=True,
        )
        self.rf_model.fit(X_rf[inliers], y[inliers])
        residuals = np.abs(y - self.rf_model.predict(X_rf))
        residuals[inliers] = np.abs(y[inliers] - self.rf_model.oob_prediction_)
        self.rf_ecdf_ = np.sort(residuals)
        self.rf_threshold = float(np.percentile(residuals, self.threshold_pct))

        # Calibrate weighted Fisher tail-quantile score threshold at target alert rate
        fused_train_scores = self._fuse_arrays(if_train_scores, residuals)
        target_pct = (1.0 - self.if_contamination) * 100.0
        self.fusion_threshold = float(np.percentile(fused_train_scores, target_pct))

        # TreeSHAP directly on IsolationForest across all 4 FEATURES
        self.shap_explainer = shap.TreeExplainer(self.if_model)

        self.rf_model.n_jobs = 1  # lower per-record overhead at inference time
        self.is_trained = True

    def _fuse_arrays(self, if_anom: np.ndarray, residuals: np.ndarray) -> np.ndarray:
        """Combine negated IF scores and RF residuals via weighted Fisher tail-quantile fusion."""
        n_if = len(self.if_ecdf_) + 1.0
        n_rf = len(self.rf_ecdf_) + 1.0
        q_if = np.searchsorted(self.if_ecdf_, if_anom, side="right") / n_if
        q_rf = np.searchsorted(self.rf_ecdf_, residuals, side="right") / n_rf
        return 1.0 - ((1.0 - q_if) ** self.if_weight) * ((1.0 - q_rf) ** self.rf_weight)

    def score_arrays(self, X_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (fused_score, if_raw_score, rf_residual) for matrix X_all [N, 4]."""
        X_scaled = self.scaler.transform(X_all)
        X_rf = X_all[:, 1:]  # RF_FEATURES order matches FEATURES[1:]
        y = X_all[:, 0]      # RF_TARGET == FEATURES[0]
        if_scores = self.if_model.score_samples(X_scaled)
        residuals = np.abs(y - self.rf_model.predict(X_rf))
        fused = self._fuse_arrays(-if_scores, residuals)
        return fused, if_scores, residuals

    def train(self, df: pd.DataFrame) -> dict:
        """Fit on all rows. Reported metrics come from a separate fit on a stratified 70%, scored on the other 30%."""
        self._fit(df)
        self.train_metrics = {}
        if "Anomaly" in df.columns:
            train_df, test_df = train_test_split(df, test_size=0.3, stratify=df["Anomaly"], random_state=42)
            probe = EnsembleDetector(
                self.if_n_estimators,
                self.rf_n_estimators,
                self.if_contamination,
                self.threshold_pct,
                self.if_weight,
            )
            probe._fit(train_df)
            X_test = test_df[FEATURES].values.astype(float)
            fused, _, _ = probe.score_arrays(X_test)
            preds = (fused >= probe.fusion_threshold).astype(int)
            self.train_metrics = _metrics(test_df["Anomaly"].values.astype(int), preds)
        return self.train_metrics

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_one(self, record: dict) -> dict:
        """Score a single telemetry record and compute TreeSHAP attribution if flagged."""
        x_all = np.array([[record[f] for f in FEATURES]], dtype=float)
        x_rf = np.array([[record[f] for f in RF_FEATURES]], dtype=float)
        x_scaled = self.scaler.transform(x_all)

        if_score = float(self.if_model.score_samples(x_scaled)[0])
        if_pred = int(if_score < self.if_model.offset_)

        y_hat = float(self.rf_model.predict(x_rf)[0])
        residual = abs(float(record[RF_TARGET]) - y_hat)
        rf_pred = int(residual > self.rf_threshold)

        ens_score = float(self._fuse_arrays(np.array([-if_score]), np.array([residual]))[0])
        is_anomaly = ens_score >= self.fusion_threshold

        # TreeSHAP on IsolationForest (all 4 FEATURES); negative path-length contribution = stronger isolation
        top_feature, top_shap = None, None
        if is_anomaly:
            shap_vals = np.asarray(self.shap_explainer.shap_values(x_scaled, check_additivity=False))[0]
            # Prefer the feature pushing path length down most strongly (most negative); fallback to max |shap|
            neg_idx = int(np.argmin(shap_vals))
            top_idx = neg_idx if shap_vals[neg_idx] < 0 else int(np.argmax(np.abs(shap_vals)))
            top_feature, top_shap = FEATURES[top_idx], round(float(shap_vals[top_idx]), 4)

        return {
            "is_anomaly": bool(is_anomaly),
            "severity": self._severity(if_score, residual),
            "ensemble_score": round(ens_score, 4),
            "if_score": round(if_score, 4),
            "rf_residual": round(float(residual), 4),
            "rf_threshold": round(float(self.rf_threshold), 4),
            "if_pred": if_pred,
            "rf_pred": rf_pred,
            "top_feature": top_feature,
            "top_shap_value": top_shap,
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        """Vectorized batch scoring with TreeSHAP computed only for flagged anomalies."""
        if not records:
            return []
        X_all = np.array([[r[f] for f in FEATURES] for r in records], dtype=float)
        X_rf = np.array([[r[f] for f in RF_FEATURES] for r in records], dtype=float)
        X_scaled = self.scaler.transform(X_all)

        if_scores = self.if_model.score_samples(X_scaled)
        y_hats = self.rf_model.predict(X_rf)
        residuals = np.abs(X_all[:, 0] - y_hats)
        ens_scores = self._fuse_arrays(-if_scores, residuals)
        anom_mask = ens_scores >= self.fusion_threshold

        shap_map: dict[int, tuple[str, float]] = {}
        if np.any(anom_mask):
            anom_indices = np.flatnonzero(anom_mask)
            shap_batch = np.asarray(self.shap_explainer.shap_values(X_scaled[anom_indices], check_additivity=False))
            for row_pos, shap_vals in zip(anom_indices, shap_batch):
                neg_idx = int(np.argmin(shap_vals))
                top_idx = neg_idx if shap_vals[neg_idx] < 0 else int(np.argmax(np.abs(shap_vals)))
                shap_map[int(row_pos)] = (FEATURES[top_idx], round(float(shap_vals[top_idx]), 4))

        out = []
        for idx in range(len(records)):
            if_score = float(if_scores[idx])
            residual = float(residuals[idx])
            is_anom = bool(anom_mask[idx])
            top_feature, top_shap = shap_map.get(idx, (None, None))
            out.append({
                "is_anomaly": is_anom,
                "severity": self._severity(if_score, residual),
                "ensemble_score": round(float(ens_scores[idx]), 4),
                "if_score": round(if_score, 4),
                "rf_residual": round(residual, 4),
                "rf_threshold": round(float(self.rf_threshold), 4),
                "if_pred": int(if_score < self.if_model.offset_),
                "rf_pred": int(residual > self.rf_threshold),
                "top_feature": top_feature,
                "top_shap_value": top_shap,
            })
        return out

    # ── Severity ──────────────────────────────────────────────────────────────

    def _severity(self, if_score: float, residual: float) -> str:
        """Composite severity anchored to training IF score span and OOB RF residual threshold."""
        span = max(1e-6, self.if_ceil_ - self.if_floor_)
        norm_if = min(1.0, max(0.0, (-if_score - self.if_floor_) / span))
        norm_rf = min(1.0, residual / max(1e-6, self.rf_threshold * 4.0))
        composite = self.if_weight * norm_if + self.rf_weight * norm_rf
        if composite < 0.25:
            return "LOW"
        if composite < 0.50:
            return "MEDIUM"
        if composite < 0.75:
            return "HIGH"
        return "CRITICAL"

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Serialize this detector to disk via joblib."""
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_path)

    @classmethod
    def load(cls, path: str | Path) -> "EnsembleDetector":
        """Load a saved detector from disk, or return a fresh untrained instance."""
        model_path = Path(path)
        if model_path.exists():
            return joblib.load(model_path)
        return cls()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute rounded precision, recall, F1, and accuracy."""
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }
