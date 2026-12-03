"""Machine learning anomaly detection using Isolation Forest, Local Outlier Factor, and K-Means."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine

from config import ANOMALY_MODELS_DIR
from database.schema_analyzer import SchemaSnapshot


@dataclass
class AnomalyDetectionResult:
    """Complete output of an anomaly detection run."""

    success: bool
    table_name: str
    algorithm: str
    features_used: list[str] = field(default_factory=list)
    total_records: int = 0
    anomaly_count: int = 0
    anomaly_pct: float = 0.0
    scored_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    flagged_records: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_path: Optional[str] = None
    error: Optional[str] = None


class AnomalyDetector:
    """Extracts numerical features, fits unsupervised outlier models, explains flags, and persists artifacts."""

    SUPPORTED_ALGORITHMS = ["Isolation Forest", "Local Outlier Factor", "K-Means Distance"]

    def __init__(self, engine: Optional[Engine] = None, schema: Optional[SchemaSnapshot] = None) -> None:
        self.engine = engine
        self.schema = schema

    def _load_table(self, table_name: str) -> pd.DataFrame:
        if self.engine is None:
            raise ValueError("Database engine is not connected.")
        if self.schema and table_name not in self.schema.table_names():
            raise ValueError(f"Unknown table '{table_name}'.")
        quoted = f"`{table_name}`" if (self.schema and self.schema.db_type == "mysql") else f'"{table_name}"'
        with self.engine.connect() as conn:
            return pd.read_sql_query(text(f"SELECT * FROM {quoted}"), conn)

    def get_candidate_features(self, df: pd.DataFrame) -> list[str]:
        """Select meaningful numerical columns (excluding surrogate IDs and binary flags)."""
        candidates: list[str] = []
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            clow = str(col).lower()
            if clow == "id" or clow.endswith("_id") or clow in {"churned", "is_active"}:
                continue
            if df[col].nunique(dropna=True) > 2:
                candidates.append(str(col))
        return candidates

    def detect_from_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str = "dataset",
        algorithm: str = "Isolation Forest",
        features: Optional[list[str]] = None,
        contamination: float = 0.03,
        save_model: bool = True,
    ) -> AnomalyDetectionResult:
        if df.empty or len(df) < 10:
            return AnomalyDetectionResult(
                success=False,
                table_name=table_name,
                algorithm=algorithm,
                error=f"Table '{table_name}' requires at least 10 rows for anomaly detection (found {len(df)}).",
            )

        feat_cols = features or self.get_candidate_features(df)
        if not feat_cols:
            return AnomalyDetectionResult(
                success=False,
                table_name=table_name,
                algorithm=algorithm,
                error=f"No suitable continuous numerical columns found in '{table_name}'.",
            )

        # If analyzing orders and order_items exists via engine, enrich with order quantity/discount if helpful
        work_df = df.copy().reset_index(drop=True)
        X_raw = work_df[feat_cols].apply(pd.to_numeric, errors="coerce")

        prep = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        X_scaled = prep.fit_transform(X_raw)
        contamination = float(np.clip(contamination, 0.01, 0.25))

        if algorithm == "Isolation Forest":
            model = IsolationForest(
                n_estimators=150,
                contamination=contamination,
                random_state=42,
            )
            preds = model.fit_predict(X_scaled)
            # Invert decision_function so higher = more anomalous
            raw_scores = -model.decision_function(X_scaled)
        elif algorithm == "Local Outlier Factor":
            n_neighbors = min(20, max(5, len(work_df) // 10))
            model = LocalOutlierFactor(
                n_neighbors=n_neighbors,
                contamination=contamination,
                novelty=True,
            )
            model.fit(X_scaled)
            preds = model.predict(X_scaled)
            raw_scores = -model.decision_function(X_scaled)
        elif algorithm == "K-Means Distance":
            n_clusters = min(5, max(2, len(work_df) // 25))
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            model.fit(X_scaled)
            dists = np.min(model.transform(X_scaled), axis=1)
            threshold = np.percentile(dists, 100.0 * (1.0 - contamination))
            preds = np.where(dists >= threshold, -1, 1)
            raw_scores = dists
        else:
            return AnomalyDetectionResult(
                success=False,
                table_name=table_name,
                algorithm=algorithm,
                error=f"Unsupported anomaly detection algorithm: {algorithm}",
            )

        # Normalize score to [0, 1] for consistent UI comparison
        s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
        norm_scores = (raw_scores - s_min) / (s_max - s_min) if s_max > s_min else np.zeros_like(raw_scores)

        # Compute feature z-scores for interpretable explanations
        means = np.nanmean(X_raw.to_numpy(dtype=float), axis=0)
        stds = np.nanstd(X_raw.to_numpy(dtype=float), axis=0)
        stds = np.where(stds == 0, 1.0, stds)

        explanations: list[str] = []
        for row_idx in range(len(work_df)):
            if preds[row_idx] != -1:
                explanations.append("Within normal multivariate range")
                continue
            reasons = []
            for f_idx, fname in enumerate(feat_cols):
                val = X_raw.iloc[row_idx, f_idx]
                if pd.isna(val):
                    continue
                z = (float(val) - float(means[f_idx])) / float(stds[f_idx])
                if abs(z) >= 1.5:
                    reasons.append((abs(z), f"{fname}={val:,.2f} ({z:+.1f}σ vs mean {means[f_idx]:,.2f})"))
            reasons.sort(key=lambda x: x[0], reverse=True)
            if reasons:
                explanations.append("; ".join(r[1] for r in reasons[:3]))
            else:
                explanations.append("Unusual multivariate feature combination (distance outlier)")

        # 2D PCA coordinates for scatter visualization
        if X_scaled.shape[1] >= 2:
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X_scaled)
            work_df["pca_1"] = np.round(coords[:, 0], 4)
            work_df["pca_2"] = np.round(coords[:, 1], 4)
        else:
            work_df["pca_1"] = np.round(X_scaled[:, 0], 4)
            work_df["pca_2"] = 0.0

        work_df["anomaly_label"] = np.where(preds == -1, "Anomaly", "Normal")
        work_df["anomaly_score"] = np.round(norm_scores, 4)
        work_df["investigation_reason"] = explanations

        flagged = (
            work_df[work_df["anomaly_label"] == "Anomaly"]
            .sort_values("anomaly_score", ascending=False)
            .reset_index(drop=True)
        )

        saved_path: Optional[str] = None
        if save_model:
            safe_algo = algorithm.lower().replace(" ", "_").replace("-", "_")
            artifact_path = ANOMALY_MODELS_DIR / f"{table_name}_{safe_algo}.pkl"
            joblib.dump(
                {
                    "preprocessor": prep,
                    "model": model,
                    "features": feat_cols,
                    "algorithm": algorithm,
                    "table_name": table_name,
                },
                artifact_path,
            )
            saved_path = str(artifact_path)

        anom_count = int(len(flagged))
        return AnomalyDetectionResult(
            success=True,
            table_name=table_name,
            algorithm=algorithm,
            features_used=feat_cols,
            total_records=int(len(work_df)),
            anomaly_count=anom_count,
            anomaly_pct=round(anom_count * 100.0 / len(work_df), 2),
            scored_df=work_df,
            flagged_records=flagged,
            model_path=saved_path,
        )

    def detect(
        self,
        target_table: str,
        algorithm: str = "Isolation Forest",
        features: Optional[list[str]] = None,
        contamination: float = 0.03,
        save_model: bool = True,
    ) -> AnomalyDetectionResult:
        df = self._load_table(target_table)

        # Enrich 'orders' automatically with aggregated item quantity/discount if 'order_items' exists
        if (
            target_table == "orders"
            and features is None
            and self.schema is not None
            and "order_items" in self.schema.table_names()
            and "order_id" in df.columns
        ):
            items_df = self._load_table("order_items")
            if {"order_id", "quantity", "discount_pct"}.issubset(items_df.columns):
                agg = (
                    items_df.groupby("order_id", as_index=False)
                    .agg(total_quantity=("quantity", "sum"), max_discount_pct=("discount_pct", "max"))
                )
                df = df.merge(agg, on="order_id", how="left")
                df["total_quantity"] = df["total_quantity"].fillna(0)
                df["max_discount_pct"] = df["max_discount_pct"].fillna(0.0)

        return self.detect_from_dataframe(
            df=df,
            table_name=target_table,
            algorithm=algorithm,
            features=features,
            contamination=contamination,
            save_model=save_model,
        )

