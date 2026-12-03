"""Predictive analytics engine for customer churn and classification tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sqlalchemy import text
from sqlalchemy.engine import Engine
from xgboost import XGBClassifier

from config import PREDICTION_MODELS_DIR
from database.schema_analyzer import SchemaSnapshot


@dataclass
class PredictionRunResult:
    """Honest evaluation metrics, model comparisons, feature importances, and predictions."""

    success: bool
    task_name: str
    target_column: str
    best_model_name: str = ""
    best_metrics: dict[str, Any] = field(default_factory=dict)
    comparison_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    roc_curves: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    feature_importance_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    train_size: int = 0
    test_size: int = 0
    model_path: Optional[str] = None
    error: Optional[str] = None


class PredictiveAnalyticsEngine:
    """Trains, compares, and serves ML classification pipelines without data leakage."""

    def __init__(self, engine: Optional[Engine] = None, schema: Optional[SchemaSnapshot] = None) -> None:
        self.engine = engine
        self.schema = schema

    def _load_table(self, table_name: str) -> pd.DataFrame:
        if self.engine is None:
            raise ValueError("Database engine is not connected.")
        quoted = f"`{table_name}`" if (self.schema and self.schema.db_type == "mysql") else f'"{table_name}"'
        with self.engine.connect() as conn:
            return pd.read_sql_query(text(f"SELECT * FROM {quoted}"), conn)

    def build_churn_dataset(self) -> tuple[pd.DataFrame, str, list[str]]:
        """Assemble customer-level features + relational order aggregates while avoiding target leakage."""
        if not self.schema or "customers" not in self.schema.table_names():
            raise ValueError("Customer churn task requires a 'customers' table with a binary churn target column.")

        cust_df = self._load_table("customers")
        target_col = next((c for c in cust_df.columns if "churn" in c.lower()), None)
        if not target_col:
            raise ValueError("Could not find a churn target column (e.g., 'churned') in 'customers'.")

        # Clean whitespace/casing in categorical text fields consistently
        for col in cust_df.columns:
            if pd.api.types.is_object_dtype(cust_df[col]) and col.lower() in {"city", "segment"}:
                cust_df[col] = cust_df[col].astype(str).str.strip().str.title()

        # Enrich with aggregated order metrics if orders table exists
        if "orders" in self.schema.table_names() and "customer_id" in cust_df.columns:
            orders_df = self._load_table("orders")
            if {"customer_id", "total_amount"}.issubset(orders_df.columns):
                order_agg = (
                    orders_df.groupby("customer_id", as_index=False)
                    .agg(
                        total_orders=("order_id", "count"),
                        total_spend=("total_amount", "sum"),
                        avg_order_value=("total_amount", "mean"),
                    )
                )
                cust_df = cust_df.merge(order_agg, on="customer_id", how="left")
                cust_df["total_orders"] = cust_df["total_orders"].fillna(0)
                cust_df["total_spend"] = cust_df["total_spend"].fillna(0.0)
                cust_df["avg_order_value"] = cust_df["avg_order_value"].fillna(0.0)

        id_cols = [c for c in cust_df.columns if c.lower() in {"customer_id", "full_name", "email", "signup_date"}]
        return cust_df, target_col, id_cols

    def train_and_evaluate(
        self,
        task: str = "customer_churn",
        custom_df: Optional[pd.DataFrame] = None,
        target_col: Optional[str] = None,
        id_cols: Optional[list[str]] = None,
        test_size: float = 0.25,
    ) -> PredictionRunResult:
        try:
            if custom_df is not None and target_col:
                df = custom_df.copy()
                meta_cols = id_cols or []
            elif task == "customer_churn":
                df, target_col, meta_cols = self.build_churn_dataset()
            else:
                return PredictionRunResult(success=False, task_name=task, target_column="", error="Unsupported task.")
        except Exception as exc:
            return PredictionRunResult(success=False, task_name=task, target_column=target_col or "", error=str(exc))

        if target_col not in df.columns:
            return PredictionRunResult(
                success=False,
                task_name=task,
                target_column=target_col,
                error=f"Target column '{target_col}' not found.",
            )

        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        y_raw = df[target_col]
        if y_raw.nunique() != 2:
            return PredictionRunResult(
                success=False,
                task_name=task,
                target_column=target_col,
                error=f"Binary classification requires exactly 2 classes in '{target_col}' (found {y_raw.nunique()}).",
            )

        # Map binary target safely to 0/1
        classes_sorted = sorted(y_raw.unique().tolist())
        y = (y_raw == classes_sorted[1]).astype(int)

        drop_cols = set(meta_cols + [target_col])
        feature_cols = [c for c in df.columns if c not in drop_cols and not c.lower().endswith("_id")]
        # Drop high-cardinality text columns (>30 unique values) to avoid noisy OHE explosion
        usable_features: list[str] = []
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                usable_features.append(col)
            elif df[col].nunique(dropna=True) <= 30:
                usable_features.append(col)

        if not usable_features:
            return PredictionRunResult(
                success=False,
                task_name=task,
                target_column=target_col,
                error="No usable predictor features remained after excluding IDs and target.",
            )

        X = df[usable_features].copy()

        # STRICT LEAKAGE PREVENTION: Split before any imputation, scaling, or encoding
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X,
            y,
            df.index,
            test_size=test_size,
            random_state=42,
            stratify=y,
        )

        num_cols = [c for c in usable_features if pd.api.types.is_numeric_dtype(X[c])]
        cat_cols = [c for c in usable_features if c not in num_cols]

        transformers = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                    num_cols,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cat_cols,
                )
            )

        def _make_prep() -> ColumnTransformer:
            return ColumnTransformer(transformers=transformers, remainder="drop")

        pos_count = int((y_train == 1).sum())
        neg_count = int((y_train == 0).sum())
        scale_pos = float(neg_count / max(pos_count, 1))

        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, class_weight="balanced", random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=7, min_samples_leaf=4, class_weight="balanced", random_state=42
            ),
            "XGBoost": XGBClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos,
                eval_metric="logloss",
                random_state=42,
            ),
        }

        comparison_rows: list[dict[str, Any]] = []
        roc_curves: dict[str, dict[str, list[float]]] = {}
        trained_pipelines: dict[str, Pipeline] = {}
        conf_matrices: dict[str, list[list[int]]] = {}

        for name, estimator in candidates.items():
            pipe = Pipeline([("prep", _make_prep()), ("clf", estimator)])
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            auc = float(roc_auc_score(y_test, y_prob))
            fpr, tpr, _ = roc_curve(y_test, y_prob)

            comparison_rows.append(
                {
                    "model": name,
                    "accuracy": round(acc, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "roc_auc": round(auc, 4),
                }
            )
            roc_curves[name] = {
                "fpr": [round(float(x), 4) for x in fpr],
                "tpr": [round(float(x), 4) for x in tpr],
            }
            conf_matrices[name] = confusion_matrix(y_test, y_pred).tolist()
            trained_pipelines[name] = pipe

        comparison_df = pd.DataFrame(comparison_rows).sort_values(
            ["roc_auc", "f1"], ascending=False
        ).reset_index(drop=True)

        best_name = str(comparison_df.iloc[0]["model"])
        best_metrics = comparison_df.iloc[0].to_dict()
        best_pipe = trained_pipelines[best_name]

        # Extract feature importances cleanly from the fitted pipeline
        feat_imp_df = self._extract_feature_importance(best_pipe, num_cols, cat_cols)

        # Generate honest held-out test set predictions + full-table scoring with split label
        test_probs = best_pipe.predict_proba(X_test)[:, 1]
        test_preds = best_pipe.predict(X_test)
        all_probs = best_pipe.predict_proba(X)[:, 1]
        all_preds = best_pipe.predict(X)

        pred_out = df[meta_cols].copy() if meta_cols else pd.DataFrame(index=df.index)
        pred_out["actual_label"] = y.values
        pred_out["predicted_churn"] = all_preds
        pred_out["churn_probability"] = np.round(all_probs, 4)
        pred_out["risk_tier"] = pd.cut(
            pred_out["churn_probability"],
            bins=[-0.01, 0.35, 0.65, 1.01],
            labels=["Low", "Medium", "High"],
        ).astype(str)
        split_labels = pd.Series("Train", index=df.index)
        split_labels.loc[idx_test] = "Test (Unseen)"
        pred_out["evaluation_split"] = split_labels.values

        # Sort Test (Unseen) high-risk customers first for honest inspection
        pred_out = pred_out.sort_values(
            by=["evaluation_split", "churn_probability"],
            ascending=[True, False],
        ).reset_index(drop=True)

        # Save best model via Joblib
        model_path = PREDICTION_MODELS_DIR / f"{task}_best_model.pkl"
        joblib.dump(
            {
                "pipeline": best_pipe,
                "model_name": best_name,
                "features": usable_features,
                "target_col": target_col,
                "metrics": best_metrics,
            },
            model_path,
        )

        return PredictionRunResult(
            success=True,
            task_name=task,
            target_column=target_col,
            best_model_name=best_name,
            best_metrics=best_metrics,
            comparison_df=comparison_df,
            confusion_matrix=conf_matrices[best_name],
            roc_curves=roc_curves,
            feature_importance_df=feat_imp_df,
            predictions_df=pred_out,
            train_size=int(len(X_train)),
            test_size=int(len(X_test)),
            model_path=str(model_path),
        )

    @staticmethod
    def _extract_feature_importance(
        pipe: Pipeline,
        num_cols: list[str],
        cat_cols: list[str],
    ) -> pd.DataFrame:
        prep: ColumnTransformer = pipe.named_steps["prep"]
        clf = pipe.named_steps["clf"]

        feature_names: list[str] = list(num_cols)
        if cat_cols and "cat" in prep.named_transformers_:
            ohe: OneHotEncoder = prep.named_transformers_["cat"].named_steps["ohe"]
            feature_names.extend(ohe.get_feature_names_out(cat_cols).tolist())

        if hasattr(clf, "feature_importances_"):
            importances = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "coef_"):
            importances = np.abs(np.asarray(clf.coef_[0], dtype=float))
        else:
            importances = np.zeros(len(feature_names))

        if len(importances) != len(feature_names):
            feature_names = [f"feature_{i}" for i in range(len(importances))]

        total = float(np.sum(importances)) or 1.0
        imp_df = (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": np.round(importances / total, 4),
                }
            )
            .sort_values("importance", ascending=False)
            .head(15)
            .reset_index(drop=True)
        )
        return imp_df

