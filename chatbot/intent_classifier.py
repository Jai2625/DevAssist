"""TF-IDF + Logistic Regression intent classifier for natural language database requests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from config import INTENT_METRICS_PATH, INTENT_MODEL_PATH
from utils.preprocessing import preprocess_nl_text

INTENT_LABELS = [
    "SELECT",
    "FILTER",
    "AGGREGATION",
    "GROUP_BY",
    "SORTING",
    "JOIN",
    "COUNT",
    "DATA_QUALITY",
    "ANOMALY_DETECTION",
    "PREDICTION",
    "REPORT_GENERATION",
]


@dataclass
class IntentPrediction:
    """Predicted intent label, calibrated confidence, and top alternatives."""

    intent: str
    confidence: float
    is_supported: bool
    top_candidates: list[tuple[str, float]]


class IntentClassifier:
    """Loads the trained Scikit-learn intent classification pipeline and scores user queries."""

    def __init__(
        self,
        model_path: Path = INTENT_MODEL_PATH,
        metrics_path: Path = INTENT_METRICS_PATH,
        confidence_threshold: float = 0.24,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.confidence_threshold = confidence_threshold
        self.pipeline = self._load_or_train()

    def _load_or_train(self) -> Any:
        if self.model_path.exists():
            return joblib.load(self.model_path)
        from models.train_intent_model import train_and_save_intent_model

        pipeline, _ = train_and_save_intent_model(
            model_path=self.model_path,
            metrics_path=self.metrics_path,
        )
        return pipeline

    def get_training_metrics(self) -> dict[str, Any]:
        if self.metrics_path.exists():
            return json.loads(self.metrics_path.read_text(encoding="utf-8"))
        return {}

    def predict(self, query: str) -> IntentPrediction:
        """Predict intent for a natural language query."""
        raw = (query or "").strip()
        if not raw:
            return IntentPrediction("UNSUPPORTED", 0.0, False, [])

        processed = preprocess_nl_text(raw)
        if not processed:
            return IntentPrediction("UNSUPPORTED", 0.0, False, [])

        probs = self.pipeline.predict_proba([processed])[0]
        classes = list(self.pipeline.classes_)
        ranked = sorted(zip(classes, probs.tolist()), key=lambda x: x[1], reverse=True)
        best_intent, best_conf = ranked[0]

        is_supported = best_conf >= self.confidence_threshold
        return IntentPrediction(
            intent=best_intent if is_supported else "UNSUPPORTED",
            confidence=round(float(best_conf), 4),
            is_supported=is_supported,
            top_candidates=[(lbl, round(float(score), 4)) for lbl, score in ranked[:3]],
        )

