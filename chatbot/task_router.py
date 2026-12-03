"""Routes classified user intents to SQL execution or ML/Quality analytical modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
from sqlalchemy.engine import Engine

from chatbot.context_manager import ConversationContext
from chatbot.entity_extractor import SchemaEntityExtractor
from chatbot.intent_classifier import IntentClassifier, IntentPrediction
from database.query_executor import QueryExecutor
from database.schema_analyzer import SchemaSnapshot
from database.sql_generator import SchemaAwareSQLGenerator


@dataclass
class AssistantResponse:
    """Structured response produced by the DevAssist chatbot pipeline."""

    message: str
    intent_prediction: IntentPrediction
    sql: Optional[str] = None
    sql_params: dict[str, Any] = field(default_factory=dict)
    result_df: Optional[pd.DataFrame] = None
    execution_ms: Optional[float] = None
    warnings: list[str] = field(default_factory=list)
    suggested_chart: Optional[str] = None
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    target_section: Optional[str] = None  # Optional workspace tab shortcut


SQL_INTENTS = {"SELECT", "FILTER", "AGGREGATION", "GROUP_BY", "SORTING", "JOIN", "COUNT"}


class TaskRouter:
    """Executes the 9-step NLP-to-Action workflow."""

    def __init__(self, classifier: Optional[IntentClassifier] = None) -> None:
        self.classifier = classifier or IntentClassifier()
        self.extractor = SchemaEntityExtractor()
        self.sql_generator = SchemaAwareSQLGenerator()

    def handle_query(
        self,
        user_query: str,
        engine: Engine,
        schema: SchemaSnapshot,
        context: ConversationContext,
        read_only_mode: bool = True,
        history_log: Optional[list[dict[str, Any]]] = None,
    ) -> AssistantResponse:
        # 1-3: Preprocess & classify intent
        pred = self.classifier.predict(user_query)
        entities = self.extractor.extract(user_query, schema)

        # Deterministic structural overrides only when anti-join/multi-table/monthly detected
        resolved_intent = pred.intent
        if entities.anti_join and resolved_intent in SQL_INTENTS:
            resolved_intent = "JOIN"
        elif len(entities.tables) >= 2 and resolved_intent in {"SELECT", "FILTER"}:
            resolved_intent = "JOIN"
        elif entities.compare_months and resolved_intent in SQL_INTENTS:
            resolved_intent = "GROUP_BY"
        elif entities.group_by_time and resolved_intent in SQL_INTENTS:
            resolved_intent = "GROUP_BY"

        if not pred.is_supported or resolved_intent == "UNSUPPORTED":
            return self._unsupported_response(pred, schema)

        # Merge multi-turn conversation context
        resolved_intent, entities = context.merge_follow_up(resolved_intent, entities)

        # 4-8: Route SQL intents through SchemaAwareSQLGenerator -> QueryValidator -> QueryExecutor
        if resolved_intent in SQL_INTENTS:
            gen = self.sql_generator.generate(resolved_intent, entities, schema)
            if not gen.is_supported:
                return AssistantResponse(
                    message=gen.clarification,
                    intent_prediction=pred,
                )

            executor = QueryExecutor(engine=engine, schema=schema)
            exec_res = executor.execute(
                gen.sql,
                params=gen.params,
                read_only_mode=read_only_mode,
                source="Assistant",
                history_log=history_log,
            )
            if not exec_res.success:
                return AssistantResponse(
                    message=f"Could not execute query: {exec_res.error}",
                    intent_prediction=pred,
                    sql=gen.sql,
                    sql_params=gen.params,
                )

            context.update(
                query=user_query,
                intent=resolved_intent,
                entities=entities,
                sql=exec_res.sql,
                result_df=exec_res.data,
            )
            warnings = exec_res.validation.warnings if exec_res.validation else []
            summary = (
                f"{gen.explanation} Returned **{exec_res.row_count}** row(s) in **{exec_res.execution_ms} ms**."
            )
            if exec_res.truncated:
                summary += " (Output capped at configured row limit.)"

            return AssistantResponse(
                message=summary,
                intent_prediction=pred,
                sql=exec_res.sql,
                sql_params=gen.params,
                result_df=exec_res.data,
                execution_ms=exec_res.execution_ms,
                warnings=warnings,
                suggested_chart=gen.suggested_chart,
                x_col=gen.x_col,
                y_col=gen.y_col,
            )

        # Analytical & ML module routing
        target_table = entities.tables[0] if entities.tables else schema.table_names()[0]

        if resolved_intent == "DATA_QUALITY":
            from modules.data_quality import DataQualityAnalyzer

            analyzer = DataQualityAnalyzer(engine=engine, schema=schema)
            report = analyzer.analyze_table(target_table)
            context.update(user_query, resolved_intent, entities, result_df=report.column_stats)
            msg = (
                f"Data quality scan completed for **`{target_table}`**: "
                f"**{report.total_rows}** rows, **{report.total_columns}** columns, "
                f"**{report.missing_values_total}** missing cells, **{report.duplicate_rows}** duplicate rows, "
                f"and **{len(report.issues)}** flagged issue category(s). "
                "Open **Data Quality** in the sidebar to preview or apply safe cleaning."
            )
            return AssistantResponse(
                message=msg,
                intent_prediction=pred,
                result_df=report.column_stats,
                target_section="Data Quality",
            )

        if resolved_intent == "ANOMALY_DETECTION":
            from modules.anomaly_detection import AnomalyDetector

            # Prefer 'orders' if user didn't specify a table and orders exists
            if not entities.tables and "orders" in schema.table_names():
                target_table = "orders"
            detector = AnomalyDetector(engine=engine, schema=schema)
            res = detector.detect(target_table=target_table, algorithm="Isolation Forest", contamination=0.03)
            if not res.success:
                return AssistantResponse(message=res.error or "Anomaly detection failed.", intent_prediction=pred)

            context.update(user_query, resolved_intent, entities, result_df=res.flagged_records)
            msg = (
                f"Ran **Isolation Forest** on **`{target_table}`** using features `{', '.join(res.features_used)}`: "
                f"flagged **{res.anomaly_count}** unusual record(s) out of **{res.total_records}** "
                f"({res.anomaly_pct:.2f}%). These records warrant investigation — they are not automatically classified as fraud."
            )
            return AssistantResponse(
                message=msg,
                intent_prediction=pred,
                result_df=res.flagged_records.head(25),
                target_section="Anomaly Detection",
            )

        if resolved_intent == "PREDICTION":
            from modules.prediction import PredictiveAnalyticsEngine

            pred_engine = PredictiveAnalyticsEngine(engine=engine, schema=schema)
            run_res = pred_engine.train_and_evaluate(task="customer_churn")
            if not run_res.success:
                return AssistantResponse(
                    message=run_res.error or "Could not run churn prediction on the active schema.",
                    intent_prediction=pred,
                    target_section="Predictive Analytics",
                )

            context.update(user_query, resolved_intent, entities, result_df=run_res.predictions_df)
            msg = (
                f"Trained and compared {len(run_res.comparison_df)} churn models on held-out test split. "
                f"Best model: **{run_res.best_model_name}** "
                f"(Accuracy: **{run_res.best_metrics['accuracy']:.3f}**, "
                f"F1: **{run_res.best_metrics['f1']:.3f}**, "
                f"ROC-AUC: **{run_res.best_metrics['roc_auc']:.3f}**). "
                "Showing top high-risk customers below."
            )
            return AssistantResponse(
                message=msg,
                intent_prediction=pred,
                result_df=run_res.predictions_df.head(20),
                target_section="Predictive Analytics",
            )

        if resolved_intent == "REPORT_GENERATION":
            return AssistantResponse(
                message=(
                    "Your current query results and database diagnostics are ready for export. "
                    "Open the **Reports** section in the sidebar to download CSV, formatted Excel workbooks, or full analysis reports."
                ),
                intent_prediction=pred,
                result_df=context.last_result_df,
                target_section="Reports",
            )

        return self._unsupported_response(pred, schema)

    @staticmethod
    def _unsupported_response(pred: IntentPrediction, schema: SchemaSnapshot) -> AssistantResponse:
        tables_str = ", ".join(schema.table_names()[:6]) or "none"
        return AssistantResponse(
            message=(
                "I couldn't map that request reliably to a supported database operation "
                f"(top confidence: {pred.confidence:.0%}).\n\n"
                f"**Active tables:** `{tables_str}`\n\n"
                "**Try questions like:**\n"
                "- *Show all customers from Pune*\n"
                "- *Find the top 5 products by sales*\n"
                "- *Calculate the average total amount*\n"
                "- *Show monthly revenue*\n"
                "- *Find customers who have not purchased anything*\n"
                "- *Check data quality on customers*\n"
                "- *Detect anomalies in orders*\n"
                "- *Predict customer churn*"
            ),
            intent_prediction=pred,
        )
