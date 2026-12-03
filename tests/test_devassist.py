"""Comprehensive unit and integration test suite for DevAssist."""

from __future__ import annotations

import io
import sqlite3
import sys
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from chatbot.context_manager import ConversationContext
from chatbot.conversation import ConversationManager
from chatbot.intent_classifier import IntentClassifier
from config import DATASETS_DIR, SAMPLE_DB_PATH
from database.connection import DatabaseConnectionManager
from database.database_importer import (
    import_dataframes_to_sqlite,
    import_sql_backup_isolated,
    read_tabular_upload,
    sanitize_identifier,
    validate_upload_file,
)
from database.query_executor import QueryExecutor
from database.query_validator import QueryValidator
from database.schema_analyzer import SchemaAnalyzer
from datasets.generate_sample_data import generate_all_datasets
from modules.anomaly_detection import AnomalyDetector
from modules.data_quality import DataQualityAnalyzer
from modules.prediction import PredictiveAnalyticsEngine
from modules.sql_optimizer import SQLPerformanceAdvisor
from utils.export import export_csv_bytes, export_excel_bytes, generate_markdown_report


@pytest.fixture(scope="module")
def sample_db():
    generate_all_datasets(force=False)
    mgr = DatabaseConnectionManager()
    ok, msg = mgr.connect_sqlite(SAMPLE_DB_PATH, label="Test Sample DB", read_only=True)
    assert ok, msg
    schema = SchemaAnalyzer(mgr.engine, db_type="sqlite").inspect_schema()
    yield mgr, schema
    mgr.dispose()


def test_connection_read_only_and_no_password_leak(sample_db):
    mgr, _ = sample_db
    summary = mgr.get_connection_summary()
    assert summary["status"] == "Connected"
    assert summary["mode"] == "Read-Only"

    # Attempt write on read-only sqlite connection must fail gracefully via QueryExecutor
    executor = QueryExecutor(mgr.engine)
    res = executor.execute("DELETE FROM customers WHERE customer_id = 1", read_only_mode=True)
    assert not res.success
    assert "Blocked non-read-only operation" in (res.error or "")

    # Ensure MySQL failure never leaks password in message
    bad_mgr = DatabaseConnectionManager()
    ok, msg = bad_mgr.connect_mysql("127.0.0.1", 3399, "fake_db", "user", "SuperSecretPass99!")
    assert not ok
    assert "SuperSecretPass99!" not in msg


def test_csv_excel_and_isolated_sql_import(tmp_path: Path):
    assert sanitize_identifier("123 My-Sales File!.csv") == "t_123_my_sales_file"
    ok_ext, _ = validate_upload_file("bad.exe", 100, {".csv"})
    assert not ok_ext

    csv_bytes = b"id,name,amount\n1,Alpha,100\n2,Beta,200\n"
    tables = read_tabular_upload("Sales Data.csv", csv_bytes)
    assert "sales_data" in tables
    db_file = tmp_path / "uploads.db"
    res = import_dataframes_to_sqlite(tables, db_path=db_file)
    assert res["tables"][0]["rows"] == 2

    # Inferred FK test across two CSVs
    t_orders = pd.DataFrame({"order_id": [1, 2], "customer_id": [10, 20], "amount": [50, 75]})
    t_cust = pd.DataFrame({"customer_id": [10, 20], "name": ["A", "B"]})
    import_dataframes_to_sqlite({"orders": t_orders, "customers": t_cust}, db_path=db_file)

    mgr = DatabaseConnectionManager()
    ok, _ = mgr.connect_sqlite(db_file, read_only=True)
    assert ok
    snap = SchemaAnalyzer(mgr.engine, "sqlite").inspect_schema()
    assert snap.find_join_path("orders", "customers")
    mgr.dispose()

    # Isolated SQL backup blocks dangerous directives
    bad_sql = b"ATTACH DATABASE '/etc/passwd' AS pwn; CREATE TABLE t(a INT);"
    ok_bad, msg_bad, _ = import_sql_backup_isolated("evil.sql", bad_sql, target_db_path=tmp_path / "sb.db")
    assert not ok_bad
    assert "Blocked" in msg_bad

    good_sql = b"CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT); INSERT INTO items VALUES (1, 'ok');"
    ok_good, _, imp_tables = import_sql_backup_isolated("good.sql", good_sql, target_db_path=tmp_path / "sb.db")
    assert ok_good
    assert "items" in imp_tables


def test_query_validator_blocks_injection_and_mutations(sample_db):
    _, schema = sample_db
    validator = QueryValidator(schema=schema)

    assert not validator.validate("SELECT * FROM customers; DROP TABLE customers;").is_valid
    assert not validator.validate("DROP TABLE orders").is_valid
    assert not validator.validate("SELECT * FROM nonexistent_table").is_valid

    ok_res = validator.validate("SELECT * FROM customers")
    assert ok_res.is_valid
    assert any("SELECT *" in w for w in ok_res.warnings)


def test_nlp_assistant_end_to_end_queries(sample_db):
    mgr, schema = sample_db
    conv = ConversationManager()
    ctx = ConversationContext()
    hist: list = []

    queries_and_checks = [
        ("Show all customers from Pune", lambda r: r.result_df is not None and len(r.result_df) > 0),
        ("Find the top 5 products by sales", lambda r: r.result_df is not None and len(r.result_df) == 5),
        ("Count total orders", lambda r: r.result_df is not None and int(r.result_df.iloc[0, 0]) == 1650),
        ("Find customers who have not purchased anything", lambda r: r.result_df is not None and len(r.result_df) >= 25),
        ("Show monthly revenue", lambda r: r.result_df is not None and "month" in r.result_df.columns),
        ("Find products with low stock", lambda r: r.result_df is not None and (r.result_df["stock_quantity"] < 15).all()),
        ("Compare sales between two months", lambda r: r.result_df is not None and len(r.result_df) == 2),
    ]

    for q, check_fn in queries_and_checks:
        resp = conv.process_turn(q, mgr.engine, schema, ctx, read_only_mode=True, history_log=hist)
        assert resp.sql, f"Expected SQL for '{q}', got message: {resp.message}"
        assert check_fn(resp), f"Query '{q}' failed check. SQL={resp.sql}, df={resp.result_df}"

    # Honest clarification when asked for missing column ('salary')
    sal_resp = conv.process_turn("Calculate the average salary", mgr.engine, schema, ctx)
    assert sal_resp.sql is None
    assert "salary" in sal_resp.message.lower()

    # Unsupported gibberish check
    gib_resp = conv.process_turn("xyzzy blorp flibble", mgr.engine, schema, ctx)
    assert gib_resp.sql is None
    assert gib_resp.intent_prediction.intent == "UNSUPPORTED"


def test_data_quality_analyzer_and_safe_cleaning(tmp_path: Path):
    dirty_df = pd.read_csv(DATASETS_DIR / "dirty_crm_leads.csv")
    qa = DataQualityAnalyzer()
    report = qa.analyze_dataframe(dirty_df, table_name="dirty_crm_leads")

    assert report.total_rows == 8
    assert report.duplicate_rows == 1
    assert report.missing_values_total >= 2
    categories = {i["category"] for i in report.issues}
    assert "Duplicate Records" in categories
    assert "Invalid Email" in categories
    assert "Suspicious Numerical" in categories
    assert "Inconsistent Format" in categories

    preview = qa.preview_cleaning(dirty_df)
    assert preview.cleaned_rows == 7
    target_db = tmp_path / "cleaned.db"
    ok, _ = qa.save_cleaned_copy_to_workspace(preview.cleaned_df, "dirty_crm_leads_cleaned", db_path=target_db)
    assert ok
    conn = sqlite3.connect(target_db)
    cnt = conn.execute("SELECT COUNT(*) FROM dirty_crm_leads_cleaned").fetchone()[0]
    conn.close()
    assert cnt == 7


def test_anomaly_detection_algorithms(sample_db):
    mgr, schema = sample_db
    detector = AnomalyDetector(engine=mgr.engine, schema=schema)

    for algo in AnomalyDetector.SUPPORTED_ALGORITHMS:
        res = detector.detect("orders", algorithm=algo, contamination=0.03, save_model=True)
        assert res.success, res.error
        assert res.anomaly_count >= 1
        assert "investigation_reason" in res.flagged_records.columns
        assert res.model_path and Path(res.model_path).exists()


def test_predictive_analytics_churn_pipeline(sample_db):
    mgr, schema = sample_db
    engine_ml = PredictiveAnalyticsEngine(engine=mgr.engine, schema=schema)
    res = engine_ml.train_and_evaluate(task="customer_churn", test_size=0.25)

    assert res.success, res.error
    assert len(res.comparison_df) == 4
    assert 0.5 <= res.best_metrics["roc_auc"] <= 1.0
    assert res.test_size > 0 and res.train_size > 0
    assert "Test (Unseen)" in set(res.predictions_df["evaluation_split"])
    assert not res.feature_importance_df.empty
    assert res.model_path and Path(res.model_path).exists()


def test_sql_performance_advisor(sample_db):
    mgr, schema = sample_db
    advisor = SQLPerformanceAdvisor(engine=mgr.engine, schema=schema)
    rep = advisor.analyze("SELECT * FROM orders WHERE status = 'Completed'", benchmark=True)

    assert rep.success, rep.error
    assert not rep.explain_df.empty
    cats = {i["category"] for i in rep.issues}
    assert "Unnecessary SELECT *" in cats
    assert rep.optimized_sql is not None
    assert "SELECT *" not in rep.optimized_sql
    assert rep.original_ms is not None and rep.optimized_ms is not None


def test_exports_csv_excel_and_markdown():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    csv_b = export_csv_bytes(df)
    assert b"a,b" in csv_b

    xlsx_b = export_excel_bytes({"SheetA": df})
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_b))
    assert "SheetA" in wb.sheetnames

    md = generate_markdown_report(
        {"status": "Connected", "engine": "SQLITE", "database": "test.db", "mode": "Read-Only"},
        [{"table": "customers", "columns": 10, "rows": 450, "pks": "customer_id"}],
    )
    assert "DevAssist" in md
    assert "customers" in md

