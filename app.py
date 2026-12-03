"""DevAssist – AI-Powered Database Management Assistant (Streamlit Workspace)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from chatbot.context_manager import ConversationContext
from chatbot.conversation import ConversationManager
from chatbot.intent_classifier import IntentClassifier
from config import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_SQL_EXTENSIONS,
    DATASETS_DIR,
    MYSQL_ENV_CONFIG,
    NAV_SECTIONS,
    SAMPLE_DB_PATH,
    SANDBOX_SQL_IMPORT_DB_PATH,
    WORKSPACE_DB_PATH,
)
from database.connection import DatabaseConnectionManager
from database.database_importer import (
    import_dataframes_to_sqlite,
    import_sql_backup_isolated,
    profile_dataframe,
    read_tabular_upload,
)
from database.query_executor import QueryExecutor
from database.schema_analyzer import SchemaAnalyzer, SchemaSnapshot
from datasets.generate_sample_data import generate_all_datasets
from modules.anomaly_detection import AnomalyDetector
from modules.data_quality import DataQualityAnalyzer
from modules.prediction import PredictiveAnalyticsEngine
from modules.sql_optimizer import SQLPerformanceAdvisor
from utils.export import (
    export_csv_bytes,
    export_excel_bytes,
    generate_markdown_report,
    save_report_to_disk,
)
from utils.ui_theme import apply_workspace_theme, render_section_header
from utils.visualizations import (
    build_auto_chart,
    plot_anomaly_scatter,
    plot_anomaly_score_hist,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_quality_missing_chart,
    plot_roc_comparison,
)

st.set_page_config(
    page_title="DevAssist – Database & AIML Workspace",
    page_icon="🗄️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "dark"
    if "read_only_mode" not in st.session_state:
        st.session_state["read_only_mode"] = True
    if "db_manager" not in st.session_state:
        mgr = DatabaseConnectionManager()
        if not SAMPLE_DB_PATH.exists():
            generate_all_datasets(force=False)
        mgr.connect_sqlite(SAMPLE_DB_PATH, label="Sample Retail DB (SQLite)", read_only=True)
        st.session_state["db_manager"] = mgr
    if "schema_snapshot" not in st.session_state:
        st.session_state["schema_snapshot"] = None
    if "query_history" not in st.session_state:
        st.session_state["query_history"] = []
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "chat_context" not in st.session_state:
        st.session_state["chat_context"] = ConversationContext()
    if "intent_classifier" not in st.session_state:
        st.session_state["intent_classifier"] = IntentClassifier()
    if "conversation_mgr" not in st.session_state:
        st.session_state["conversation_mgr"] = ConversationManager()
    if "latest_quality_report" not in st.session_state:
        st.session_state["latest_quality_report"] = None
    if "latest_anomaly_result" not in st.session_state:
        st.session_state["latest_anomaly_result"] = None
    if "latest_prediction_result" not in st.session_state:
        st.session_state["latest_prediction_result"] = None
    if "latest_cleaning_preview" not in st.session_state:
        st.session_state["latest_cleaning_preview"] = None
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Dashboard"


def _refresh_schema() -> SchemaSnapshot | None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    if not mgr.is_connected() or mgr.engine is None or mgr.profile is None:
        st.session_state["schema_snapshot"] = None
        return None
    analyzer = SchemaAnalyzer(mgr.engine, db_type=mgr.profile.db_type)
    snap = analyzer.inspect_schema()
    st.session_state["schema_snapshot"] = snap
    return snap


def _get_schema() -> SchemaSnapshot | None:
    if st.session_state["schema_snapshot"] is None:
        return _refresh_schema()
    return st.session_state["schema_snapshot"]


def _render_sidebar() -> str:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    conn_info = mgr.get_connection_summary()

    with st.sidebar:
        st.markdown("### DevAssist")
        st.caption("Database & AIML Management Workspace")

        st.markdown(
            f'<div class="da-badge da-badge-teal" style="margin-bottom:0.65rem;">'
            f'{conn_info["status"]} · {conn_info["engine"]} · {conn_info["mode"]}'
            f"</div>",
            unsafe_allow_html=True,
        )

        section = st.radio(
            "Workspace",
            NAV_SECTIONS,
            index=NAV_SECTIONS.index(st.session_state["nav_section"]),
            label_visibility="collapsed",
        )
        st.session_state["nav_section"] = section

        st.divider()
        with st.expander("Database Connection & Upload", expanded=False):
            src_tab = st.tabs(["Sample", "CSV/Excel", "MySQL", "SQL Dump"])

            with src_tab[0]:
                if st.button("Load Sample Retail DB", use_container_width=True):
                    if not SAMPLE_DB_PATH.exists():
                        generate_all_datasets(force=True)
                    ok, msg = mgr.connect_sqlite(
                        SAMPLE_DB_PATH,
                        label="Sample Retail DB (SQLite)",
                        read_only=st.session_state["read_only_mode"],
                    )
                    if ok:
                        _refresh_schema()
                        st.session_state["chat_context"] = ConversationContext()
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

                if (DATASETS_DIR / "dirty_crm_leads.csv").exists():
                    if st.button("Load Dirty CRM Sample CSV", use_container_width=True):
                        df = pd.read_csv(DATASETS_DIR / "dirty_crm_leads.csv")
                        import_dataframes_to_sqlite({"dirty_crm_leads": df}, db_path=WORKSPACE_DB_PATH)
                        ok, msg = mgr.connect_sqlite(
                            WORKSPACE_DB_PATH,
                            label="Workspace Uploads (SQLite)",
                            read_only=st.session_state["read_only_mode"],
                        )
                        if ok:
                            _refresh_schema()
                            st.success("Loaded dirty_crm_leads into workspace SQLite DB.")
                            st.rerun()

            with src_tab[1]:
                uploads = st.file_uploader(
                    "Upload CSV or Excel files",
                    type=["csv", "xlsx", "xls"],
                    accept_multiple_files=True,
                )
                if uploads:
                    parsed_tables: dict[str, pd.DataFrame] = {}
                    for up in uploads:
                        try:
                            tdict = read_tabular_upload(up.name, up.getvalue())
                            for tname, tdf in tdict.items():
                                custom_name = st.text_input(
                                    f"Table name for {up.name} ({tname})",
                                    value=tname,
                                    key=f"tname_{up.name}_{tname}",
                                )
                                parsed_tables[custom_name] = tdf
                                st.caption(f"{len(tdf)} rows × {len(tdf.columns)} cols | Missing cells: {int(tdf.isna().sum().sum())}")
                                with st.popover(f"Schema Profile: {custom_name}"):
                                    st.dataframe(profile_dataframe(tdf), use_container_width=True, hide_index=True)
                        except Exception as exc:
                            st.error(f"{up.name}: {exc}")

                    if parsed_tables and st.button("Import & Connect Workspace DB", type="primary", use_container_width=True):
                        res = import_dataframes_to_sqlite(parsed_tables, db_path=WORKSPACE_DB_PATH)
                        ok, msg = mgr.connect_sqlite(
                            WORKSPACE_DB_PATH,
                            label="Workspace Uploads (SQLite)",
                            read_only=st.session_state["read_only_mode"],
                        )
                        if ok:
                            _refresh_schema()
                            st.session_state["chat_context"] = ConversationContext()
                            st.success(f"Imported {len(res['tables'])} table(s). {msg}")
                            st.rerun()
                        else:
                            st.error(msg)

            with src_tab[2]:
                with st.form("mysql_connect_form"):
                    host = st.text_input("Host", value=MYSQL_ENV_CONFIG["host"])
                    port = st.number_input("Port", min_value=1, max_value=65535, value=MYSQL_ENV_CONFIG["port"])
                    database = st.text_input("Database Name", value=MYSQL_ENV_CONFIG["database"])
                    username = st.text_input("Username", value=MYSQL_ENV_CONFIG["username"])
                    password = st.text_input("Password", type="password", value=MYSQL_ENV_CONFIG["password"])
                    submitted = st.form_submit_button("Connect MySQL", use_container_width=True)
                    if submitted:
                        ok, msg = mgr.connect_mysql(
                            host=host,
                            port=int(port),
                            database=database,
                            username=username,
                            password=password,
                            read_only=st.session_state["read_only_mode"],
                        )
                        if ok:
                            _refresh_schema()
                            st.session_state["chat_context"] = ConversationContext()
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

            with src_tab[3]:
                sql_up = st.file_uploader("Upload .sql backup (isolated sandbox)", type=["sql"])
                if sql_up and st.button("Import SQL Backup Safely", use_container_width=True):
                    ok, msg, _ = import_sql_backup_isolated(
                        sql_up.name,
                        sql_up.getvalue(),
                        target_db_path=SANDBOX_SQL_IMPORT_DB_PATH,
                    )
                    if ok:
                        c_ok, c_msg = mgr.connect_sqlite(
                            SANDBOX_SQL_IMPORT_DB_PATH,
                            label=f"SQL Sandbox ({sql_up.name})",
                            read_only=True,
                        )
                        if c_ok:
                            _refresh_schema()
                            st.success(f"{msg} {c_msg}")
                            st.rerun()
                    else:
                        st.error(msg)

        with st.expander("Security & Theme", expanded=False):
            ro_toggle = st.checkbox(
                "Read-Only Protection (Recommended)",
                value=st.session_state["read_only_mode"],
            )
            if ro_toggle != st.session_state["read_only_mode"]:
                st.session_state["read_only_mode"] = ro_toggle
                if mgr.profile and mgr.profile.db_type == "sqlite":
                    mgr.set_read_only(ro_toggle)
                st.rerun()

            theme_choice = st.selectbox(
                "Theme",
                ["dark", "light"],
                index=0 if st.session_state["theme_mode"] == "dark" else 1,
                format_func=lambda v: "Dark (Slate)" if v == "dark" else "Light",
            )
            if theme_choice != st.session_state["theme_mode"]:
                st.session_state["theme_mode"] = theme_choice
                st.rerun()

    return section


def _render_dashboard(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    conn_info = mgr.get_connection_summary()
    render_section_header(
        "Dashboard",
        "Operational database overview, schema health, and AIML status",
        status_text=conn_info["database"],
    )

    if not schema:
        st.warning("No active database connection. Connect from the sidebar.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engine / Mode", f"{conn_info['engine']} ({'RO' if st.session_state['read_only_mode'] else 'RW'})")
    c2.metric("Tables", len(schema.table_names()))
    c3.metric("Total Records", f"{schema.total_rows:,}")
    q_rep = st.session_state["latest_quality_report"]
    c4.metric(
        "Quality Score" if q_rep else "Queries Executed",
        f"{q_rep.quality_score}/100" if q_rep else len(st.session_state["query_history"]),
    )

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.subheader("Database Table Inventory")
        inv_rows = [
            {
                "table": tname,
                "columns": len(meta["columns"]),
                "approx_rows": meta["row_count"],
                "primary_keys": ", ".join(meta["primary_keys"]) or "None",
                "indexes": len(meta["indexes"]),
            }
            for tname, meta in schema.tables.items()
        ]
        st.dataframe(pd.DataFrame(inv_rows), use_container_width=True, hide_index=True)

        st.subheader("Data Quality Overview")
        if st.button("Scan All Tables Quality", type="primary"):
            qa = DataQualityAnalyzer(engine=mgr.engine, schema=schema)
            overview_rows = []
            for tname in schema.table_names():
                rep = qa.analyze_table(tname)
                overview_rows.append(
                    {
                        "table": tname,
                        "rows": rep.total_rows,
                        "missing_cells": rep.missing_values_total,
                        "duplicates": rep.duplicate_rows,
                        "issues": len(rep.issues),
                        "quality_score": rep.quality_score,
                    }
                )
            st.session_state["dashboard_quality_overview"] = pd.DataFrame(overview_rows)
        if "dashboard_quality_overview" in st.session_state:
            st.dataframe(st.session_state["dashboard_quality_overview"], use_container_width=True, hide_index=True)
        else:
            st.caption("Run a non-destructive quality scan across all tables to populate table health scores.")

    with col_right:
        st.subheader("NLP Intent Model Metrics")
        clf: IntentClassifier = st.session_state["intent_classifier"]
        metrics = clf.get_training_metrics()
        if metrics:
            m1, m2, m3 = st.columns(3)
            m1.metric("Classes", metrics.get("num_classes", 11))
            m2.metric("Test Acc", f"{metrics.get('test_accuracy', 0):.1%}")
            m3.metric("5-Fold CV F1", f"{metrics.get('cv_f1_macro_mean', 0):.1%}")
            st.caption(f"Classifier: `{metrics.get('model_type', '')}` ({metrics.get('num_samples', 0)} labeled utterances)")

        st.subheader("Recent Queries")
        hist = st.session_state["query_history"]
        if hist:
            hist_df = pd.DataFrame(hist[:8])[["timestamp", "source", "status", "rows", "duration_ms", "sql"]]
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No queries executed yet in this session. Use Assistant or SQL Studio.")


def _render_database_explorer(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header("Database Explorer", "Inspect tables, column types, keys, relationships, and sample rows")
    if not schema or not mgr.engine or not schema.table_names():
        st.info("No tables available to inspect.")
        return

    sel_table = st.selectbox("Select Table", schema.table_names())
    meta = schema.tables[sel_table]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{meta['row_count']:,}")
    m2.metric("Columns", len(meta["columns"]))
    m3.metric("Primary Keys", ", ".join(meta["primary_keys"]) or "None")
    m4.metric("Indexes", len(meta["indexes"]))

    tab_cols, tab_preview, tab_rels = st.tabs(["Column Schema", "Data Preview", "Schema Relationships"])
    with tab_cols:
        col_df = pd.DataFrame(meta["columns"])
        st.dataframe(col_df, use_container_width=True, hide_index=True)

    with tab_preview:
        limit = st.slider("Preview Rows", min_value=10, max_value=200, value=25, step=15)
        analyzer = SchemaAnalyzer(mgr.engine, db_type=schema.db_type)
        preview_df = analyzer.preview_table(sel_table, limit=limit)
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

    with tab_rels:
        if schema.relationships:
            rel_rows = [
                {
                    "from_table": r.from_table,
                    "from_column": r.from_column,
                    "to_table": r.to_table,
                    "to_column": r.to_column,
                    "source": "Inferred (_id match)" if r.inferred else "Foreign Key (DDL)",
                }
                for r in schema.relationships
            ]
            st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No explicit or inferred foreign key relationships detected.")


def _render_assistant(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header(
        "Assistant",
        "Natural language to schema-aware SQL, validation, execution, and AIML routing",
        status_text="TF-IDF + Schema-Aware SQL",
    )
    if not schema or not mgr.engine:
        st.warning("Connect to a database first.")
        return

    c_top1, c_top2 = st.columns([5, 1])
    with c_top1:
        sample_prompts = [
            "Show all customers from Pune",
            "Find the top 5 products by sales",
            "Show me the top 10 customers based on total purchases",
            "Count total orders",
            "Find customers who have not purchased anything",
            "Show monthly revenue",
            "Find products with low stock",
            "Compare sales between two months",
        ]
        chosen_sample = st.selectbox(
            "Example Queries",
            ["(Select a sample question...)"] + sample_prompts,
            label_visibility="collapsed",
        )
    with c_top2:
        if st.button("Reset Context", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.session_state["chat_context"] = ConversationContext()
            st.rerun()

    # Display chat transcript
    for idx, item in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item["role"] == "assistant":
                meta = item.get("meta", {})
                if meta.get("intent"):
                    st.caption(f"Intent: `{meta['intent']}` (confidence: {meta.get('confidence', 0):.0%})")
                for w in meta.get("warnings", []):
                    st.warning(w)
                if meta.get("sql"):
                    with st.expander("Generated SQL", expanded=False):
                        st.code(meta["sql"], language="sql")
                        if meta.get("sql_params"):
                            st.caption(f"Bound parameters: `{meta['sql_params']}`")
                df = meta.get("result_df")
                if isinstance(df, pd.DataFrame) and not df.empty:
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    fig = build_auto_chart(
                        df,
                        chart_type=meta.get("suggested_chart"),
                        x_col=meta.get("x_col"),
                        y_col=meta.get("y_col"),
                        theme_mode=st.session_state["theme_mode"],
                    )
                    if fig is not None:
                        st.plotly_chart(fig, use_container_width=True, key=f"chat_chart_{idx}")

    user_input = st.chat_input("Ask a question about your database in plain English...")
    if not user_input and chosen_sample != "(Select a sample question...)":
        if st.button("Run Selected Example", type="primary"):
            user_input = chosen_sample

    if user_input:
        st.session_state["chat_messages"].append({"role": "user", "content": user_input})
        conv_mgr: ConversationManager = st.session_state["conversation_mgr"]
        resp = conv_mgr.process_turn(
            user_query=user_input,
            engine=mgr.engine,
            schema=schema,
            context=st.session_state["chat_context"],
            read_only_mode=st.session_state["read_only_mode"],
            history_log=st.session_state["query_history"],
        )
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": resp.message,
                "meta": {
                    "intent": resp.intent_prediction.intent,
                    "confidence": resp.intent_prediction.confidence,
                    "sql": resp.sql,
                    "sql_params": resp.sql_params,
                    "result_df": resp.result_df,
                    "warnings": resp.warnings,
                    "suggested_chart": resp.suggested_chart,
                    "x_col": resp.x_col,
                    "y_col": resp.y_col,
                },
            }
        )
        st.rerun()


def _render_data_quality(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header("Data Quality", "Missing values, duplicates, format checks, and preview-before-apply cleaning")
    if not schema or not mgr.engine or not schema.table_names():
        st.warning("Connect to a database first.")
        return

    c1, c2 = st.columns([2, 1])
    with c1:
        sel_table = st.selectbox("Target Table", schema.table_names(), key="dq_table")
    with c2:
        st.write("")
        run_btn = st.button("Analyze Data Quality", type="primary", use_container_width=True)

    qa = DataQualityAnalyzer(engine=mgr.engine, schema=schema)
    if run_btn:
        report = qa.analyze_table(sel_table)
        st.session_state["latest_quality_report"] = report
        st.session_state["latest_cleaning_preview"] = None

    report = st.session_state["latest_quality_report"]
    if report and report.table_name == sel_table:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Quality Score", f"{report.quality_score}/100")
        k2.metric("Total Rows", f"{report.total_rows:,}")
        k3.metric("Columns", report.total_columns)
        k4.metric("Missing Cells", report.missing_values_total)
        k5.metric("Duplicate Rows", report.duplicate_rows)

        t_stats, t_issues, t_clean = st.tabs(["Column Statistics", "Detected Issues & Recommendations", "Preview & Apply Fixes"])

        with t_stats:
            st.dataframe(report.column_stats, use_container_width=True, hide_index=True)
            fig = plot_quality_missing_chart(report.column_stats, theme_mode=st.session_state["theme_mode"])
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)

        with t_issues:
            if report.issues:
                st.dataframe(pd.DataFrame(report.issues), use_container_width=True, hide_index=True)
            else:
                st.success("No structural or content quality issues flagged.")
            st.subheader("Recommendations")
            for rec in report.recommendations:
                st.markdown(f"- {rec}")
            if not report.duplicate_preview.empty:
                st.subheader("Duplicate Records Preview")
                st.dataframe(report.duplicate_preview, use_container_width=True, hide_index=True)

        with t_clean:
            st.info("Original database tables are never modified automatically. Preview proposed fixes and explicitly approve saving a cleaned copy.")
            opt1, opt2, opt3 = st.columns(3)
            do_dups = opt1.checkbox("Remove exact duplicates", value=True)
            do_text = opt1.checkbox("Trim whitespace & standardize case", value=True)
            do_dates = opt2.checkbox("Normalize date formats (YYYY-MM-DD)", value=True)
            do_neg = opt2.checkbox("Clear negative non-negative metrics", value=True)
            do_imp = opt3.checkbox("Impute missing values (median/mode)", value=True)

            if st.button("Preview Suggested Corrections"):
                raw_df = qa.load_table(sel_table)
                preview = qa.preview_cleaning(
                    raw_df,
                    drop_duplicates=do_dups,
                    standardize_text=do_text,
                    normalize_dates=do_dates,
                    fix_negative_numerics=do_neg,
                    impute_missing=do_imp,
                )
                st.session_state["latest_cleaning_preview"] = preview

            preview = st.session_state["latest_cleaning_preview"]
            if preview is not None:
                st.markdown(f"**Rows:** {preview.original_rows} → {preview.cleaned_rows}")
                for chg in preview.changes_log:
                    st.markdown(f"- {chg}")
                st.dataframe(preview.preview_diff_df, use_container_width=True, hide_index=True)

                target_cleaned_name = st.text_input("New Workspace Table Name", value=f"{sel_table}_cleaned")
                approved = st.checkbox("I approve saving this cleaned dataset as a new table in the workspace SQLite DB.")
                if approved and st.button("Save Approved Cleaned Copy", type="primary"):
                    ok, msg = qa.save_cleaned_copy_to_workspace(preview.cleaned_df, target_cleaned_name)
                    if ok:
                        st.success(msg)


def _render_anomaly_detection(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header("Anomaly Detection", "Unsupervised ML outlier detection with feature-level explanations")
    if not schema or not mgr.engine or not schema.table_names():
        st.warning("Connect to a database first.")
        return

    tables = schema.table_names()
    default_idx = tables.index("orders") if "orders" in tables else 0

    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    sel_table = c1.selectbox("Target Table", tables, index=default_idx, key="anom_table")
    algo = c2.selectbox("Algorithm", AnomalyDetector.SUPPORTED_ALGORITHMS)
    contamination = c3.slider("Expected Contamination", min_value=0.01, max_value=0.15, value=0.03, step=0.01)

    detector = AnomalyDetector(engine=mgr.engine, schema=schema)
    raw_df = detector._load_table(sel_table)
    if sel_table == "orders" and "order_items" in tables and "order_id" in raw_df.columns:
        items_df = detector._load_table("order_items")
        if {"order_id", "quantity", "discount_pct"}.issubset(items_df.columns):
            agg = items_df.groupby("order_id", as_index=False).agg(
                total_quantity=("quantity", "sum"), max_discount_pct=("discount_pct", "max")
            )
            raw_df = raw_df.merge(agg, on="order_id", how="left").fillna({"total_quantity": 0, "max_discount_pct": 0.0})

    cand_features = detector.get_candidate_features(raw_df)
    selected_feats = st.multiselect("Numerical Features", cand_features, default=cand_features)

    if st.button("Run Anomaly Detection", type="primary"):
        res = detector.detect_from_dataframe(
            df=raw_df,
            table_name=sel_table,
            algorithm=algo,
            features=selected_feats,
            contamination=contamination,
            save_model=True,
        )
        st.session_state["latest_anomaly_result"] = res

    res = st.session_state["latest_anomaly_result"]
    if res:
        if not res.success:
            st.error(res.error)
            return

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Records Analyzed", f"{res.total_records:,}")
        m2.metric("Flagged Anomalies", f"{res.anomaly_count:,}")
        m3.metric("Anomaly Rate", f"{res.anomaly_pct:.2f}%")
        m4.metric("Algorithm", res.algorithm)

        st.info("Note: Flagged records indicate statistical/multivariate outliers for human review — they are not automatically classified as fraud.")

        v1, v2 = st.columns(2)
        v1.plotly_chart(plot_anomaly_scatter(res.scored_df, theme_mode=st.session_state["theme_mode"]), use_container_width=True)
        v2.plotly_chart(plot_anomaly_score_hist(res.scored_df, theme_mode=st.session_state["theme_mode"]), use_container_width=True)

        st.subheader("Flagged Records & Explanations")
        st.dataframe(res.flagged_records, use_container_width=True, hide_index=True)
        if res.model_path:
            st.caption(f"Model artifact saved via Joblib: `{res.model_path}`")


def _render_predictive_analytics(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header("Predictive Analytics", "Leakage-free model training, comparison, evaluation, and scoring")
    if not schema or not mgr.engine or not schema.table_names():
        st.warning("Connect to a database first.")
        return

    engine_ml = PredictiveAnalyticsEngine(engine=mgr.engine, schema=schema)

    mode_col, split_col = st.columns([2, 1])
    has_churn_schema = "customers" in schema.table_names() and any(
        "churn" in c.lower() for c in schema.get_columns("customers")
    )
    task_options = ["Customer Churn Prediction"] if has_churn_schema else []
    task_options.append("Custom Binary Classification Table")

    selected_mode = mode_col.selectbox("Prediction Task", task_options)
    test_ratio = split_col.slider("Held-out Test Split", min_value=0.15, max_value=0.35, value=0.25, step=0.05)

    custom_table = None
    custom_target = None
    if selected_mode == "Custom Binary Classification Table":
        c1, c2 = st.columns(2)
        custom_table = c1.selectbox("Source Table", schema.table_names(), key="pred_custom_tbl")
        custom_target = c2.selectbox("Binary Target Column", schema.get_columns(custom_table), key="pred_custom_col")

    if st.button("Train & Compare Models", type="primary"):
        if selected_mode == "Customer Churn Prediction":
            res = engine_ml.train_and_evaluate(task="customer_churn", test_size=test_ratio)
        else:
            df_custom = engine_ml._load_table(custom_table)
            res = engine_ml.train_and_evaluate(
                task=f"custom_{custom_table}",
                custom_df=df_custom,
                target_col=custom_target,
                test_size=test_ratio,
            )
        st.session_state["latest_prediction_result"] = res

    res = st.session_state["latest_prediction_result"]
    if res:
        if not res.success:
            st.error(res.error)
            return

        bm = res.best_metrics
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Best Model", res.best_model_name)
        k2.metric("Test Accuracy", f"{bm['accuracy']:.3f}")
        k3.metric("Test Precision", f"{bm['precision']:.3f}")
        k4.metric("Test Recall", f"{bm['recall']:.3f}")
        k5.metric("Test ROC-AUC", f"{bm['roc_auc']:.3f}")
        st.caption(f"Evaluated strictly on held-out unseen test split ({res.test_size} rows) after fitting on {res.train_size} train rows.")

        st.subheader("Model Performance Comparison (Held-Out Test Set)")
        st.dataframe(res.comparison_df, use_container_width=True, hide_index=True)

        p1, p2 = st.columns(2)
        p1.plotly_chart(
            plot_roc_comparison(res.roc_curves, res.comparison_df, theme_mode=st.session_state["theme_mode"]),
            use_container_width=True,
        )
        p2.plotly_chart(
            plot_confusion_matrix(res.confusion_matrix, theme_mode=st.session_state["theme_mode"]),
            use_container_width=True,
        )

        st.plotly_chart(
            plot_feature_importance(res.feature_importance_df, theme_mode=st.session_state["theme_mode"]),
            use_container_width=True,
        )

        st.subheader("Predictions & Risk Probabilities")
        split_filter = st.radio("Show Split", ["Test (Unseen) Only", "All Records"], horizontal=True)
        disp_df = (
            res.predictions_df[res.predictions_df["evaluation_split"] == "Test (Unseen)"]
            if split_filter == "Test (Unseen) Only"
            else res.predictions_df
        )
        st.dataframe(disp_df, use_container_width=True, hide_index=True)
        if res.model_path:
            st.caption(f"Best model saved via Joblib: `{res.model_path}`")


def _render_sql_studio(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header("SQL Studio", "Execute validated SQL, inspect EXPLAIN plans, and benchmark optimizations")
    if not schema or not mgr.engine:
        st.warning("Connect to a database first.")
        return

    default_table = schema.table_names()[0] if schema.table_names() else "customers"
    default_sql = (
        f"SELECT * FROM {default_table} WHERE city = 'Pune'"
        if default_table == "customers"
        else f"SELECT * FROM {default_table}"
    )

    sql_input = st.text_area("SQL Query Editor", value=st.session_state.get("studio_sql", default_sql), height=130)
    st.session_state["studio_sql"] = sql_input

    confirm_write = False
    if not st.session_state["read_only_mode"]:
        confirm_write = st.checkbox("Explicitly confirm write/DML query execution (Read-Only is disabled)")

    b1, b2, _ = st.columns([1, 1.3, 2.7])
    exec_clicked = b1.button("Execute SQL", type="primary", use_container_width=True)
    adv_clicked = b2.button("Analyze Performance (EXPLAIN)", use_container_width=True)

    if exec_clicked:
        executor = QueryExecutor(engine=mgr.engine, schema=schema)
        res = executor.execute(
            sql_input,
            read_only_mode=st.session_state["read_only_mode"],
            allow_confirmed_write=confirm_write,
            source="SQL Studio",
            history_log=st.session_state["query_history"],
        )
        st.session_state["studio_exec_result"] = res

    if adv_clicked:
        advisor = SQLPerformanceAdvisor(engine=mgr.engine, schema=schema)
        adv_res = advisor.analyze(sql_input, benchmark=True)
        st.session_state["studio_adv_result"] = adv_res

    t_res, t_perf, t_hist = st.tabs(["Query Results", "Performance Advisor (EXPLAIN)", "Query History"])

    with t_res:
        res = st.session_state.get("studio_exec_result")
        if res:
            if not res.success:
                st.error(res.error)
            else:
                st.caption(f"Executed in **{res.execution_ms} ms** · Returned **{res.row_count}** row(s)")
                if res.validation:
                    for w in res.validation.warnings:
                        st.warning(w)
                st.dataframe(res.data, use_container_width=True, hide_index=True)
                fig = build_auto_chart(res.data, theme_mode=st.session_state["theme_mode"])
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Run a query to view results.")

    with t_perf:
        adv = st.session_state.get("studio_adv_result")
        if adv:
            if not adv.success:
                st.error(adv.error)
            else:
                st.info("Advisory Analysis: DevAssist never applies schema or index changes automatically.")
                if adv.original_ms is not None:
                    bm1, bm2, bm3 = st.columns(3)
                    bm1.metric("Original Avg Latency", f"{adv.original_ms:.3f} ms")
                    bm2.metric("Rewritten Avg Latency", f"{adv.optimized_ms:.3f} ms" if adv.optimized_ms is not None else "N/A")
                    bm3.metric("Observed Delta", f"{adv.speedup_pct:+.1f}%" if adv.speedup_pct is not None else "0.0%")

                st.subheader("Execution Plan")
                st.dataframe(adv.explain_df, use_container_width=True, hide_index=True)

                if adv.issues:
                    st.subheader("Detected Bottlenecks")
                    st.dataframe(pd.DataFrame(adv.issues), use_container_width=True, hide_index=True)

                st.subheader("Recommendations")
                for rec in adv.recommendations:
                    st.markdown(f"- {rec}")

                if adv.optimized_sql:
                    st.subheader("Suggested Rewritten SQL")
                    st.code(adv.optimized_sql, language="sql")
        else:
            st.caption("Click 'Analyze Performance (EXPLAIN)' to inspect the query plan and optimization suggestions.")

    with t_hist:
        if st.session_state["query_history"]:
            st.dataframe(pd.DataFrame(st.session_state["query_history"]), use_container_width=True, hide_index=True)
        else:
            st.caption("No queries recorded yet.")


def _render_reports(schema: SchemaSnapshot | None) -> None:
    mgr: DatabaseConnectionManager = st.session_state["db_manager"]
    render_section_header("Reports", "Export datasets, query outputs, and comprehensive AIML analysis reports")

    export_df: pd.DataFrame | None = None
    ctx: ConversationContext = st.session_state["chat_context"]
    source_options = []
    if ctx.last_result_df is not None and not ctx.last_result_df.empty:
        source_options.append("Latest Assistant Query Result")
    if st.session_state.get("studio_exec_result") and st.session_state["studio_exec_result"].success:
        source_options.append("Latest SQL Studio Result")
    if st.session_state.get("latest_anomaly_result") and st.session_state["latest_anomaly_result"].success:
        source_options.append("Flagged Anomaly Records")
    if st.session_state.get("latest_prediction_result") and st.session_state["latest_prediction_result"].success:
        source_options.append("Churn Prediction Scores")
    if schema and schema.table_names():
        for t in schema.table_names():
            source_options.append(f"Table: {t}")

    if source_options:
        chosen = st.selectbox("Select Dataset to Export", source_options)
        if chosen == "Latest Assistant Query Result":
            export_df = ctx.last_result_df
        elif chosen == "Latest SQL Studio Result":
            export_df = st.session_state["studio_exec_result"].data
        elif chosen == "Flagged Anomaly Records":
            export_df = st.session_state["latest_anomaly_result"].flagged_records
        elif chosen == "Churn Prediction Scores":
            export_df = st.session_state["latest_prediction_result"].predictions_df
        elif chosen.startswith("Table: ") and mgr.engine and schema:
            tname = chosen.replace("Table: ", "", 1)
            export_df = SchemaAnalyzer(mgr.engine, schema.db_type).preview_table(tname, limit=500)

        if export_df is not None and not export_df.empty:
            st.dataframe(export_df.head(15), use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download CSV",
                data=export_csv_bytes(export_df),
                file_name="devassist_export.csv",
                mime="text/csv",
                use_container_width=True,
            )
            c2.download_button(
                "Download Excel (.xlsx)",
                data=export_excel_bytes({"Export": export_df}),
                file_name="devassist_export.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    st.divider()
    st.subheader("Executive Database & AIML Report")
    schema_rows = (
        [
            {
                "table": t,
                "columns": len(m["columns"]),
                "rows": m["row_count"],
                "pks": ", ".join(m["primary_keys"]) or "None",
            }
            for t, m in schema.tables.items()
        ]
        if schema
        else []
    )

    q_rep = st.session_state.get("latest_quality_report")
    q_sum = (
        {
            "table": q_rep.table_name,
            "score": q_rep.quality_score,
            "rows": q_rep.total_rows,
            "columns": q_rep.total_columns,
            "missing": q_rep.missing_values_total,
            "duplicates": q_rep.duplicate_rows,
            "recommendations": q_rep.recommendations,
        }
        if q_rep
        else None
    )

    a_rep = st.session_state.get("latest_anomaly_result")
    a_sum = (
        {
            "table": a_rep.table_name,
            "algorithm": a_rep.algorithm,
            "features": a_rep.features_used,
            "flagged": a_rep.anomaly_count,
            "total": a_rep.total_records,
            "pct": a_rep.anomaly_pct,
        }
        if a_rep and a_rep.success
        else None
    )

    p_rep = st.session_state.get("latest_prediction_result")
    p_sum = (
        {
            "best_model": p_rep.best_model_name,
            "train_size": p_rep.train_size,
            "test_size": p_rep.test_size,
            "accuracy": p_rep.best_metrics.get("accuracy"),
            "f1": p_rep.best_metrics.get("f1"),
            "roc_auc": p_rep.best_metrics.get("roc_auc"),
        }
        if p_rep and p_rep.success
        else None
    )

    md_report = generate_markdown_report(
        connection_summary=mgr.get_connection_summary(),
        schema_summary=schema_rows,
        quality_summary=q_sum,
        anomaly_summary=a_sum,
        prediction_summary=p_sum,
        recent_queries=st.session_state["query_history"],
    )

    r1, r2 = st.columns(2)
    r1.download_button(
        "Download Analysis Report (.md)",
        data=md_report.encode("utf-8"),
        file_name=f"devassist_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    if r2.button("Save Report Bundle to reports/", use_container_width=True):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_path = save_report_to_disk(f"devassist_report_{ts}.md", md_report)
        sheets: dict[str, pd.DataFrame] = {"Schema": pd.DataFrame(schema_rows)}
        if q_rep:
            sheets["Data_Quality"] = q_rep.column_stats
        if a_rep and a_rep.success:
            sheets["Anomalies"] = a_rep.flagged_records
        if p_rep and p_rep.success:
            sheets["Model_Comparison"] = p_rep.comparison_df
            sheets["Churn_Predictions"] = p_rep.predictions_df
        xlsx_path = save_report_to_disk(f"devassist_workbook_{ts}.xlsx", export_excel_bytes(sheets))
        st.success(f"Saved `{md_path.name}` and `{xlsx_path.name}` in `reports/`.")

    with st.expander("Preview Markdown Report", expanded=False):
        st.markdown(md_report)


def main() -> None:
    _init_session_state()
    apply_workspace_theme(st.session_state["theme_mode"])
    section = _render_sidebar()
    schema = _get_schema()

    if section == "Dashboard":
        _render_dashboard(schema)
    elif section == "Database Explorer":
        _render_database_explorer(schema)
    elif section == "Assistant":
        _render_assistant(schema)
    elif section == "Data Quality":
        _render_data_quality(schema)
    elif section == "Anomaly Detection":
        _render_anomaly_detection(schema)
    elif section == "Predictive Analytics":
        _render_predictive_analytics(schema)
    elif section == "SQL Studio":
        _render_sql_studio(schema)
    elif section == "Reports":
        _render_reports(schema)


if __name__ == "__main__":
    main()

