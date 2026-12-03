"""CSV, formatted Excel, and Markdown analysis report exporters."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from openpyxl.styles import Font, PatternFill

from config import REPORTS_DIR


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Serialize one or more DataFrames into a cleanly styled multi-sheet Excel workbook."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for raw_name, df in sheets.items():
            sheet_name = raw_name[:31] or "Sheet1"
            out_df = df if df is not None and not df.empty else pd.DataFrame({"info": ["No rows"]})
            out_df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]

            header_fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
            header_font = Font(color="FFFFFF", bold=True)
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font

            for col_cells in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
                col_letter = col_cells[0].column_letter
                ws.column_dimensions[col_letter].width = min(48, max(12, max_len + 3))

    buf.seek(0)
    return buf.getvalue()


def generate_markdown_report(
    connection_summary: dict[str, str],
    schema_summary: list[dict[str, Any]],
    quality_summary: Optional[dict[str, Any]] = None,
    anomaly_summary: Optional[dict[str, Any]] = None,
    prediction_summary: Optional[dict[str, Any]] = None,
    recent_queries: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Build a structured Markdown capstone/executive analysis report."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# DevAssist – Database & AIML Analysis Report",
        f"**Generated:** {now}",
        "",
        "## 1. Active Database Connection",
        f"- **Status:** {connection_summary.get('status', 'N/A')}",
        f"- **Engine:** {connection_summary.get('engine', 'N/A')}",
        f"- **Database:** {connection_summary.get('database', 'N/A')}",
        f"- **Access Mode:** {connection_summary.get('mode', 'N/A')}",
        "",
        "## 2. Schema Inventory",
    ]
    if schema_summary:
        lines.append("| Table | Columns | Approx. Rows | Primary Keys |")
        lines.append("|---|---:|---:|---|")
        for row in schema_summary:
            lines.append(
                f"| `{row['table']}` | {row['columns']} | {row['rows']:,} | `{row['pks']}` |"
            )
    else:
        lines.append("No tables inspected.")

    if quality_summary:
        lines.extend(
            [
                "",
                "## 3. Data Quality Audit",
                f"- **Table:** `{quality_summary.get('table')}`",
                f"- **Quality Score:** {quality_summary.get('score')} / 100",
                f"- **Total Rows / Columns:** {quality_summary.get('rows')} / {quality_summary.get('columns')}",
                f"- **Missing Cells:** {quality_summary.get('missing')}",
                f"- **Duplicate Rows:** {quality_summary.get('duplicates')}",
                "- **Recommendations:**",
            ]
        )
        for rec in quality_summary.get("recommendations", []):
            lines.append(f"  - {rec}")

    if anomaly_summary:
        lines.extend(
            [
                "",
                "## 4. ML Anomaly Detection",
                f"- **Table:** `{anomaly_summary.get('table')}`",
                f"- **Algorithm:** {anomaly_summary.get('algorithm')}",
                f"- **Features:** {', '.join(anomaly_summary.get('features', []))}",
                f"- **Flagged Records:** {anomaly_summary.get('flagged')} / {anomaly_summary.get('total')} ({anomaly_summary.get('pct')}%)",
            ]
        )

    if prediction_summary:
        lines.extend(
            [
                "",
                "## 5. Predictive Analytics (Customer Churn)",
                f"- **Best Model:** {prediction_summary.get('best_model')}",
                f"- **Train / Test Split:** {prediction_summary.get('train_size')} / {prediction_summary.get('test_size')}",
                f"- **Test Accuracy:** {prediction_summary.get('accuracy')}",
                f"- **Test F1-Score:** {prediction_summary.get('f1')}",
                f"- **Test ROC-AUC:** {prediction_summary.get('roc_auc')}",
            ]
        )

    if recent_queries:
        lines.extend(["", "## 6. Recent Executed Queries (Top 10)"])
        for q in recent_queries[:10]:
            lines.append(f"- `[{q['status']}]` ({q['duration_ms']} ms, {q['rows']} rows): `{q['sql']}`")

    return "\n".join(lines)


def save_report_to_disk(filename: str, content: bytes | str, reports_dir: Path = REPORTS_DIR) -> Path:
    """Save generated report artifact into the project's reports/ directory."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    target = reports_dir / filename
    if isinstance(content, bytes):
        target.write_bytes(content)
    else:
        target.write_text(content, encoding="utf-8")
    return target

