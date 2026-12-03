"""CSV, Excel, and isolated SQL backup importer into SQLite."""

from __future__ import annotations

import io
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import sqlparse

from config import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_SQL_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    SANDBOX_SQL_IMPORT_DB_PATH,
    WORKSPACE_DB_PATH,
)


def sanitize_identifier(raw_name: str, fallback: str = "uploaded_table") -> str:
    """Convert a filename or sheet name into a safe, lowercase SQL identifier."""
    stem = Path(raw_name).stem if "." in raw_name else raw_name
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", stem.strip().lower()).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:64]


def validate_upload_file(filename: str, size_bytes: int, allowed_exts: set[str]) -> tuple[bool, str]:
    """Validate uploaded file extension and size constraints."""
    ext = Path(filename).suffix.lower()
    if ext not in allowed_exts:
        return False, f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}"
    if size_bytes <= 0:
        return False, "Uploaded file is empty."
    if size_bytes > MAX_UPLOAD_BYTES:
        return False, f"File exceeds maximum allowed size of {MAX_UPLOAD_MB} MB."
    return True, "Valid file."


def profile_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Inspect column names, inferred types, missing counts, and sample values."""
    rows = []
    total = max(len(df), 1)
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        non_null = series.dropna()
        sample = str(non_null.iloc[0])[:48] if len(non_null) > 0 else "NULL"
        rows.append(
            {
                "column_name": str(col),
                "pandas_dtype": str(series.dtype),
                "missing_count": missing,
                "missing_pct": round(missing * 100.0 / total, 2),
                "unique_count": int(series.nunique(dropna=True)),
                "sample_value": sample,
            }
        )
    return pd.DataFrame(rows)


def read_tabular_upload(filename: str, file_bytes: bytes) -> dict[str, pd.DataFrame]:
    """Read CSV or Excel (all sheets) into sanitized table-name -> DataFrame mapping."""
    ok, msg = validate_upload_file(filename, len(file_bytes), ALLOWED_DATA_EXTENSIONS)
    if not ok:
        raise ValueError(msg)

    ext = Path(filename).suffix.lower()
    buffer = io.BytesIO(file_bytes)

    if ext == ".csv":
        df = pd.read_csv(buffer)
        df.columns = [sanitize_identifier(str(c), fallback=f"col_{i}") for i, c in enumerate(df.columns)]
        return {sanitize_identifier(filename): df}

    # Excel workbook (.xlsx / .xls)
    excel_file = pd.ExcelFile(buffer)
    tables: dict[str, pd.DataFrame] = {}
    base_name = sanitize_identifier(filename)
    for sheet in excel_file.sheet_names:
        df = excel_file.parse(sheet)
        if df.empty and len(df.columns) == 0:
            continue
        df.columns = [sanitize_identifier(str(c), fallback=f"col_{i}") for i, c in enumerate(df.columns)]
        tname = (
            base_name
            if len(excel_file.sheet_names) == 1
            else sanitize_identifier(f"{base_name}_{sheet}")
        )
        tables[tname] = df
    if not tables:
        raise ValueError("No non-empty worksheets found in Excel workbook.")
    return tables


def import_dataframes_to_sqlite(
    tables: dict[str, pd.DataFrame],
    db_path: Path = WORKSPACE_DB_PATH,
    if_exists: str = "replace",
) -> dict[str, Any]:
    """Import one or more DataFrames as separate tables into a workspace SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, Any]] = []

    conn = sqlite3.connect(db_path)
    try:
        for table_name, df in tables.items():
            safe_name = sanitize_identifier(table_name)
            clean_df = df.copy()
            # Ensure unique column names
            seen: dict[str, int] = {}
            new_cols = []
            for col in clean_df.columns:
                c = sanitize_identifier(str(col), "col")
                if c in seen:
                    seen[c] += 1
                    c = f"{c}_{seen[c]}"
                else:
                    seen[c] = 0
                new_cols.append(c)
            clean_df.columns = new_cols

            clean_df.to_sql(safe_name, conn, if_exists=if_exists, index=False)
            imported.append(
                {
                    "table_name": safe_name,
                    "rows": int(len(clean_df)),
                    "columns": int(len(clean_df.columns)),
                    "missing_cells": int(clean_df.isna().sum().sum()),
                }
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "db_path": str(db_path),
        "tables": imported,
    }


def _translate_basic_mysql_to_sqlite(stmt: str) -> str:
    """Convert common MySQL dump syntax fragments to SQLite-compatible SQL."""
    s = stmt.replace("`", '"')
    s = re.sub(r"\bINT\(\d+\)", "INTEGER", s, flags=re.IGNORECASE)
    s = re.sub(r"\bBIGINT\(\d+\)", "INTEGER", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTINYINT\(\d+\)", "INTEGER", s, flags=re.IGNORECASE)
    s = re.sub(r"\bAUTO_INCREMENT\b", "AUTOINCREMENT", s, flags=re.IGNORECASE)
    s = re.sub(r"\bENGINE\s*=\s*\w+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bDEFAULT\s+CHARSET\s*=\s*\w+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bCOLLATE\s*=?\s*[\w_]+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bUNSIGNED\b", "", s, flags=re.IGNORECASE)
    return s.strip()


def import_sql_backup_isolated(
    filename: str,
    sql_bytes: bytes,
    target_db_path: Path = SANDBOX_SQL_IMPORT_DB_PATH,
) -> tuple[bool, str, list[str]]:
    """
    Safely execute a .sql backup dump inside a fresh isolated SQLite database.
    Blocks dangerous directives (ATTACH, PRAGMA, LOAD_EXTENSION, system commands).
    """
    ok, msg = validate_upload_file(filename, len(sql_bytes), ALLOWED_SQL_EXTENSIONS)
    if not ok:
        return False, msg, []

    try:
        sql_text = sql_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        return False, f"Failed to decode SQL file: {exc}", []

    forbidden_patterns = [
        r"\bATTACH\s+DATABASE\b",
        r"\bDETACH\s+DATABASE\b",
        r"\bLOAD_EXTENSION\b",
        r"\bPRAGMA\b",
        r"\bVACUUM\s+INTO\b",
        r"\b\.shell\b",
        r"\b\.system\b",
    ]
    for pat in forbidden_patterns:
        if re.search(pat, sql_text, flags=re.IGNORECASE):
            return False, f"Blocked unsafe SQL directive matching '{pat}'.", []

    statements = [s.strip() for s in sqlparse.split(sql_text) if s.strip()]
    allowed_prefixes = ("CREATE", "INSERT", "BEGIN", "COMMIT")

    if target_db_path.exists():
        target_db_path.unlink()
    target_db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_db_path)
    executed = 0
    skipped = 0
    try:
        for raw_stmt in statements:
            parsed = sqlparse.parse(raw_stmt)
            if not parsed:
                continue
            first_tok = parsed[0].token_first(skip_cm=True, skip_ws=True)
            if not first_tok:
                continue
            upper_head = first_tok.value.upper()
            # Skip MySQL dump comments/SET/LOCK/DROP statements safely
            if upper_head in {"SET", "LOCK", "UNLOCK", "USE", "DROP"} or raw_stmt.startswith("/*"):
                skipped += 1
                continue
            if not upper_head.startswith(allowed_prefixes):
                skipped += 1
                continue

            translated = _translate_basic_mysql_to_sqlite(raw_stmt)
            try:
                conn.execute(translated)
                executed += 1
            except sqlite3.Error:
                skipped += 1

        conn.commit()
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        ]
    finally:
        conn.close()

    if not tables:
        return False, "No tables were created from the SQL backup file.", []

    return (
        True,
        f"Imported {len(tables)} table(s) in isolated SQLite sandbox ({executed} statements executed, {skipped} skipped).",
        tables,
    )

