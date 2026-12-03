"""Intelligent Data Quality Analyzer with preview-before-apply cleaning."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from config import WORKSPACE_DB_PATH
from database.database_importer import sanitize_identifier
from database.schema_analyzer import SchemaSnapshot

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
NON_NEGATIVE_HINTS = ("age", "price", "cost", "amount", "spend", "stock", "quantity", "qty", "tenure", "ticket")


@dataclass
class DataQualityReport:
    """Comprehensive data quality audit report for a table or DataFrame."""

    table_name: str
    total_rows: int
    total_columns: int
    missing_values_total: int
    duplicate_rows: int
    quality_score: float
    column_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    duplicate_preview: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class CleaningPreview:
    """Preview of suggested non-destructive cleaning transformations."""

    original_rows: int
    cleaned_rows: int
    cleaned_df: pd.DataFrame
    changes_log: list[str]
    preview_diff_df: pd.DataFrame


class DataQualityAnalyzer:
    """Analyzes tables using Pandas & NumPy for completeness, consistency, validity, and outliers."""

    def __init__(self, engine: Optional[Engine] = None, schema: Optional[SchemaSnapshot] = None) -> None:
        self.engine = engine
        self.schema = schema

    def load_table(self, table_name: str) -> pd.DataFrame:
        if self.engine is None:
            raise ValueError("Database engine is not connected.")
        if self.schema and table_name not in self.schema.table_names():
            raise ValueError(f"Unknown table '{table_name}'.")
        quoted = f"`{table_name}`" if (self.schema and self.schema.db_type == "mysql") else f'"{table_name}"'
        with self.engine.connect() as conn:
            return pd.read_sql_query(text(f"SELECT * FROM {quoted}"), conn)

    def analyze_table(self, table_name: str) -> DataQualityReport:
        df = self.load_table(table_name)
        return self.analyze_dataframe(df, table_name=table_name)

    def analyze_dataframe(self, df: pd.DataFrame, table_name: str = "dataset") -> DataQualityReport:
        total_rows = int(len(df))
        total_cols = int(len(df.columns))
        missing_total = int(df.isna().sum().sum())
        dup_mask = df.duplicated(keep=False)
        exact_dup_count = int(df.duplicated().sum())
        dup_preview = df[dup_mask].copy() if exact_dup_count > 0 else pd.DataFrame()

        issues: list[dict[str, Any]] = []
        recommendations: list[str] = []
        col_rows: list[dict[str, Any]] = []

        if exact_dup_count > 0:
            issues.append(
                {
                    "severity": "High",
                    "category": "Duplicate Records",
                    "column": "(All Columns)",
                    "count": exact_dup_count,
                    "details": f"Found {exact_dup_count} exact duplicate row(s).",
                }
            )
            recommendations.append(f"Remove {exact_dup_count} exact duplicate row(s) after verifying primary keys.")

        penalty_points = min(25.0, exact_dup_count * 2.0)

        for col in df.columns:
            series = df[col]
            cname = str(col)
            clow = cname.lower()
            missing_cnt = int(series.isna().sum())
            missing_pct = round(missing_cnt * 100.0 / max(total_rows, 1), 2)
            non_null = series.dropna()
            unique_cnt = int(non_null.nunique())

            col_issues: list[str] = []
            if missing_cnt > 0:
                col_issues.append(f"{missing_cnt} missing")
                issues.append(
                    {
                        "severity": "Medium" if missing_pct < 15 else "High",
                        "category": "Missing Values",
                        "column": cname,
                        "count": missing_cnt,
                        "details": f"{missing_cnt} ({missing_pct}%) missing value(s).",
                    }
                )
                penalty_points += min(10.0, missing_pct * 0.4)

            # Email validation
            if "email" in clow and len(non_null) > 0:
                str_vals = non_null.astype(str).str.strip()
                invalid_emails = str_vals[~str_vals.str.match(EMAIL_REGEX)]
                if len(invalid_emails) > 0:
                    col_issues.append(f"{len(invalid_emails)} invalid email(s)")
                    issues.append(
                        {
                            "severity": "High",
                            "category": "Invalid Email",
                            "column": cname,
                            "count": int(len(invalid_emails)),
                            "details": f"Examples: {', '.join(invalid_emails.head(3).tolist())}",
                        }
                    )
                    recommendations.append(
                        f"Review or quarantine {len(invalid_emails)} malformed email address(es) in '{cname}'."
                    )
                    penalty_points += min(12.0, len(invalid_emails) * 1.5)

            # Inconsistent whitespace / casing in string columns
            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                str_vals = non_null.astype(str)
                ws_issues = int((str_vals != str_vals.str.strip()).sum())
                if ws_issues > 0:
                    col_issues.append(f"{ws_issues} leading/trailing spaces")
                    issues.append(
                        {
                            "severity": "Low",
                            "category": "Inconsistent Format",
                            "column": cname,
                            "count": ws_issues,
                            "details": f"{ws_issues} value(s) contain leading or trailing whitespace.",
                        }
                    )
                    recommendations.append(f"Trim whitespace in column '{cname}'.")
                    penalty_points += 2.0

                # Mixed casing for low/medium cardinality categorical columns
                if 1 < unique_cnt <= 50 and "email" not in clow and "name" not in clow and "date" not in clow:
                    lower_unique = int(str_vals.str.strip().str.lower().nunique())
                    if lower_unique < int(str_vals.str.strip().nunique()):
                        casing_diff = int(str_vals.str.strip().nunique()) - lower_unique
                        col_issues.append("mixed casing")
                        issues.append(
                            {
                                "severity": "Medium",
                                "category": "Inconsistent Format",
                                "column": cname,
                                "count": casing_diff,
                                "details": f"Case variants collapse into {lower_unique} canonical value(s).",
                            }
                        )
                        recommendations.append(f"Standardize letter casing in '{cname}' (e.g., Title Case).")
                        penalty_points += 4.0

                # Mixed date formats on date-named columns
                if "date" in clow and len(str_vals) > 0:
                    formats_seen = set()
                    for val in str_vals.head(200):
                        if re.match(r"^\d{4}-\d{2}-\d{2}$", val.strip()):
                            formats_seen.add("YYYY-MM-DD")
                        elif re.match(r"^\d{2}/\d{2}/\d{4}$", val.strip()):
                            formats_seen.add("DD/MM/YYYY")
                        elif re.match(r"^\d{4}/\d{2}/\d{2}$", val.strip()):
                            formats_seen.add("YYYY/MM/DD")
                        else:
                            formats_seen.add("OTHER")
                    if len(formats_seen) > 1:
                        col_issues.append("mixed date formats")
                        issues.append(
                            {
                                "severity": "Medium",
                                "category": "Inconsistent Format",
                                "column": cname,
                                "count": len(formats_seen),
                                "details": f"Detected multiple date formats: {', '.join(sorted(formats_seen))}",
                            }
                        )
                        recommendations.append(f"Normalize '{cname}' dates to ISO YYYY-MM-DD format.")
                        penalty_points += 5.0

                # Invalid data types: mostly numeric strings mixed with invalid text
                if "id" not in clow and "date" not in clow and "email" not in clow and len(str_vals) >= 5:
                    coerced = pd.to_numeric(str_vals, errors="coerce")
                    valid_num_ratio = float(coerced.notna().mean())
                    if 0.6 <= valid_num_ratio < 1.0:
                        bad_cnt = int(coerced.isna().sum())
                        col_issues.append(f"{bad_cnt} non-numeric entries")
                        issues.append(
                            {
                                "severity": "High",
                                "category": "Invalid Data Type",
                                "column": cname,
                                "count": bad_cnt,
                                "details": f"Column is {valid_num_ratio:.0%} numeric but has {bad_cnt} invalid text value(s).",
                            }
                        )
                        recommendations.append(f"Coerce '{cname}' to numeric and review {bad_cnt} non-numeric row(s).")
                        penalty_points += 6.0

                # Unexpected categorical values (rare noise or digits in city/category/segment)
                if clow in {"city", "segment", "category", "status", "payment_method"} and len(str_vals) >= 6:
                    vc = str_vals.str.strip().str.lower().value_counts(normalize=True)
                    unexpected = [
                        val for val, pct in vc.items()
                        if (pct < 0.02 and len(str_vals) >= 50) or bool(re.search(r"unknown|invalid|\d{2,}|_", val))
                    ]
                    if unexpected:
                        col_issues.append(f"unexpected values: {', '.join(unexpected[:3])}")
                        issues.append(
                            {
                                "severity": "Medium",
                                "category": "Unexpected Categorical",
                                "column": cname,
                                "count": len(unexpected),
                                "details": f"Unexpected or rare categorical token(s): {', '.join(unexpected[:5])}",
                            }
                        )
                        recommendations.append(f"Inspect unexpected categorical values in '{cname}': {', '.join(unexpected[:3])}.")
                        penalty_points += 3.0

            # Suspicious numerical values
            if pd.api.types.is_numeric_dtype(series) and len(non_null) >= 3 and not clow.endswith("_id") and clow != "churned":
                vals = non_null.astype(float).to_numpy()
                if any(h in clow for h in NON_NEGATIVE_HINTS):
                    neg_cnt = int(np.sum(vals < 0))
                    if neg_cnt > 0:
                        col_issues.append(f"{neg_cnt} negative value(s)")
                        issues.append(
                            {
                                "severity": "High",
                                "category": "Suspicious Numerical",
                                "column": cname,
                                "count": neg_cnt,
                                "details": f"Found {neg_cnt} negative value(s) in non-negative field '{cname}'.",
                            }
                        )
                        recommendations.append(f"Replace or fix {neg_cnt} negative value(s) in '{cname}'.")
                        penalty_points += min(10.0, neg_cnt * 2.5)

                if "age" in clow:
                    implausible = int(np.sum((vals < 0) | (vals > 110)))
                    if implausible > 0:
                        col_issues.append(f"{implausible} implausible age(s)")
                        issues.append(
                            {
                                "severity": "High",
                                "category": "Suspicious Numerical",
                                "column": cname,
                                "count": implausible,
                                "details": f"Found {implausible} implausible age value(s) outside [0, 110].",
                            }
                        )
                        recommendations.append(f"Fix {implausible} implausible age value(s) in '{cname}'.")
                        penalty_points += 5.0

                # Extreme IQR outlier check (3x IQR)
                q1, q3 = np.percentile(vals, [25, 75])
                iqr = q3 - q1
                if iqr > 0:
                    lower_b = q1 - 3.0 * iqr
                    upper_b = q3 + 3.0 * iqr
                    ext_cnt = int(np.sum((vals < lower_b) | (vals > upper_b)))
                    if ext_cnt > 0:
                        col_issues.append(f"{ext_cnt} extreme outlier(s)")
                        issues.append(
                            {
                                "severity": "Low",
                                "category": "Suspicious Numerical",
                                "column": cname,
                                "count": ext_cnt,
                                "details": f"{ext_cnt} extreme value(s) outside 3x IQR [{lower_b:.2f}, {upper_b:.2f}].",
                            }
                        )

            col_rows.append(
                {
                    "column": cname,
                    "dtype": str(series.dtype),
                    "missing_count": missing_cnt,
                    "missing_pct": missing_pct,
                    "unique_values": unique_cnt,
                    "issues_detected": "; ".join(col_issues) if col_issues else "Clean",
                }
            )

        if missing_total > 0:
            recommendations.append(
                f"Impute or review {missing_total} missing cell(s) (median for numeric, mode/Unknown for categorical)."
            )

        quality_score = round(max(0.0, 100.0 - min(85.0, penalty_points)), 1)
        # Deduplicate recommendations while preserving order
        unique_recs = list(dict.fromkeys(recommendations))
        if not unique_recs:
            unique_recs = ["No critical data quality issues detected in this table."]

        return DataQualityReport(
            table_name=table_name,
            total_rows=total_rows,
            total_columns=total_cols,
            missing_values_total=missing_total,
            duplicate_rows=exact_dup_count,
            quality_score=quality_score,
            column_stats=pd.DataFrame(col_rows),
            issues=issues,
            recommendations=unique_recs,
            duplicate_preview=dup_preview,
        )

    def preview_cleaning(
        self,
        df: pd.DataFrame,
        drop_duplicates: bool = True,
        standardize_text: bool = True,
        normalize_dates: bool = True,
        fix_negative_numerics: bool = True,
        impute_missing: bool = True,
    ) -> CleaningPreview:
        """Produce a non-destructive preview of suggested data quality fixes."""
        cleaned = df.copy()
        changes: list[str] = []

        if drop_duplicates:
            before = len(cleaned)
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            removed = before - len(cleaned)
            if removed > 0:
                changes.append(f"Removed {removed} exact duplicate row(s).")

        for col in cleaned.columns:
            clow = str(col).lower()

            if standardize_text and (pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col])):
                orig = cleaned[col].copy()
                mask = cleaned[col].notna()
                cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
                if clow in {"city", "segment", "category", "status"}:
                    cleaned.loc[mask, col] = cleaned.loc[mask, col].str.title()
                changed_cnt = int((orig.fillna("") != cleaned[col].fillna("")).sum())
                if changed_cnt > 0:
                    changes.append(f"Standardized whitespace/casing in '{col}' ({changed_cnt} cell(s)).")

            if normalize_dates and "date" in clow:
                parsed = pd.to_datetime(cleaned[col], errors="coerce", format="mixed", dayfirst=False)
                valid_mask = parsed.notna()
                if valid_mask.any():
                    cleaned.loc[valid_mask, col] = parsed.loc[valid_mask].dt.strftime("%Y-%m-%d")
                    changes.append(f"Normalized date strings in '{col}' to YYYY-MM-DD.")

            if fix_negative_numerics and pd.api.types.is_numeric_dtype(cleaned[col]) and not clow.endswith("_id"):
                if any(h in clow for h in NON_NEGATIVE_HINTS):
                    neg_mask = cleaned[col] < 0
                    if neg_mask.any():
                        cnt = int(neg_mask.sum())
                        cleaned.loc[neg_mask, col] = np.nan
                        changes.append(f"Set {cnt} negative value(s) in '{col}' to NULL prior to imputation.")
                if "age" in clow:
                    bad_age = (cleaned[col] < 0) | (cleaned[col] > 110)
                    if bad_age.any():
                        cnt = int(bad_age.sum())
                        cleaned.loc[bad_age, col] = np.nan
                        changes.append(f"Cleared {cnt} implausible age value(s) in '{col}'.")

            if impute_missing and cleaned[col].isna().any():
                miss_cnt = int(cleaned[col].isna().sum())
                if pd.api.types.is_numeric_dtype(cleaned[col]) and not clow.endswith("_id"):
                    med = cleaned[col].median()
                    if pd.notna(med):
                        cleaned[col] = cleaned[col].fillna(round(float(med), 2))
                        changes.append(f"Imputed {miss_cnt} missing value(s) in '{col}' with median ({med:.2f}).")
                elif "email" not in clow and "date" not in clow and not clow.endswith("_id"):
                    mode_vals = cleaned[col].dropna().mode()
                    fill_val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Unknown"
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    changes.append(f"Imputed {miss_cnt} missing value(s) in '{col}' with '{fill_val}'.")

        if not changes:
            changes.append("No automatic modifications needed.")

        return CleaningPreview(
            original_rows=int(len(df)),
            cleaned_rows=int(len(cleaned)),
            cleaned_df=cleaned,
            changes_log=changes,
            preview_diff_df=cleaned.head(25),
        )

    @staticmethod
    def save_cleaned_copy_to_workspace(
        cleaned_df: pd.DataFrame,
        target_table_name: str,
        db_path: Path = WORKSPACE_DB_PATH,
    ) -> tuple[bool, str]:
        """Persist cleaned dataset ONLY as an explicitly approved new table in the workspace SQLite DB."""
        safe_name = sanitize_identifier(target_table_name)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            cleaned_df.to_sql(safe_name, conn, if_exists="replace", index=False)
            conn.commit()
        finally:
            conn.close()
        return True, f"Saved cleaned copy to workspace table '{safe_name}' ({len(cleaned_df)} rows). Original database remains untouched."

