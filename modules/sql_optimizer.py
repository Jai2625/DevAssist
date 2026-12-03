"""SQL Performance Advisor: execution plan inspection, anti-pattern detection, and benchmarking."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.query_validator import QueryValidator
from database.schema_analyzer import SchemaSnapshot


@dataclass
class SQLOptimizationReport:
    """Advisory report from analyzing a SQL query and its execution plan."""

    success: bool
    original_sql: str
    explain_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: list[dict[str, str]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    suggested_index_ddl: list[str] = field(default_factory=list)
    optimized_sql: Optional[str] = None
    original_ms: Optional[float] = None
    optimized_ms: Optional[float] = None
    speedup_pct: Optional[float] = None
    error: Optional[str] = None


class SQLPerformanceAdvisor:
    """Analyzes EXPLAIN plans and SQL structure without applying schema changes automatically."""

    def __init__(self, engine: Engine, schema: SchemaSnapshot) -> None:
        self.engine = engine
        self.schema = schema
        self.validator = QueryValidator(schema=schema)

    def _benchmark_query(self, sql: str, runs: int = 3) -> float:
        timings: list[float] = []
        clean_sql = sql.strip().rstrip(";")
        with self.engine.connect() as conn:
            for _ in range(runs):
                t0 = time.perf_counter()
                res = conn.execute(text(clean_sql))
                res.fetchmany(1000)
                timings.append((time.perf_counter() - t0) * 1000.0)
        return round(sum(timings) / max(len(timings), 1), 3)

    def analyze(self, sql: str, benchmark: bool = True) -> SQLOptimizationReport:
        val = self.validator.validate(sql, read_only_mode=True)
        if not val.is_valid:
            return SQLOptimizationReport(
                success=False,
                original_sql=sql,
                error=val.reason,
            )

        clean_sql = val.normalized_sql
        if val.statement_type not in {"SELECT", "UNKNOWN"} and not clean_sql.upper().startswith(("SELECT", "WITH")):
            return SQLOptimizationReport(
                success=False,
                original_sql=sql,
                error="SQL Performance Advisor analyzes SELECT / WITH queries only.",
            )

        db_type = self.schema.db_type
        explain_prefix = "EXPLAIN" if db_type == "mysql" else "EXPLAIN QUERY PLAN"

        try:
            with self.engine.connect() as conn:
                explain_df = pd.read_sql_query(text(f"{explain_prefix} {clean_sql}"), conn)
        except Exception as exc:
            return SQLOptimizationReport(
                success=False,
                original_sql=sql,
                error=f"Failed to run {explain_prefix}: {exc}",
            )

        issues: list[dict[str, str]] = []
        recommendations: list[str] = []
        suggested_ddl: list[str] = []

        # 1. Inspect EXPLAIN plan for full table scans & temporary B-trees
        if db_type == "sqlite" and "detail" in explain_df.columns:
            for detail in explain_df["detail"].astype(str):
                if detail.startswith("SCAN "):
                    tbl_match = re.match(r"SCAN\s+([a-zA-Z0-9_]+)", detail)
                    tname = tbl_match.group(1) if tbl_match else "table"
                    issues.append(
                        {
                            "severity": "High",
                            "category": "Full Table Scan",
                            "detail": f"SQLite plan performs full table scan: '{detail}'.",
                        }
                    )
                    recommendations.append(
                        f"Add selective WHERE filters or an index on filter/join columns of '{tname}'."
                    )
                if "USE TEMP B-TREE" in detail.upper():
                    issues.append(
                        {
                            "severity": "Medium",
                            "category": "Temp B-Tree Sort/Group",
                            "detail": f"Sorting/grouping uses temporary B-Tree: '{detail}'.",
                        }
                    )
                    recommendations.append("Consider indexing the ORDER BY / GROUP BY column(s) to avoid temp sorting.")
        elif db_type == "mysql":
            for _, row in explain_df.iterrows():
                scan_type = str(row.get("type", "")).upper()
                tname = str(row.get("table", "table"))
                extra = str(row.get("Extra", ""))
                if scan_type == "ALL":
                    issues.append(
                        {
                            "severity": "High",
                            "category": "Full Table Scan",
                            "detail": f"MySQL EXPLAIN shows type=ALL on '{tname}' (~{row.get('rows', '?')} rows).",
                        }
                    )
                    recommendations.append(f"Review WHERE/JOIN predicates on '{tname}' and create an appropriate index.")
                if "Using filesort" in extra or "Using temporary" in extra:
                    issues.append(
                        {
                            "severity": "Medium",
                            "category": "Filesort / Temp Table",
                            "detail": f"MySQL Extra='{extra}' on '{tname}'.",
                        }
                    )

        # 2. Check SELECT *
        has_select_star = bool(re.search(r"\bSELECT\s+\*(?:\s|,|$)", clean_sql, flags=re.IGNORECASE))
        if has_select_star:
            issues.append(
                {
                    "severity": "Medium",
                    "category": "Unnecessary SELECT *",
                    "detail": "Query uses SELECT *, fetching all columns even if only a subset is needed.",
                }
            )
            recommendations.append("Replace SELECT * with explicit column names to reduce I/O and network transfer.")

        # 3. Check missing LIMIT on SELECT
        has_limit = bool(re.search(r"\bLIMIT\s+\d+", clean_sql, flags=re.IGNORECASE))
        has_agg = bool(re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", clean_sql, flags=re.IGNORECASE))
        if not has_limit and not has_agg:
            issues.append(
                {
                    "severity": "Low",
                    "category": "Unbounded Result Set",
                    "detail": "No LIMIT clause detected on non-aggregated SELECT.",
                }
            )
            recommendations.append("Add a LIMIT clause when previewing or paginating large tables.")

        # 4. Check leading-wildcard LIKE and non-SARGable functions in WHERE
        if re.search(r"\bLIKE\s+['\"]%", clean_sql, flags=re.IGNORECASE):
            issues.append(
                {
                    "severity": "Medium",
                    "category": "Inefficient Filtering",
                    "detail": "Leading wildcard LIKE '%...' prevents B-Tree index usage.",
                }
            )
            recommendations.append("Avoid leading '%' in LIKE patterns or use prefix matching / full-text search.")

        if re.search(r"\b(?:LOWER|UPPER|YEAR|STRFTIME|DATE_FORMAT)\s*\([^)]+\)\s*=", clean_sql, flags=re.IGNORECASE):
            issues.append(
                {
                    "severity": "Medium",
                    "category": "Non-SARGable Predicate",
                    "detail": "Wrapping a column in a function inside WHERE disables standard index lookups.",
                }
            )
            recommendations.append("Rewrite function-wrapped date/text predicates into SARGable range conditions (>= AND <).")

        # 5. Inspect referenced tables & check unindexed WHERE/JOIN columns
        referenced_tables = re.findall(
            r"\b(?:FROM|JOIN)\s+[`\"\[]?([a-zA-Z_][a-zA-Z0-9_]*)[`\"\]]?",
            clean_sql,
            flags=re.IGNORECASE,
        )
        valid_refs = [t for t in referenced_tables if t in self.schema.tables]
        if len(valid_refs) >= 2:
            # Check join columns for missing indexes
            join_cols = re.findall(
                r"\bON\s+[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?\.[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?\s*=\s*[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?\.[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?",
                clean_sql,
                flags=re.IGNORECASE,
            )
            for t1, c1, t2, c2 in join_cols:
                for jt, jc in ((t1, c1), (t2, c2)):
                    if jt in self.schema.tables:
                        col_meta = next((c for c in self.schema.tables[jt]["columns"] if c["name"] == jc), None)
                        if col_meta and not col_meta["indexed"]:
                            issues.append(
                                {
                                    "severity": "High",
                                    "category": "Unindexed JOIN Key",
                                    "detail": f"JOIN column '{jt}.{jc}' has no index, risking nested-loop full scans.",
                                }
                            )
                            ddl = f"CREATE INDEX idx_{jt}_{jc} ON {jt}({jc});"
                            suggested_ddl.append(ddl)
                            recommendations.append(f"Advisory DDL (not applied): {ddl}")

        # Check WHERE equality/range columns without indexes
        where_part = clean_sql.split("WHERE", 1)[1] if "WHERE" in clean_sql.upper() else ""
        if where_part and valid_refs:
            for t in valid_refs:
                for col_meta in self.schema.tables[t]["columns"]:
                    cname = col_meta["name"]
                    if re.search(rf"\b{re.escape(cname)}\b", where_part) and not col_meta["indexed"]:
                        ddl = f"CREATE INDEX idx_{t}_{cname} ON {t}({cname});"
                        if ddl not in suggested_ddl:
                            suggested_ddl.append(ddl)
                            issues.append(
                                {
                                    "severity": "Medium",
                                    "category": "Missing Filter Index",
                                    "detail": f"Filter column '{t}.{cname}' is not indexed.",
                                }
                            )
                            recommendations.append(f"Advisory DDL (not applied): {ddl}")

        # 6. Build rewritten optimized SQL candidate when improvements apply
        optimized_sql = self._build_rewritten_sql(clean_sql, valid_refs)
        orig_ms: Optional[float] = None
        opt_ms: Optional[float] = None
        speedup: Optional[float] = None

        if benchmark:
            orig_ms = self._benchmark_query(clean_sql)
            if optimized_sql and optimized_sql != clean_sql:
                try:
                    opt_ms = self._benchmark_query(optimized_sql)
                    if orig_ms > 0:
                        speedup = round(((orig_ms - opt_ms) / orig_ms) * 100.0, 1)
                except Exception:
                    optimized_sql = None

        if not recommendations:
            recommendations.append("Query structure and execution plan look healthy with no major bottlenecks detected.")

        return SQLOptimizationReport(
            success=True,
            original_sql=clean_sql,
            explain_df=explain_df,
            issues=issues,
            recommendations=list(dict.fromkeys(recommendations)),
            suggested_index_ddl=suggested_ddl,
            optimized_sql=optimized_sql if optimized_sql != clean_sql else None,
            original_ms=orig_ms,
            optimized_ms=opt_ms,
            speedup_pct=speedup,
        )

    def _build_rewritten_sql(self, sql: str, valid_refs: list[str]) -> Optional[str]:
        rewritten = sql.strip().rstrip(";")
        changed = False

        # Replace single-table SELECT * with explicit column projection (capped cleanly at first 8 cols if wide)
        if re.match(r"^SELECT\s+\*\s+FROM\b", rewritten, flags=re.IGNORECASE) and len(valid_refs) == 1:
            t = valid_refs[0]
            cols = self.schema.get_columns(t)
            if cols:
                q = f"`{t}`" if self.schema.db_type == "mysql" else f'"{t}"'
                qc = [f"`{c}`" if self.schema.db_type == "mysql" else f'"{c}"' for c in cols[:8]]
                col_list = ", ".join(f"{q}.{c}" for c in qc)
                rewritten = re.sub(r"^SELECT\s+\*\s+FROM\b", f"SELECT {col_list} FROM", rewritten, count=1, flags=re.IGNORECASE)
                changed = True

        # Rewrite strftime('%Y', col) = '2026' -> SARGable range
        m = re.search(
            r"strftime\s*\(\s*'%Y'\s*,\s*([a-zA-Z0-9_.\"`]+)\s*\)\s*=\s*'(\d{4})'",
            rewritten,
            flags=re.IGNORECASE,
        )
        if m:
            col_expr, yr = m.group(1), int(m.group(2))
            replacement = f"({col_expr} >= '{yr}-01-01' AND {col_expr} < '{yr + 1}-01-01')"
            rewritten = rewritten[: m.start()] + replacement + rewritten[m.end() :]
            changed = True

        # Add LIMIT 100 if unbounded non-aggregated SELECT
        has_limit = bool(re.search(r"\bLIMIT\s+\d+", rewritten, flags=re.IGNORECASE))
        has_agg = bool(re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", rewritten, flags=re.IGNORECASE))
        if not has_limit and not has_agg and rewritten.upper().startswith("SELECT"):
            rewritten = f"{rewritten} LIMIT 100"
            changed = True

        return rewritten if changed else None

