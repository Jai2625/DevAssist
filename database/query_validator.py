"""SQL query validation and read-only safety guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import sqlparse

from database.schema_analyzer import SchemaSnapshot


READ_ONLY_HEADS = {"SELECT", "WITH", "EXPLAIN", "SHOW", "DESCRIBE", "DESC"}
SAFE_PRAGMA_PREFIXES = ("TABLE_INFO", "INDEX_LIST", "INDEX_INFO", "FOREIGN_KEY_LIST", "DATABASE_LIST")
BLOCKED_DESTRUCTIVE_KEYWORDS = {
    "DROP",
    "TRUNCATE",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "CREATE",
    "REPLACE",
    "GRANT",
    "REVOKE",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "MERGE",
    "CALL",
}
ALWAYS_FORBIDDEN_PATTERNS = [
    r"\bATTACH\s+DATABASE\b",
    r"\bLOAD_EXTENSION\b",
    r"\bINTO\s+OUTFILE\b",
    r"\bINTO\s+DUMPFILE\b",
    r"\bPRAGMA\s+query_only\s*=",
]


@dataclass
class ValidationResult:
    """Structured result of validating a SQL statement."""

    is_valid: bool
    statement_type: str = "UNKNOWN"
    is_read_only: bool = True
    requires_confirmation: bool = False
    reason: str = ""
    warnings: list[str] = field(default_factory=list)
    normalized_sql: str = ""


class QueryValidator:
    """Parses and validates SQL queries before execution."""

    def __init__(self, schema: Optional[SchemaSnapshot] = None) -> None:
        self.schema = schema

    def _strip_string_literals_and_comments(self, sql: str) -> str:
        """Remove comments and quoted strings before keyword scanning."""
        cleaned = sqlparse.format(sql, strip_comments=True)
        cleaned = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
        return cleaned

    def validate(
        self,
        sql: str,
        read_only_mode: bool = True,
        allow_confirmed_write: bool = False,
    ) -> ValidationResult:
        """Validate SQL syntax, safety policy, single-statement rule, and basic schema references."""
        raw = (sql or "").strip()
        if not raw:
            return ValidationResult(is_valid=False, reason="SQL query is empty.")

        for pat in ALWAYS_FORBIDDEN_PATTERNS:
            if re.search(pat, raw, flags=re.IGNORECASE):
                return ValidationResult(
                    is_valid=False,
                    is_read_only=False,
                    reason=f"Query blocked by security policy (matches forbidden pattern '{pat}').",
                )

        # Reject multi-statement stacked queries
        statements = [s for s in sqlparse.parse(raw) if str(s).strip() and str(s).strip() != ";"]
        if len(statements) == 0:
            return ValidationResult(is_valid=False, reason="No executable SQL statement detected.")
        if len(statements) > 1:
            return ValidationResult(
                is_valid=False,
                is_read_only=False,
                reason="Multiple SQL statements in one execution are blocked for security.",
            )

        stmt = statements[0]
        first_token = stmt.token_first(skip_cm=True, skip_ws=True)
        if first_token is None:
            return ValidationResult(is_valid=False, reason="Invalid SQL statement.")

        head = first_token.value.upper()
        stmt_type = stmt.get_type() or head
        stripped_code = self._strip_string_literals_and_comments(raw)
        tokens_upper = set(re.findall(r"\b[A-Z_]+\b", stripped_code.upper()))

        # Handle PRAGMA safely
        if head == "PRAGMA":
            after_pragma = stripped_code.upper().replace("PRAGMA", "", 1).strip()
            if not after_pragma.startswith(SAFE_PRAGMA_PREFIXES):
                return ValidationResult(
                    is_valid=False,
                    statement_type="PRAGMA",
                    is_read_only=False,
                    reason="Only metadata-inspection PRAGMA commands are permitted.",
                )
            return ValidationResult(
                is_valid=True,
                statement_type="PRAGMA",
                is_read_only=True,
                normalized_sql=raw.rstrip(";"),
            )

        is_read_only_stmt = (head in READ_ONLY_HEADS) and not bool(
            tokens_upper.intersection(BLOCKED_DESTRUCTIVE_KEYWORDS)
        )

        if not is_read_only_stmt:
            if read_only_mode and not allow_confirmed_write:
                return ValidationResult(
                    is_valid=False,
                    statement_type=stmt_type,
                    is_read_only=False,
                    requires_confirmation=True,
                    reason=(
                        f"Blocked non-read-only operation ({head}). "
                        "DevAssist runs in read-only mode by default; explicit confirmation is required for writes."
                    ),
                )

        # Check warnings (non-blocking quality hints)
        warnings: list[str] = []
        if re.search(r"\bSELECT\s+\*", stripped_code, flags=re.IGNORECASE):
            warnings.append("Uses SELECT *; specify explicit columns to reduce I/O.")
        if head == "SELECT" and not re.search(r"\bLIMIT\b", stripped_code, flags=re.IGNORECASE):
            warnings.append("No LIMIT clause specified; results will be capped automatically for safety.")

        # Validate table existence lightly when schema is available
        if self.schema and head in {"SELECT", "WITH"}:
            known_tables = {t.lower() for t in self.schema.table_names()}
            referenced = re.findall(
                r"\b(?:FROM|JOIN)\s+[`\"\[]?([a-zA-Z_][a-zA-Z0-9_]*)[`\"\]]?",
                stripped_code,
                flags=re.IGNORECASE,
            )
            # Exclude CTE names defined inside WITH
            cte_names = {
                m.lower()
                for m in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", stripped_code, flags=re.IGNORECASE)
            }
            missing_tables = [
                t for t in referenced if t.lower() not in known_tables and t.lower() not in cte_names
            ]
            if missing_tables:
                return ValidationResult(
                    is_valid=False,
                    statement_type=stmt_type,
                    is_read_only=is_read_only_stmt,
                    reason=f"Referenced table(s) not found in active schema: {', '.join(missing_tables)}",
                )

        return ValidationResult(
            is_valid=True,
            statement_type=stmt_type,
            is_read_only=is_read_only_stmt,
            requires_confirmation=not is_read_only_stmt,
            warnings=warnings,
            normalized_sql=raw.rstrip(";"),
        )

