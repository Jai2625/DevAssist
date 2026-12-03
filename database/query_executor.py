"""Safe SQL query execution with timing, row limits, and audit history."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from config import MAX_QUERY_ROWS
from database.query_validator import QueryValidator, ValidationResult
from database.schema_analyzer import SchemaSnapshot


@dataclass
class ExecutionResult:
    """Structured outcome of executing a SQL query."""

    success: bool
    sql: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    row_count: int = 0
    truncated: bool = False
    execution_ms: float = 0.0
    error: Optional[str] = None
    validation: Optional[ValidationResult] = None


class QueryExecutor:
    """Validates and executes SQL queries via SQLAlchemy, recording non-sensitive execution history."""

    def __init__(
        self,
        engine: Engine,
        schema: Optional[SchemaSnapshot] = None,
        max_rows: int = MAX_QUERY_ROWS,
    ) -> None:
        self.engine = engine
        self.schema = schema
        self.max_rows = max_rows
        self.validator = QueryValidator(schema=schema)

    def execute(
        self,
        sql: str,
        params: Optional[dict[str, Any]] = None,
        read_only_mode: bool = True,
        allow_confirmed_write: bool = False,
        source: str = "SQL Studio",
        history_log: Optional[list[dict[str, Any]]] = None,
    ) -> ExecutionResult:
        """Validate and run SQL safely; append execution record to history_log if supplied."""
        validation = self.validator.validate(
            sql,
            read_only_mode=read_only_mode,
            allow_confirmed_write=allow_confirmed_write,
        )
        if not validation.is_valid:
            self._append_history(
                history_log,
                sql=sql,
                source=source,
                status="Blocked",
                rows=0,
                duration_ms=0.0,
                error=validation.reason,
            )
            return ExecutionResult(
                success=False,
                sql=sql,
                error=validation.reason,
                validation=validation,
            )

        clean_sql = validation.normalized_sql
        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                result_proxy = conn.execute(text(clean_sql), params or {})
                if result_proxy.returns_rows:
                    columns = list(result_proxy.keys())
                    fetched = result_proxy.fetchmany(self.max_rows + 1)
                    truncated = len(fetched) > self.max_rows
                    if truncated:
                        fetched = fetched[: self.max_rows]
                    df = pd.DataFrame(fetched, columns=columns)
                else:
                    conn.commit()
                    df = pd.DataFrame(
                        [{"affected_rows": result_proxy.rowcount if result_proxy.rowcount is not None else 0}]
                    )
                    truncated = False

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self._append_history(
                history_log,
                sql=clean_sql,
                source=source,
                status="Success",
                rows=len(df),
                duration_ms=elapsed_ms,
                error=None,
            )
            return ExecutionResult(
                success=True,
                sql=clean_sql,
                data=df,
                row_count=len(df),
                truncated=truncated,
                execution_ms=elapsed_ms,
                validation=validation,
            )
        except SQLAlchemyError as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            err_msg = str(exc.orig) if hasattr(exc, "orig") and exc.orig else str(exc)
            self._append_history(
                history_log,
                sql=clean_sql,
                source=source,
                status="Error",
                rows=0,
                duration_ms=elapsed_ms,
                error=err_msg,
            )
            return ExecutionResult(
                success=False,
                sql=clean_sql,
                execution_ms=elapsed_ms,
                error=f"Database execution error: {err_msg}",
                validation=validation,
            )

    @staticmethod
    def _append_history(
        history_log: Optional[list[dict[str, Any]]],
        sql: str,
        source: str,
        status: str,
        rows: int,
        duration_ms: float,
        error: Optional[str],
    ) -> None:
        if history_log is None:
            return
        history_log.insert(
            0,
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": source,
                "status": status,
                "rows": rows,
                "duration_ms": duration_ms,
                "sql": sql,
                "error": error or "",
            },
        )
        if len(history_log) > 100:
            del history_log[100:]

