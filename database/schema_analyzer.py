"""Live database schema inspection, relationship discovery, and preview utilities."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


@dataclass
class TableRelationship:
    """Directed or undirected join relationship between two tables."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    inferred: bool = False


@dataclass
class SchemaSnapshot:
    """Complete inspected schema metadata for the active database."""

    db_type: str
    tables: dict[str, dict[str, Any]] = field(default_factory=dict)
    relationships: list[TableRelationship] = field(default_factory=list)
    total_rows: int = 0

    def table_names(self) -> list[str]:
        return list(self.tables.keys())

    def get_columns(self, table_name: str) -> list[str]:
        t = self.tables.get(table_name)
        if not t:
            return []
        return [c["name"] for c in t["columns"]]

    def get_numeric_columns(self, table_name: str) -> list[str]:
        t = self.tables.get(table_name)
        if not t:
            return []
        numeric_tokens = ("INT", "REAL", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT")
        return [
            c["name"]
            for c in t["columns"]
            if any(tok in str(c["type"]).upper() for tok in numeric_tokens)
        ]

    def find_join_path(self, start_table: str, end_table: str) -> list[TableRelationship]:
        """Find shortest join path between two tables using BFS over explicit + inferred FKs."""
        if start_table == end_table:
            return []
        adj: dict[str, list[tuple[str, TableRelationship]]] = {}
        for rel in self.relationships:
            adj.setdefault(rel.from_table, []).append((rel.to_table, rel))
            rev = TableRelationship(
                from_table=rel.to_table,
                from_column=rel.to_column,
                to_table=rel.from_table,
                to_column=rel.from_column,
                inferred=rel.inferred,
            )
            adj.setdefault(rel.to_table, []).append((rel.from_table, rev))

        visited = {start_table}
        queue: deque[tuple[str, list[TableRelationship]]] = deque([(start_table, [])])
        while queue:
            curr, path = queue.popleft()
            for nxt, rel in adj.get(curr, []):
                if nxt == end_table:
                    return path + [rel]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + [rel]))
        return []


class SchemaAnalyzer:
    """Inspects SQLite and MySQL databases using SQLAlchemy Inspector."""

    def __init__(self, engine: Engine, db_type: str = "sqlite") -> None:
        self.engine = engine
        self.db_type = db_type.lower()

    def _estimate_row_count(self, table_name: str) -> int:
        safe_quoted = f'"{table_name}"' if self.db_type == "sqlite" else f"`{table_name}`"
        with self.engine.connect() as conn:
            if self.db_type == "mysql":
                try:
                    row = conn.execute(
                        text(
                            "SELECT TABLE_ROWS FROM information_schema.TABLES "
                            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :tname"
                        ),
                        {"tname": table_name},
                    ).fetchone()
                    if row and row[0] is not None and int(row[0]) > 10000:
                        return int(row[0])
                except Exception:
                    pass
            count_row = conn.execute(text(f"SELECT COUNT(*) FROM {safe_quoted}")).fetchone()
            return int(count_row[0]) if count_row else 0

    def inspect_schema(self) -> SchemaSnapshot:
        """Return full SchemaSnapshot including tables, columns, PKs, FKs, indexes, and inferred joins."""
        inspector = inspect(self.engine)
        raw_tables = inspector.get_table_names()
        table_names = [t for t in raw_tables if not t.startswith("sqlite_")]

        snapshot = SchemaSnapshot(db_type=self.db_type)
        explicit_edges: set[tuple[str, str, str, str]] = set()

        for table in table_names:
            pk_constraint = inspector.get_pk_constraint(table) or {}
            pk_cols = set(pk_constraint.get("constrained_columns") or [])
            fks = inspector.get_foreign_keys(table) or []
            indexes = inspector.get_indexes(table) or []

            indexed_cols: set[str] = set()
            for idx in indexes:
                for col_name in idx.get("column_names") or []:
                    if col_name:
                        indexed_cols.add(col_name)

            fk_lookup: dict[str, str] = {}
            for fk in fks:
                ref_table = fk.get("referred_table")
                c_cols = fk.get("constrained_columns") or []
                r_cols = fk.get("referred_columns") or []
                for c_col, r_col in zip(c_cols, r_cols):
                    if ref_table and c_col and r_col:
                        fk_lookup[c_col] = f"{ref_table}.{r_col}"
                        edge_key = (table, c_col, ref_table, r_col)
                        if edge_key not in explicit_edges:
                            explicit_edges.add(edge_key)
                            snapshot.relationships.append(
                                TableRelationship(
                                    from_table=table,
                                    from_column=c_col,
                                    to_table=ref_table,
                                    to_column=r_col,
                                    inferred=False,
                                )
                            )

            cols_info = []
            for col in inspector.get_columns(table):
                cname = col["name"]
                cols_info.append(
                    {
                        "name": cname,
                        "type": str(col.get("type", "TEXT")),
                        "nullable": bool(col.get("nullable", True)),
                        "default": col.get("default"),
                        "primary_key": cname in pk_cols,
                        "foreign_key": fk_lookup.get(cname),
                        "indexed": (cname in pk_cols) or (cname in indexed_cols),
                    }
                )

            row_count = self._estimate_row_count(table)
            snapshot.total_rows += row_count
            snapshot.tables[table] = {
                "columns": cols_info,
                "primary_keys": list(pk_cols),
                "foreign_keys": fks,
                "indexes": indexes,
                "row_count": row_count,
            }

        # Infer likely foreign keys when tables come from CSV/Excel without DDL constraints
        self._infer_missing_relationships(snapshot, explicit_edges)
        return snapshot

    def _infer_missing_relationships(
        self,
        snapshot: SchemaSnapshot,
        explicit_edges: set[tuple[str, str, str, str]],
    ) -> None:
        table_cols = {t: {c["name"] for c in meta["columns"]} for t, meta in snapshot.tables.items()}
        table_pks = {t: meta["primary_keys"] for t, meta in snapshot.tables.items()}

        for t_src, cols_src in table_cols.items():
            for col in cols_src:
                if not col.endswith("_id"):
                    continue
                for t_dst, cols_dst in table_cols.items():
                    if t_src == t_dst:
                        continue
                    dst_pks = set(table_pks.get(t_dst, []))
                    # Match if target table has matching PK or matching *_id column matching its singular name
                    singular_dst = t_dst[:-1] if t_dst.endswith("s") else t_dst
                    matches_pk = col in dst_pks
                    matches_named_id = (col == f"{singular_dst}_id" and col in cols_dst) or (
                        col in cols_dst and "id" in cols_dst and col == f"{singular_dst}_id"
                    )
                    if matches_pk or matches_named_id:
                        edge = (t_src, col, t_dst, col)
                        rev = (t_dst, col, t_src, col)
                        if edge not in explicit_edges and rev not in explicit_edges:
                            explicit_edges.add(edge)
                            snapshot.relationships.append(
                                TableRelationship(
                                    from_table=t_src,
                                    from_column=col,
                                    to_table=t_dst,
                                    to_column=col,
                                    inferred=True,
                                )
                            )

    def preview_table(self, table_name: str, limit: int = 50) -> pd.DataFrame:
        """Safely fetch preview rows for an existing verified table."""
        inspector = inspect(self.engine)
        valid_tables = set(inspector.get_table_names())
        if table_name not in valid_tables:
            raise ValueError(f"Unknown table '{table_name}'.")

        safe_limit = max(1, min(int(limit), 500))
        quoted = f'"{table_name}"' if self.db_type == "sqlite" else f"`{table_name}`"
        with self.engine.connect() as conn:
            return pd.read_sql_query(text(f"SELECT * FROM {quoted} LIMIT :lim"), conn, params={"lim": safe_limit})

