"""Schema-aware SQL generator supporting SQLite and MySQL dialects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from chatbot.entity_extractor import ExtractedEntities
from database.schema_analyzer import SchemaSnapshot


@dataclass
class GeneratedSQL:
    """Output of schema-aware SQL generation."""

    is_supported: bool
    sql: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
    clarification: str = ""
    suggested_chart: Optional[str] = None  # "bar" | "line" | "pie" | None
    x_col: Optional[str] = None
    y_col: Optional[str] = None


class SchemaAwareSQLGenerator:
    """Generates parameterized, dialect-aware SQL from classified intent & extracted entities."""

    def generate(
        self,
        intent: str,
        entities: ExtractedEntities,
        schema: SchemaSnapshot,
    ) -> GeneratedSQL:
        if not schema.table_names():
            return GeneratedSQL(
                is_supported=False,
                clarification="No database tables are available. Upload a CSV/Excel file or connect to a database first.",
            )

        if entities.unresolved_metric:
            available_nums = [
                f"{t}.{c}" for t in schema.table_names() for c in schema.get_numeric_columns(t) if not c.endswith("_id")
            ]
            return GeneratedSQL(
                is_supported=False,
                clarification=(
                    f"The active database does not contain a '{entities.unresolved_metric}' column. "
                    f"Available numerical columns: {', '.join(available_nums[:10]) or 'None'}."
                ),
            )

        # Anti-join: e.g., "customers who have not purchased anything" / "products never ordered"
        if entities.anti_join:
            return self._build_anti_join(entities, schema)

        # Month-to-month comparison: e.g., "compare sales between two months"
        if entities.compare_months or (
            "compare" in entities.raw_query.lower() and "month" in entities.raw_query.lower()
        ):
            return self._build_month_comparison(entities, schema)

        # Time-series monthly/yearly grouping
        if entities.group_by_time:
            return self._build_time_series(entities, schema)

        # Route by intent
        if intent == "COUNT":
            return self._build_count(entities, schema)
        if intent == "AGGREGATION":
            return self._build_aggregation(entities, schema)
        if intent == "GROUP_BY":
            return self._build_group_by(entities, schema)
        if intent == "SORTING":
            return self._build_sorting(entities, schema)
        if intent == "JOIN":
            return self._build_join_query(entities, schema)
        if intent in {"SELECT", "FILTER"}:
            return self._build_select_or_filter(entities, schema)

        return GeneratedSQL(
            is_supported=False,
            clarification=(
                "I could not map that request unambiguously to a SQL operation. "
                "Try referencing a specific table or metric (e.g., 'Show top 5 products by sales' or 'Count orders by status')."
            ),
        )

    def _quote(self, ident: str, db_type: str) -> str:
        return f"`{ident}`" if db_type == "mysql" else f'"{ident}"'

    def _pick_primary_table(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> str:
        if entities.tables:
            return entities.tables[0]
        if entities.columns:
            return entities.columns[0][0]
        if entities.filters:
            return entities.filters[0]["table"]
        return schema.table_names()[0]

    def _pick_metric_column(
        self,
        entities: ExtractedEntities,
        schema: SchemaSnapshot,
        preferred_tables: list[str],
    ) -> Optional[tuple[str, str]]:
        # Prioritize explicitly matched non-ID numeric columns
        for t, c in entities.columns:
            if c in schema.get_numeric_columns(t) and not c.endswith("_id"):
                return (t, c)
        for t in preferred_tables:
            for pref in ("total_amount", "line_total", "unit_price", "annual_spend", "stock_quantity", "quantity"):
                if pref in schema.get_columns(t):
                    return (t, pref)
            nums = [c for c in schema.get_numeric_columns(t) if not c.endswith("_id")]
            if nums:
                return (t, nums[0])
        return None

    def _build_where_clause(
        self,
        filters: list[dict[str, Any]],
        db_type: str,
        valid_tables: set[str],
    ) -> tuple[str, dict[str, Any]]:
        clauses: list[str] = []
        params: dict[str, Any] = {}
        for idx, f in enumerate(filters):
            t, c, op, val = f["table"], f["column"], f["op"], f["value"]
            if t not in valid_tables:
                continue
            qt = f"{self._quote(t, db_type)}.{self._quote(c, db_type)}"
            pname = f"p_{idx}"
            if op == "LIKE_LOWER":
                clauses.append(f"LOWER(TRIM({qt})) = LOWER(:{pname})")
                params[pname] = str(val)
            elif op == "YEAR_PREFIX":
                clauses.append(f"CAST({qt} AS CHAR) LIKE :{pname}" if db_type == "mysql" else f"{qt} LIKE :{pname}")
                params[pname] = str(val)
            else:
                clauses.append(f"{qt} {op} :{pname}")
                params[pname] = val
        if not clauses:
            return "", {}
        return "WHERE " + " AND ".join(clauses), params

    def _build_join_chain(
        self,
        base_table: str,
        target_tables: list[str],
        schema: SchemaSnapshot,
    ) -> tuple[str, set[str]]:
        db_type = schema.db_type
        joined: set[str] = {base_table}
        join_clauses: list[str] = []

        for target in target_tables:
            if target in joined:
                continue
            path = schema.find_join_path(base_table, target)
            if not path:
                continue
            for edge in path:
                if edge.to_table in joined:
                    continue
                lt = self._quote(edge.from_table, db_type)
                lc = self._quote(edge.from_column, db_type)
                rt = self._quote(edge.to_table, db_type)
                rc = self._quote(edge.to_column, db_type)
                join_clauses.append(f"INNER JOIN {rt} ON {lt}.{lc} = {rt}.{rc}")
                joined.add(edge.to_table)

        return " ".join(join_clauses), joined

    def _build_select_or_filter(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        base = self._pick_primary_table(entities, schema)
        join_sql, joined_tables = self._build_join_chain(base, entities.tables, schema)
        where_sql, params = self._build_where_clause(entities.filters, db, joined_tables)

        cols = schema.get_columns(base)
        select_cols = ", ".join(f"{self._quote(base, db)}.{self._quote(c, db)}" for c in cols)
        limit = entities.limit or 100
        sql = f"SELECT {select_cols} FROM {self._quote(base, db)} {join_sql} {where_sql} LIMIT {limit}"
        sql = " ".join(sql.split())
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            params=params,
            explanation=f"Retrieved rows from '{base}'" + (f" with {len(params)} filter(s)." if params else "."),
        )

    def _build_count(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        base = self._pick_primary_table(entities, schema)
        join_sql, joined_tables = self._build_join_chain(base, entities.tables, schema)
        where_sql, params = self._build_where_clause(entities.filters, db, joined_tables)

        if entities.distinct_only and entities.columns:
            t, c = entities.columns[0]
            if t in joined_tables:
                expr = f"COUNT(DISTINCT {self._quote(t, db)}.{self._quote(c, db)}) AS distinct_count"
            else:
                expr = "COUNT(*) AS total_count"
        else:
            expr = "COUNT(*) AS total_count"

        sql = " ".join(f"SELECT {expr} FROM {self._quote(base, db)} {join_sql} {where_sql}".split())
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            params=params,
            explanation=f"Counted matching records in '{base}'.",
        )

    def _build_aggregation(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        base = self._pick_primary_table(entities, schema)
        agg = entities.aggregations[0] if entities.aggregations else "SUM"
        if agg == "COUNT":
            return self._build_count(entities, schema)

        metric = self._pick_metric_column(entities, schema, entities.tables or [base])
        if not metric:
            return GeneratedSQL(
                is_supported=False,
                clarification=f"No suitable numerical column found in '{base}' for {agg} aggregation.",
            )
        m_table, m_col = metric
        join_sql, joined_tables = self._build_join_chain(m_table, entities.tables, schema)
        where_sql, params = self._build_where_clause(entities.filters, db, joined_tables)
        alias = f"{agg.lower()}_{m_col}"
        qt_col = f"{self._quote(m_table, db)}.{self._quote(m_col, db)}"
        sql = " ".join(
            f"SELECT ROUND({agg}({qt_col}), 2) AS {alias}, COUNT(*) AS record_count "
            f"FROM {self._quote(m_table, db)} {join_sql} {where_sql}".split()
        )
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            params=params,
            explanation=f"Computed {agg}({m_table}.{m_col}).",
        )

    def _build_group_by(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        # Identify dimension column (categorical/text) and metric column
        dim_pair: Optional[tuple[str, str]] = None
        for t, c in entities.columns:
            if c not in schema.get_numeric_columns(t) and "date" not in c.lower():
                dim_pair = (t, c)
                break
        if dim_pair is None:
            for t in (entities.tables or schema.table_names()):
                for pref in ("category", "city", "segment", "status", "payment_method", "supplier"):
                    if pref in schema.get_columns(t):
                        dim_pair = (t, pref)
                        break
                if dim_pair:
                    break

        if dim_pair is None:
            return GeneratedSQL(
                is_supported=False,
                clarification="Please specify which column or category to group by (e.g., city, category, status, segment).",
            )

        dim_t, dim_c = dim_pair
        metric = self._pick_metric_column(entities, schema, entities.tables or [dim_t])
        agg = entities.aggregations[0] if entities.aggregations else ("SUM" if metric else "COUNT")

        base = dim_t
        targets = list(dict.fromkeys(entities.tables + ([metric[0]] if metric else [])))
        join_sql, joined_tables = self._build_join_chain(base, targets, schema)
        where_sql, params = self._build_where_clause(entities.filters, db, joined_tables)

        q_dim = f"{self._quote(dim_t, db)}.{self._quote(dim_c, db)}"
        if metric and metric[0] in joined_tables and agg != "COUNT":
            q_met = f"{self._quote(metric[0], db)}.{self._quote(metric[1], db)}"
            agg_expr = f"ROUND({agg}({q_met}), 2) AS total_{metric[1]}"
            y_alias = f"total_{metric[1]}"
        else:
            agg_expr = "COUNT(*) AS record_count"
            y_alias = "record_count"

        order_dir = entities.sort_direction or "DESC"
        limit = entities.limit or 50
        sql = " ".join(
            f"SELECT {q_dim} AS {dim_c}, {agg_expr}, COUNT(*) AS orders_or_rows "
            f"FROM {self._quote(base, db)} {join_sql} {where_sql} "
            f"GROUP BY {q_dim} ORDER BY {y_alias} {order_dir} LIMIT {limit}".split()
        )
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            params=params,
            explanation=f"Aggregated {y_alias} grouped by {dim_t}.{dim_c}.",
            suggested_chart="bar",
            x_col=dim_c,
            y_col=y_alias,
        )

    def _build_sorting(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        q_lower = entities.raw_query.lower()

        # Check if ranking entities (e.g. top 10 customers by purchases, top 5 products by sales)
        entity_table = None
        for t in schema.table_names():
            tlow = t.lower()
            singular = tlow[:-1] if tlow.endswith("s") else tlow
            if tlow in q_lower or singular in q_lower:
                entity_table = t
                break

        metric = self._pick_metric_column(entities, schema, entities.tables or schema.table_names())
        direction = entities.sort_direction or "DESC"
        limit = entities.limit or 10

        # Case 1: Ranked entity aggregation across related tables (e.g. top 10 customers by total purchases)
        if entity_table and metric and (
            entity_table != metric[0] or any(w in q_lower for w in ("total", "sales", "purchases", "revenue", "count"))
        ):
            m_table, m_col = metric
            join_sql, joined_tables = self._build_join_chain(entity_table, [m_table], schema)
            if m_table in joined_tables or entity_table == m_table:
                pk_cols = schema.tables[entity_table]["primary_keys"]
                id_col = pk_cols[0] if pk_cols else schema.get_columns(entity_table)[0]
                name_candidates = [
                    c for c in schema.get_columns(entity_table)
                    if any(k in c.lower() for k in ("name", "title", "email", "city", "category"))
                ]
                disp_col = name_candidates[0] if name_candidates else id_col

                q_id = f"{self._quote(entity_table, db)}.{self._quote(id_col, db)}"
                q_disp = f"{self._quote(entity_table, db)}.{self._quote(disp_col, db)}"
                q_met = f"{self._quote(m_table, db)}.{self._quote(m_col, db)}"
                where_sql, params = self._build_where_clause(entities.filters, db, joined_tables)
                y_alias = f"total_{m_col}"

                group_cols = q_id if id_col == disp_col else f"{q_id}, {q_disp}"
                select_head = q_disp if id_col == disp_col else f"{q_id}, {q_disp}"
                sql = " ".join(
                    f"SELECT {select_head}, ROUND(SUM({q_met}), 2) AS {y_alias}, COUNT(*) AS tx_count "
                    f"FROM {self._quote(entity_table, db)} {join_sql} {where_sql} "
                    f"GROUP BY {group_cols} ORDER BY {y_alias} {direction} LIMIT {limit}".split()
                )
                return GeneratedSQL(
                    is_supported=True,
                    sql=sql,
                    params=params,
                    explanation=f"Ranked top {limit} '{entity_table}' records by SUM({m_table}.{m_col}).",
                    suggested_chart="bar",
                    x_col=disp_col,
                    y_col=y_alias,
                )

        # Case 2: Direct table sorting (e.g. sort products by price descending)
        base = entity_table or self._pick_primary_table(entities, schema)
        sort_col = metric[1] if (metric and metric[0] == base) else None
        if not sort_col:
            nums = [c for c in schema.get_numeric_columns(base) if not c.endswith("_id")]
            sort_col = nums[0] if nums else schema.get_columns(base)[0]

        where_sql, params = self._build_where_clause(entities.filters, db, {base})
        sql = " ".join(
            f"SELECT * FROM {self._quote(base, db)} {where_sql} "
            f"ORDER BY {self._quote(base, db)}.{self._quote(sort_col, db)} {direction} LIMIT {limit}".split()
        )
        name_col = next((c for c in schema.get_columns(base) if "name" in c.lower()), sort_col)
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            params=params,
            explanation=f"Sorted '{base}' by {sort_col} {direction} (limit {limit}).",
            suggested_chart="bar" if limit <= 25 and name_col != sort_col else None,
            x_col=name_col if name_col != sort_col else None,
            y_col=sort_col if name_col != sort_col else None,
        )

    def _build_join_query(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        if len(entities.tables) >= 2:
            base = entities.tables[0]
            join_sql, joined_tables = self._build_join_chain(base, entities.tables[1:], schema)
            if join_sql:
                db = schema.db_type
                where_sql, params = self._build_where_clause(entities.filters, db, joined_tables)
                # Build readable projection from joined tables (max 4 cols per table)
                proj: list[str] = []
                for t in list(dict.fromkeys(entities.tables)):
                    if t in joined_tables:
                        for c in schema.get_columns(t)[:4]:
                            proj.append(f"{self._quote(t, db)}.{self._quote(c, db)}")
                limit = entities.limit or 100
                sql = " ".join(
                    f"SELECT {', '.join(proj)} FROM {self._quote(base, db)} {join_sql} {where_sql} LIMIT {limit}".split()
                )
                return GeneratedSQL(
                    is_supported=True,
                    sql=sql,
                    params=params,
                    explanation=f"Joined {', '.join(sorted(joined_tables))} via schema relationship.",
                )
        return self._build_sorting(entities, schema) if entities.limit else self._build_group_by(entities, schema)

    def _build_anti_join(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        tables = entities.tables
        left_table = tables[0] if tables else "customers"
        if left_table not in schema.table_names():
            left_table = schema.table_names()[0]

        right_table = next((t for t in tables[1:] if t != left_table), None)
        if not right_table:
            # Find any related child table via schema relationships
            for rel in schema.relationships:
                if rel.to_table == left_table:
                    right_table = rel.from_table
                    break
                if rel.from_table == left_table and "order" in rel.to_table.lower():
                    right_table = rel.to_table
                    break

        if not right_table:
            return GeneratedSQL(
                is_supported=False,
                clarification=f"Could not find a related table to check unmatched records for '{left_table}'.",
            )

        path = schema.find_join_path(left_table, right_table)
        if not path:
            return GeneratedSQL(
                is_supported=False,
                clarification=f"No relationship found between '{left_table}' and '{right_table}'.",
            )

        edge = path[0]
        q_l = self._quote(edge.from_table, db)
        q_lc = self._quote(edge.from_column, db)
        q_r = self._quote(edge.to_table, db)
        q_rc = self._quote(edge.to_column, db)
        left_cols = ", ".join(f"{q_l}.{self._quote(c, db)}" for c in schema.get_columns(left_table)[:6])

        sql = " ".join(
            f"SELECT {left_cols} FROM {q_l} LEFT JOIN {q_r} ON {q_l}.{q_lc} = {q_r}.{q_rc} "
            f"WHERE {q_r}.{q_rc} IS NULL LIMIT 200".split()
        )
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            explanation=f"Found '{left_table}' records with no matching rows in '{right_table}' using LEFT JOIN anti-join.",
        )

    def _build_time_series(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        date_pair: Optional[tuple[str, str]] = None
        for t in (entities.tables or schema.table_names()):
            for c in schema.get_columns(t):
                if "date" in c.lower():
                    date_pair = (t, c)
                    break
            if date_pair:
                break

        if not date_pair:
            return GeneratedSQL(
                is_supported=False,
                clarification="No date column found in the active schema for time-series grouping.",
            )

        d_table, d_col = date_pair
        metric = self._pick_metric_column(entities, schema, [d_table] + entities.tables)
        q_d = f"{self._quote(d_table, db)}.{self._quote(d_col, db)}"

        if entities.group_by_time == "year":
            period_expr = f"DATE_FORMAT({q_d}, '%Y')" if db == "mysql" else f"strftime('%Y', {q_d})"
            period_alias = "year"
        else:
            period_expr = f"DATE_FORMAT({q_d}, '%Y-%m')" if db == "mysql" else f"strftime('%Y-%m', {q_d})"
            period_alias = "month"

        where_sql, params = self._build_where_clause(entities.filters, db, {d_table})
        if metric and metric[0] == d_table:
            q_m = f"{self._quote(metric[0], db)}.{self._quote(metric[1], db)}"
            agg_expr = f"ROUND(SUM({q_m}), 2) AS total_{metric[1]}"
            y_alias = f"total_{metric[1]}"
        else:
            agg_expr = "COUNT(*) AS record_count"
            y_alias = "record_count"

        sql = " ".join(
            f"SELECT {period_expr} AS {period_alias}, {agg_expr}, COUNT(*) AS order_count "
            f"FROM {self._quote(d_table, db)} {where_sql} "
            f"GROUP BY {period_alias} ORDER BY {period_alias} ASC".split()
        )
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            params=params,
            explanation=f"Aggregated {y_alias} by {period_alias} from '{d_table}.{d_col}'.",
            suggested_chart="line",
            x_col=period_alias,
            y_col=y_alias,
        )

    def _build_month_comparison(self, entities: ExtractedEntities, schema: SchemaSnapshot) -> GeneratedSQL:
        db = schema.db_type
        date_pair: Optional[tuple[str, str]] = None
        for t in (entities.tables or schema.table_names()):
            for c in schema.get_columns(t):
                if "date" in c.lower():
                    date_pair = (t, c)
                    break
            if date_pair:
                break
        if not date_pair:
            return GeneratedSQL(
                is_supported=False,
                clarification="No date column found to compare sales across months.",
            )

        d_table, d_col = date_pair
        metric = self._pick_metric_column(entities, schema, [d_table] + entities.tables)
        q_d = f"{self._quote(d_table, db)}.{self._quote(d_col, db)}"
        period_expr = f"DATE_FORMAT({q_d}, '%Y-%m')" if db == "mysql" else f"strftime('%Y-%m', {q_d})"

        if metric and metric[0] == d_table:
            q_m = f"{self._quote(metric[0], db)}.{self._quote(metric[1], db)}"
            agg_expr = f"ROUND(SUM({q_m}), 2) AS total_sales"
        else:
            agg_expr = "COUNT(*) AS total_sales"

        months = entities.compare_months
        if len(months) == 2 and len(months[0]) == 7 and len(months[1]) == 7:
            sql = " ".join(
                f"SELECT {period_expr} AS month, {agg_expr}, COUNT(*) AS order_count "
                f"FROM {self._quote(d_table, db)} "
                f"WHERE {period_expr} IN (:m1, :m2) "
                f"GROUP BY month ORDER BY month ASC".split()
            )
            return GeneratedSQL(
                is_supported=True,
                sql=sql,
                params={"m1": months[0], "m2": months[1]},
                explanation=f"Compared sales between {months[0]} and {months[1]}.",
                suggested_chart="bar",
                x_col="month",
                y_col="total_sales",
            )

        # Default: compare the two most recent months in the dataset
        sql = " ".join(
            f"SELECT {period_expr} AS month, {agg_expr}, COUNT(*) AS order_count "
            f"FROM {self._quote(d_table, db)} "
            f"GROUP BY month ORDER BY month DESC LIMIT 2".split()
        )
        return GeneratedSQL(
            is_supported=True,
            sql=sql,
            explanation="Compared sales for the two most recent months available in the database.",
            suggested_chart="bar",
            x_col="month",
            y_col="total_sales",
        )

