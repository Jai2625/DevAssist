"""Schema-aware entity extraction for natural language database queries."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from database.schema_analyzer import SchemaSnapshot
from utils.preprocessing import normalize_number_words

# Semantic aliases mapping common business words to likely schema column/table keywords
COLUMN_SYNONYMS: dict[str, list[str]] = {
    "sales": ["total_amount", "line_total", "amount", "revenue", "price", "sales"],
    "revenue": ["total_amount", "line_total", "amount", "revenue", "price"],
    "purchases": ["total_amount", "line_total", "amount", "spend"],
    "purchase": ["total_amount", "line_total", "amount", "order_id"],
    "spend": ["total_amount", "annual_spend", "amount"],
    "spending": ["total_amount", "annual_spend", "amount"],
    "amount": ["total_amount", "line_total", "amount"],
    "price": ["unit_price", "price", "cost_price"],
    "stock": ["stock_quantity", "stock", "inventory", "qty"],
    "quantity": ["quantity", "stock_quantity", "qty"],
    "date": ["order_date", "signup_date", "created_at", "date"],
    "month": ["order_date", "signup_date", "date"],
    "monthly": ["order_date", "signup_date", "date"],
    "salary": ["salary", "wage", "compensation", "pay"],
    "tenure": ["monthly_tenure", "tenure"],
    "tickets": ["support_tickets", "tickets"],
    "churn": ["churned", "churn"],
}

TABLE_SYNONYMS: dict[str, list[str]] = {
    "purchase": ["orders", "order_items"],
    "purchases": ["orders", "order_items"],
    "bought": ["orders", "order_items"],
    "ordered": ["orders", "order_items"],
    "sales": ["orders", "order_items"],
    "revenue": ["orders", "order_items"],
    "transactions": ["orders"],
    "client": ["customers"],
    "clients": ["customers"],
    "buyer": ["customers"],
    "buyers": ["customers"],
    "item": ["order_items", "products"],
    "items": ["order_items", "products"],
    "inventory": ["products"],
    "stock": ["products"],
}


@dataclass
class ExtractedEntities:
    """Structured entities extracted from a natural language database query."""

    raw_query: str
    tables: list[str] = field(default_factory=list)
    columns: list[tuple[str, str]] = field(default_factory=list)  # (table, column)
    aggregations: list[str] = field(default_factory=list)  # SUM, AVG, COUNT, MIN, MAX
    filters: list[dict[str, Any]] = field(default_factory=list)
    group_by_time: Optional[str] = None  # "month" | "year"
    compare_months: list[str] = field(default_factory=list)
    sort_direction: Optional[str] = None  # "ASC" | "DESC"
    limit: Optional[int] = None
    anti_join: bool = False
    distinct_only: bool = False
    is_follow_up: bool = False
    unresolved_metric: Optional[str] = None


class SchemaEntityExtractor:
    """Extracts tables, columns, filters, aggregations, and modifiers against live SchemaSnapshot."""

    def extract(self, query: str, schema: SchemaSnapshot) -> ExtractedEntities:
        norm = normalize_number_words((query or "").strip())
        lower = norm.lower()
        entities = ExtractedEntities(raw_query=query)

        # Follow-up detection
        if re.match(r"^(and|also|now|only|sort|filter|limit|show top|what about)\b", lower):
            entities.is_follow_up = True

        # 1. Aggregations
        if re.search(r"\b(average|avg|mean)\b", lower):
            entities.aggregations.append("AVG")
        if re.search(r"\b(total|sum|overall|revenue|sales|purchases)\b", lower):
            entities.aggregations.append("SUM")
        if re.search(r"\b(count|how many|number of)\b", lower):
            entities.aggregations.append("COUNT")
        if re.search(r"\b(max|maximum|highest|largest|most expensive)\b", lower):
            entities.aggregations.append("MAX")
        if re.search(r"\b(min|minimum|lowest|cheapest|smallest)\b", lower):
            entities.aggregations.append("MIN")

        if re.search(r"\b(distinct|unique)\b", lower):
            entities.distinct_only = True

        # 2. Sorting & Top-N Limit
        top_match = re.search(r"\b(?:top|first|best|highest|most)\s+(\d+)\b", lower)
        bottom_match = re.search(r"\b(?:bottom|lowest|cheapest|least|last)\s+(\d+)\b", lower)
        limit_match = re.search(r"\blimit\s+(\d+)\b", lower)

        if top_match:
            entities.limit = int(top_match.group(1))
            entities.sort_direction = "DESC"
        elif bottom_match:
            entities.limit = int(bottom_match.group(1))
            entities.sort_direction = "ASC"
        elif limit_match:
            entities.limit = int(limit_match.group(1))

        if re.search(r"\b(desc|descending|highest|largest|most|top|best)\b", lower):
            entities.sort_direction = entities.sort_direction or "DESC"
        elif re.search(r"\b(asc|ascending|lowest|cheapest|smallest|least)\b", lower):
            entities.sort_direction = entities.sort_direction or "ASC"

        # 3. Anti-join ("customers who have not purchased anything", "products never ordered")
        if re.search(
            r"\b(not purchased|never purchased|never ordered|no orders|without any orders|haven't bought|zero sales|never been ordered)\b",
            lower,
        ):
            entities.anti_join = True

        # 4. Time grouping & month comparisons
        if re.search(r"\b(monthly|per month|by month|each month|month over month|over time)\b", lower):
            entities.group_by_time = "month"
        elif re.search(r"\b(yearly|per year|by year|annual)\b", lower):
            entities.group_by_time = "year"

        # Detect two months to compare (e.g., "between 2026-01 and 2026-02" or "between january and february")
        iso_months = re.findall(r"\b(20\d{2}-\d{2})\b", lower)
        if len(iso_months) >= 2:
            entities.compare_months = iso_months[:2]
        else:
            month_names = {
                "january": "01", "jan": "01", "february": "02", "feb": "02",
                "march": "03", "mar": "03", "april": "04", "apr": "04",
                "may": "05", "june": "06", "jun": "06", "july": "07", "jul": "07",
                "august": "08", "aug": "08", "september": "09", "sep": "09",
                "october": "10", "oct": "10", "november": "11", "nov": "11",
                "december": "12", "dec": "12",
            }
            found_months = [
                month_names[tok]
                for tok in re.findall(r"\b[a-z]+\b", lower)
                if tok in month_names
            ]
            if len(found_months) >= 2:
                entities.compare_months = found_months[:2]

        # 5. Match Tables in Schema
        tokens = re.findall(r"[a-z0-9_]+", lower)
        token_set = set(tokens)
        matched_tables: list[str] = []

        for tname in schema.table_names():
            tlow = tname.lower()
            singular = tlow[:-1] if tlow.endswith("s") else tlow
            twords = set(tlow.split("_"))
            if tlow in lower or singular in token_set or twords.issubset(token_set):
                matched_tables.append(tname)

        # Synonym-based table resolution
        for word in tokens:
            for cand in TABLE_SYNONYMS.get(word, []):
                for tname in schema.table_names():
                    if tname.lower() == cand and tname not in matched_tables:
                        matched_tables.append(tname)

        entities.tables = matched_tables

        # 6. Match Columns in Schema
        matched_cols: list[tuple[str, str]] = []
        search_tables = matched_tables if matched_tables else schema.table_names()

        for tname in search_tables:
            for col in schema.get_columns(tname):
                clow = col.lower()
                cwords = set(clow.split("_"))
                if clow in lower or (len(cwords) > 1 and cwords.issubset(token_set)):
                    matched_cols.append((tname, col))
                elif len(cwords) == 1 and clow in token_set:
                    matched_cols.append((tname, col))

        # Synonym-based column resolution
        for word in tokens:
            for syn_col in COLUMN_SYNONYMS.get(word, []):
                for tname in search_tables:
                    cols_lower = {c.lower(): c for c in schema.get_columns(tname)}
                    if syn_col in cols_lower:
                        pair = (tname, cols_lower[syn_col])
                        if pair not in matched_cols:
                            matched_cols.append(pair)
                        if tname not in entities.tables:
                            entities.tables.append(tname)

        # Check if user asked for an explicit domain metric not in schema (e.g., "salary")
        for protected_metric in ("salary", "wage", "compensation"):
            if protected_metric in token_set:
                has_metric = any(protected_metric in c.lower() for _, c in matched_cols)
                if not has_metric:
                    entities.unresolved_metric = protected_metric

        entities.columns = matched_cols

        # 7. Extract Value Filters
        entities.filters.extend(self._extract_filters(lower, schema, entities.tables))

        return entities

    def _extract_filters(
        self,
        lower_query: str,
        schema: SchemaSnapshot,
        candidate_tables: list[str],
    ) -> list[dict[str, Any]]:
        filters: list[dict[str, Any]] = []
        tables_to_check = candidate_tables if candidate_tables else schema.table_names()
        all_cols = {
            c.lower(): (t, c)
            for t in tables_to_check
            for c in schema.get_columns(t)
        }

        # Low stock shorthand
        if "low stock" in lower_query:
            for col_key in ("stock_quantity", "stock", "quantity"):
                if col_key in all_cols:
                    t, c = all_cols[col_key]
                    filters.append({"table": t, "column": c, "op": "<", "value": 15})
                    break

        # Churned / not churned shorthand
        if "churned" in all_cols:
            t, c = all_cols["churned"]
            if re.search(r"\b(not churned|active customers|retained)\b", lower_query):
                filters.append({"table": t, "column": c, "op": "=", "value": 0})
            elif re.search(r"\bchurned\b", lower_query) and "predict" not in lower_query:
                filters.append({"table": t, "column": c, "op": "=", "value": 1})

        # Numeric comparisons: "above 5000", "greater than 10", "below 15", "under 5000"
        num_patterns = [
            (r"\b(?:above|over|greater than|more than|>)\s+(\d+(?:\.\d+)?)\b", ">"),
            (r"\b(?:below|under|less than|<)\s+(\d+(?:\.\d+)?)\b", "<"),
        ]
        for pat, op in num_patterns:
            for m in re.finditer(pat, lower_query):
                val = float(m.group(1))
                if val.is_integer():
                    val = int(val)
                # Pick best numeric column in context
                target_col = None
                for pref in ("total_amount", "unit_price", "stock_quantity", "support_tickets", "quantity", "line_total"):
                    if pref in all_cols and any(k in lower_query for k in pref.split("_")):
                        target_col = all_cols[pref]
                        break
                if target_col is None:
                    for t in tables_to_check:
                        nums = [c for c in schema.get_numeric_columns(t) if not c.endswith("_id")]
                        if nums:
                            target_col = (t, nums[0])
                            break
                if target_col:
                    filters.append({"table": target_col[0], "column": target_col[1], "op": op, "value": val})

        # Location / city filter: "from Pune", "in Mumbai"
        loc_match = re.search(r"\b(?:from|in)\s+([a-zA-Z]{3,24})\b", lower_query)
        if loc_match:
            candidate_val = loc_match.group(1)
            ignore_loc = {
                "database", "table", "orders", "customers", "products", "total", "stock",
                "electronics", "software", "office", "accessories", "networking",
                "enterprise", "retail", "smb", "upi", "card", "netbanking", "invoice",
                "completed", "cancelled", "pending", "refunded", "2025", "2026",
            }
            if candidate_val.lower() not in ignore_loc and "city" in all_cols:
                t, c = all_cols["city"]
                filters.append({"table": t, "column": c, "op": "LIKE_LOWER", "value": candidate_val.title()})

        # Categorical keyword matching for common fields (status, segment, category, payment_method)
        known_categories = {
            "status": ["completed", "pending", "cancelled", "refunded"],
            "segment": ["enterprise", "smb", "retail"],
            "category": ["electronics", "accessories", "software", "networking", "office"],
            "payment_method": ["upi", "card", "netbanking", "invoice"],
        }
        for col_name, vals in known_categories.items():
            if col_name in all_cols:
                for v in vals:
                    if re.search(rf"\b{re.escape(v)}\b", lower_query):
                        t, c = all_cols[col_name]
                        canonical = v.upper() if v == "upi" or v == "smb" else ("NetBanking" if v == "netbanking" else v.title())
                        filters.append({"table": t, "column": c, "op": "=", "value": canonical})

        # Year filter: "placed in 2026"
        year_match = re.search(r"\bin\s+(20\d{2})\b", lower_query)
        if year_match:
            yr = year_match.group(1)
            for dcol in ("order_date", "signup_date", "date"):
                if dcol in all_cols:
                    t, c = all_cols[dcol]
                    filters.append({"table": t, "column": c, "op": "YEAR_PREFIX", "value": f"{yr}-%"})
                    break

        return filters

