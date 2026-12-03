"""Conversation context manager for multi-turn follow-up queries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from chatbot.entity_extractor import ExtractedEntities


@dataclass
class ConversationContext:
    """Tracks recent tables, filters, intent, and query outputs across assistant turns."""

    last_intent: Optional[str] = None
    last_tables: list[str] = field(default_factory=list)
    last_filters: list[dict[str, Any]] = field(default_factory=list)
    last_sql: Optional[str] = None
    last_result_df: Optional[pd.DataFrame] = None
    last_query: Optional[str] = None

    def merge_follow_up(self, intent: str, entities: ExtractedEntities) -> tuple[str, ExtractedEntities]:
        """Carry forward active table/filters when the user asks a follow-up question."""
        if not self.last_tables:
            return intent, entities

        needs_context = entities.is_follow_up or (not entities.tables and not entities.columns)
        if not needs_context:
            return intent, entities

        if not entities.tables:
            entities.tables = list(self.last_tables)

        # Preserve prior filters if user only changed sort/limit (e.g., "now show top 5")
        if not entities.filters and self.last_filters and (entities.limit or entities.sort_direction):
            entities.filters = list(self.last_filters)

        return intent, entities

    def update(
        self,
        query: str,
        intent: str,
        entities: ExtractedEntities,
        sql: Optional[str] = None,
        result_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.last_query = query
        self.last_intent = intent
        if entities.tables:
            self.last_tables = list(entities.tables)
        self.last_filters = list(entities.filters)
        if sql:
            self.last_sql = sql
        if result_df is not None and not result_df.empty:
            self.last_result_df = result_df

