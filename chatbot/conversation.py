"""High-level conversation coordinator for the DevAssist Assistant UI."""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.engine import Engine

from chatbot.context_manager import ConversationContext
from chatbot.task_router import AssistantResponse, TaskRouter
from database.schema_analyzer import SchemaSnapshot


class ConversationManager:
    """Coordinates user turns, TaskRouter execution, and conversation state."""

    def __init__(self, router: Optional[TaskRouter] = None) -> None:
        self.router = router or TaskRouter()

    def process_turn(
        self,
        user_query: str,
        engine: Engine,
        schema: SchemaSnapshot,
        context: ConversationContext,
        read_only_mode: bool = True,
        history_log: Optional[list[dict[str, Any]]] = None,
    ) -> AssistantResponse:
        return self.router.handle_query(
            user_query=user_query,
            engine=engine,
            schema=schema,
            context=context,
            read_only_mode=read_only_mode,
            history_log=history_log,
        )

