"""Database connection management via SQLAlchemy for SQLite and MySQL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import SQLAlchemyError

from config import DEFAULT_READ_ONLY, SAMPLE_DB_PATH


@dataclass
class ConnectionProfile:
    """Password-safe metadata representing the active database connection."""

    db_type: str  # "sqlite" or "mysql"
    label: str
    database_name: str
    host: Optional[str] = None
    port: Optional[int] = None
    username: Optional[str] = None
    sqlite_path: Optional[str] = None
    read_only: bool = DEFAULT_READ_ONLY
    connected: bool = False


class DatabaseConnectionManager:
    """Manages SQLAlchemy engines, read-only guards, and graceful connection handling."""

    def __init__(self) -> None:
        self.engine: Optional[Engine] = None
        self.profile: Optional[ConnectionProfile] = None

    def connect_sqlite(
        self,
        db_path: Path | str = SAMPLE_DB_PATH,
        label: str = "Sample Database (SQLite)",
        read_only: bool = DEFAULT_READ_ONLY,
    ) -> tuple[bool, str]:
        """Connect to a local SQLite database file."""
        path = Path(db_path).resolve()
        if not path.exists():
            return False, f"SQLite database file not found: {path.name}"

        try:
            self.dispose()
            url = f"sqlite:///{path.as_posix()}"
            engine = create_engine(
                url,
                connect_args={"check_same_thread": False, "timeout": 15},
                future=True,
            )

            @event.listens_for(engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn, _conn_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA foreign_keys = ON;")
                if read_only:
                    cursor.execute("PRAGMA query_only = ON;")
                cursor.close()

            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            self.engine = engine
            self.profile = ConnectionProfile(
                db_type="sqlite",
                label=label,
                database_name=path.name,
                sqlite_path=str(path),
                read_only=read_only,
                connected=True,
            )
            return True, f"Connected to {label} ({path.name})."
        except SQLAlchemyError as exc:
            self.dispose()
            return False, f"SQLite connection failed: {exc.__class__.__name__}"

    def connect_mysql(
        self,
        host: str,
        port: int,
        database: str,
        username: str,
        password: str,
        read_only: bool = DEFAULT_READ_ONLY,
    ) -> tuple[bool, str]:
        """Connect to an external MySQL database via SQLAlchemy + PyMySQL without logging secrets."""
        if not host.strip() or not database.strip() or not username.strip():
            return False, "Host, database name, and username are required."

        try:
            self.dispose()
            url = URL.create(
                drivername="mysql+pymysql",
                username=username.strip(),
                password=password,
                host=host.strip(),
                port=int(port),
                database=database.strip(),
                query={"charset": "utf8mb4"},
            )
            engine = create_engine(
                url,
                pool_pre_ping=True,
                pool_recycle=1800,
                connect_args={"connect_timeout": 10},
                future=True,
            )

            @event.listens_for(engine, "connect")
            def _set_mysql_session(dbapi_conn, _conn_record):
                if read_only:
                    cursor = dbapi_conn.cursor()
                    cursor.execute("SET SESSION TRANSACTION READ ONLY;")
                    cursor.close()

            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            self.engine = engine
            self.profile = ConnectionProfile(
                db_type="mysql",
                label=f"MySQL ({host.strip()}:{int(port)}/{database.strip()})",
                database_name=database.strip(),
                host=host.strip(),
                port=int(port),
                username=username.strip(),
                read_only=read_only,
                connected=True,
            )
            return True, f"Connected to MySQL database '{database.strip()}' on {host.strip()}:{int(port)}."
        except Exception as exc:  # Catch pymysql OperationalError / SQLAlchemyError safely
            self.dispose()
            msg = str(exc)
            # Strip any accidental URL/password fragments
            if password:
                msg = msg.replace(password, "***")
            return False, f"MySQL connection failed: {msg}"

    def set_read_only(self, read_only: bool) -> tuple[bool, str]:
        """Reconnect with updated read-only protection."""
        if not self.profile:
            return False, "No active connection."
        if self.profile.db_type == "sqlite" and self.profile.sqlite_path:
            return self.connect_sqlite(
                self.profile.sqlite_path,
                label=self.profile.label,
                read_only=read_only,
            )
        return False, "To change MySQL read-only mode, reconnect from the connection panel."

    def is_connected(self) -> bool:
        return self.engine is not None and self.profile is not None and self.profile.connected

    def get_connection_summary(self) -> dict[str, str]:
        """Return safe display metadata with zero credential exposure."""
        if not self.profile or not self.engine:
            return {
                "status": "Disconnected",
                "engine": "None",
                "database": "None",
                "mode": "N/A",
            }
        return {
            "status": "Connected",
            "engine": self.profile.db_type.upper(),
            "database": self.profile.label,
            "mode": "Read-Only" if self.profile.read_only else "Read-Write (Confirmed)",
        }

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
        self.engine = None
        self.profile = None

