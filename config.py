"""Central configuration for DevAssist – AI-Powered Database Management Assistant."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
ANOMALY_MODELS_DIR = MODELS_DIR / "anomaly_models"
PREDICTION_MODELS_DIR = MODELS_DIR / "prediction_models"
REPORTS_DIR = BASE_DIR / "reports"
DATA_DIR = BASE_DIR / ".devassist_data"

for _dir in (
    DATASETS_DIR,
    MODELS_DIR,
    ANOMALY_MODELS_DIR,
    PREDICTION_MODELS_DIR,
    REPORTS_DIR,
    DATA_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# SQLite storage paths
SAMPLE_DB_PATH = DATASETS_DIR / "devassist_sample.db"
WORKSPACE_DB_PATH = DATA_DIR / "workspace_uploads.db"
SANDBOX_SQL_IMPORT_DB_PATH = DATA_DIR / "sandbox_sql_import.db"

# Intent model artifact paths
INTENT_MODEL_PATH = MODELS_DIR / "intent_model.pkl"
INTENT_METRICS_PATH = MODELS_DIR / "intent_metrics.json"

# Upload & execution constraints
MAX_UPLOAD_MB = int(os.getenv("DEVASSIST_MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_DATA_EXTENSIONS = {".csv", ".xlsx", ".xls"}
ALLOWED_SQL_EXTENSIONS = {".sql"}

# Security & reliability defaults
DEFAULT_READ_ONLY = os.getenv("DEVASSIST_READ_ONLY", "true").lower() == "true"
MAX_QUERY_ROWS = int(os.getenv("DEVASSIST_MAX_QUERY_ROWS", "1000"))
QUERY_TIMEOUT_SECONDS = int(os.getenv("DEVASSIST_QUERY_TIMEOUT", "15"))

# Optional external MySQL defaults from environment variables (never hardcoded secrets)
MYSQL_ENV_CONFIG = {
    "host": os.getenv("DEVASSIST_MYSQL_HOST", "localhost"),
    "port": int(os.getenv("DEVASSIST_MYSQL_PORT", "3306")),
    "database": os.getenv("DEVASSIST_MYSQL_DATABASE", ""),
    "username": os.getenv("DEVASSIST_MYSQL_USER", ""),
    "password": os.getenv("DEVASSIST_MYSQL_PASSWORD", ""),
}

# Navigation pages
NAV_SECTIONS = [
    "Dashboard",
    "Database Explorer",
    "Assistant",
    "Data Quality",
    "Anomaly Detection",
    "Predictive Analytics",
    "SQL Studio",
    "Reports",
]

