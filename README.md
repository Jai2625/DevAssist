# DevAssist – AI-Powered Database Management Assistant

**DevAssist** is a Python-first AIML capstone platform for intelligent database exploration, natural language querying, data quality auditing, machine learning anomaly detection, customer churn prediction, and SQL query performance analysis.

Unlike LLM wrappers that fabricate answers, DevAssist uses **NLTK preprocessing, TF-IDF + Logistic Regression intent classification, schema-aware SQL generation, AST-level query validation, SQLAlchemy execution, Scikit-learn/XGBoost pipelines, and EXPLAIN plan inspection**—executing every operation directly against live SQLite or MySQL databases.

---

## Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Workspace (DBeaver/Linear-Inspired UI)"]
    UI --> CONN["Database Connection Manager (SQLAlchemy: SQLite / MySQL)"]
    UI --> IMP["Data Importer (CSV / Excel / Isolated SQL Sandbox)"]
    UI --> CHAT["Conversational Assistant"]
    UI --> DQ["Data Quality Analyzer (Pandas / NumPy)"]
    UI --> ANOM["Anomaly Detection (Isolation Forest / LOF / K-Means)"]
    UI --> PRED["Predictive Analytics (LogReg / DT / RF / XGBoost)"]
    UI --> ADV["SQL Performance Advisor (EXPLAIN / Benchmark)"]
    UI --> EXP["Reports & Export (CSV / Excel / Markdown)"]

    CHAT --> NLP["NLTK Preprocessor + TF-IDF Intent Classifier (11 Intents)"]
    NLP --> ENT["Schema-Aware Entity Extractor + Context Manager"]
    ENT --> ROUTER["Task Router"]
    ROUTER --> SQLGEN["Schema-Aware SQL Generator (BFS Join Path + Dialect)"]
    SQLGEN --> VAL["Query Validator (sqlparse Read-Only Guardrails)"]
    VAL --> EXEC["Parameterized Query Executor"]
    EXEC --> CONN
    CONN --> SCHEMA["Schema Analyzer (Tables, PK/FK, Inferred Joins, Row Counts)"]
```

---

## Core Functional Modules

1. **Database Connection & File Upload (`database/connection.py`, `database/database_importer.py`)**
   - Multi-file CSV and Excel (`.xlsx`, `.xls`) upload with column profiling, dtype inference, missing value counts, sanitized table naming, and relational import into SQLite.
   - External **MySQL** connectivity via `SQLAlchemy` + `PyMySQL` (`URL.create` without credential logging).
   - **Isolated `.sql` Backup Import** in a dedicated sandboxed SQLite database with forbidden-directive filtering (`ATTACH`, `PRAGMA`, `LOAD_EXTENSION`).
   - Pre-bundled relational retail/SaaS sample database (`datasets/devassist_sample.db`) + dirty CRM sample (`datasets/dirty_crm_leads.csv`).

2. **Schema Analyzer & Database Explorer (`database/schema_analyzer.py`)**
   - Inspects tables, columns, SQL types, nullability, primary keys, foreign keys, indexes, and row counts.
   - Automatically infers join relationships (`*_id` matching) for CSV/Excel datasets lacking explicit DDL foreign keys.

3. **Natural Language Database Assistant (`chatbot/`)**
   - **NLTK Preprocessing (`utils/preprocessing.py`)**: tokenization, WordNet lemmatization, negation-preserving stopword filtering, number-word normalization.
   - **Intent Classification (`chatbot/intent_classifier.py`, `models/train_intent_model.py`)**: Word (1–2) + Character (`char_wb` 3–5) TF-IDF `FeatureUnion` + balanced `LogisticRegression` across 11 intents (`SELECT`, `FILTER`, `AGGREGATION`, `GROUP_BY`, `SORTING`, `JOIN`, `COUNT`, `DATA_QUALITY`, `ANOMALY_DETECTION`, `PREDICTION`, `REPORT_GENERATION`) with confidence thresholding (`UNSUPPORTED` fallback).
   - **Schema-Aware SQL Generation (`database/sql_generator.py`)**: BFS shortest-path multi-table `INNER JOIN` and `LEFT JOIN` anti-joins, time-series grouping (`strftime` / `DATE_FORMAT`), parameterized filters, and explicit clarification when requested columns (e.g., `salary`) do not exist in the active schema.
   - **Multi-Turn Context (`chatbot/context_manager.py`)**: preserves active tables and filters for follow-up queries.

4. **SQL Validation & Safe Execution (`database/query_validator.py`, `database/query_executor.py`)**
   - Enforces read-only access (`PRAGMA query_only = ON` / `SET SESSION TRANSACTION READ ONLY`) by default.
   - Blocks stacked multi-statement SQL injection and destructive DML/DDL (`DROP`, `DELETE`, `TRUNCATE`, `ALTER`, `UPDATE`, `INSERT`) unless explicitly unlocked and confirmed by the user.

5. **Intelligent Data Quality Analyzer (`modules/data_quality.py`)**
   - Detects missing values, exact duplicates, invalid emails (regex), whitespace/casing inconsistencies, mixed date formats, mixed numeric/text types, negative domain values, implausible ages, extreme 3×IQR outliers, and unexpected categorical tokens.
   - Provides **Preview-Before-Apply** cleaning and writes approved cleaned datasets only to a new workspace table, leaving original data untouched.

6. **ML-Based Anomaly Detection (`modules/anomaly_detection.py`)**
   - Supports **Isolation Forest**, **Local Outlier Factor** (`novelty=True`), and **K-Means Distance**.
   - Explains each flagged record via per-feature z-scores (`investigation_reason`) without misclassifying outliers as fraud.
   - Visualizes normal vs. anomalous records via 2D PCA scatter plots and score histograms; persists models via `Joblib`.

7. **Predictive Analytics (`modules/prediction.py`)**
   - End-to-end **Customer Churn Prediction** (and custom binary classification) using stratified `train_test_split` *before* `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) to prevent data leakage.
   - Trains and compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, and Feature Importance; persists winning pipeline via `Joblib`.

8. **SQL Performance Advisor (`modules/sql_optimizer.py`)**
   - Runs `EXPLAIN QUERY PLAN` (SQLite) or `EXPLAIN` (MySQL).
   - Detects full table scans, temporary B-trees, `SELECT *`, unbounded queries, leading-wildcard `LIKE`, non-SARGable predicates, and unindexed filter/join keys.
   - Suggests advisory `CREATE INDEX` DDL (never auto-applied) and rewrites eligible queries with before/after execution latency benchmarks.

---

## Observed Evaluation Metrics

### NLP Intent Classifier (`models/intent_metrics.json`)
- **Architecture:** `FeatureUnion(Word TF-IDF 1-2, Char-wb TF-IDF 3-5)` + `LogisticRegression(C=8.0, class_weight="balanced")`
- **Dataset:** 253 labeled utterances across 11 intent classes (197 train / 56 stratified test)
- **5-Fold Stratified CV F1-Macro:** `0.8019` (std `0.0428`)
- **Held-Out Test Accuracy:** `0.7679` | **Test F1-Macro:** `0.7845`

### Customer Churn Prediction (`devassist_sample.db` — 450 customers, 75/25 stratified split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.8938 | 0.8750 | 0.9074 | 0.8909 | **0.9344** |
| Random Forest | 0.8938 | 0.8750 | 0.9074 | 0.8909 | 0.9331 |
| XGBoost | 0.8584 | 0.8519 | 0.8519 | 0.8519 | 0.9127 |
| Decision Tree | 0.8319 | 0.7966 | 0.8704 | 0.8319 | 0.9110 |

---

## Project Structure

```text
DevAssist/
├── app.py                          # Streamlit multi-section workspace
├── config.py                       # Environment-driven configuration & constraints
├── requirements.txt                # Python dependencies
├── .env.example                    # Template for optional MySQL credentials
├── .streamlit/config.toml          # Slate dark theme configuration
├── chatbot/
│   ├── context_manager.py          # Multi-turn state & follow-up resolution
│   ├── conversation.py             # Conversation turn coordinator
│   ├── entity_extractor.py         # Schema-aware table/column/filter extraction
│   ├── intent_classifier.py        # Trained TF-IDF + LogisticRegression wrapper
│   └── task_router.py              # Intent-to-SQL / ML module router
├── database/
│   ├── connection.py               # SQLAlchemy SQLite/MySQL connection manager
│   ├── database_importer.py        # CSV/Excel & isolated SQL dump importer
│   ├── query_executor.py           # Parameterized execution & audit log
│   ├── query_validator.py          # sqlparse read-only & injection guardrails
│   ├── schema_analyzer.py          # Metadata, PK/FK, inferred joins, previews
│   └── sql_generator.py            # Dialect-aware SQL generator
├── modules/
│   ├── anomaly_detection.py        # Isolation Forest, LOF, K-Means + explanations
│   ├── data_quality.py             # Quality auditing & preview-before-apply cleaner
│   ├── prediction.py               # Leakage-free churn training & evaluation
│   └── sql_optimizer.py            # EXPLAIN plan analyzer & latency benchmarker
├── datasets/
│   ├── generate_sample_data.py     # Reproducible relational dataset generator
│   ├── devassist_sample.db         # Pre-populated SQLite sample database
│   ├── customers.csv / products.csv / orders.csv / order_items.csv
│   └── dirty_crm_leads.csv         # Data quality test dataset
├── models/
│   ├── train_intent_model.py       # Reproducible intent model trainer
│   ├── intent_model.pkl            # Trained NLP intent pipeline
│   └── intent_metrics.json         # Held-out & CV evaluation metrics
├── utils/
│   ├── export.py                   # CSV, styled Excel, Markdown report builders
│   ├── preprocessing.py            # NLTK text & number normalization
│   ├── ui_theme.py                 # DBeaver/Linear/VS Code CSS & Lucide icons
│   └── visualizations.py           # Plotly visualization helpers
├── reports/                        # Exported Markdown & Excel reports
└── tests/
    └── test_devassist.py           # Pytest unit & integration suite
```

---

## Installation & Setup

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Download NLTK corpora (first-time setup)**
   ```powershell
   python -c "import nltk; [nltk.download(p) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']]"
   ```

4. **Generate sample datasets & train intent model (optional — pre-generated in repo)**
   ```powershell
   python datasets/generate_sample_data.py
   python models/train_intent_model.py
   ```

5. **Run the automated test suite**
   ```powershell
   pytest -v
   ```

6. **Launch DevAssist**
   ```powershell
   streamlit run app.py
   ```

---

## Security Practices
- **Read-Only Default:** Enforces `PRAGMA query_only = ON` (SQLite) and `SET SESSION TRANSACTION READ ONLY` (MySQL) until explicitly unlocked.
- **Parameterized Queries:** User filter values are bound as SQLAlchemy named parameters.
- **No Credential Exposure:** Passwords are never stored in source files, UI summaries, or error logs; optional MySQL defaults load via `.env` environment variables.
- **Non-Destructive ML/Quality Workflows:** Data cleaning saves only to newly approved workspace tables; SQL index suggestions are strictly advisory.

