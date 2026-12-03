"""Training and evaluation pipeline for DevAssist NLP intent classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import INTENT_METRICS_PATH, INTENT_MODEL_PATH
from utils.preprocessing import preprocess_nl_text


def get_labeled_training_corpus() -> list[tuple[str, str]]:
    """Curated, balanced training examples across all 11 database assistant intents."""
    samples: dict[str, list[str]] = {
        "SELECT": [
            "show all customers",
            "list all products",
            "display orders table",
            "show me the customers records",
            "view all order items",
            "get all entries from products",
            "list every customer in database",
            "preview the orders data",
            "show product catalog",
            "display all records in customers",
            "fetch all rows from orders",
            "give me a list of all suppliers",
            "show customer emails and cities",
            "list product names and prices",
            "show orders with dates and amounts",
            "display recent orders",
            "view customer table",
            "select all from products",
            "print all rows of order_items",
            "browse customers table",
            "show me everything in products",
            "display full table of customers",
            "list all orders",
            "get rows from customers",
            "show sample rows from orders",
        ],
        "FILTER": [
            "show all customers from pune",
            "find customers in mumbai",
            "list orders with status cancelled",
            "find products with low stock",
            "show products where stock is below 10",
            "filter orders by payment method upi",
            "customers in enterprise segment",
            "show orders above 50000",
            "find electronics products",
            "list completed orders from delhi",
            "show products under 5000 price",
            "filter customers from bengaluru",
            "orders with status refunded",
            "products with stock quantity less than 15",
            "customers with more than 3 support tickets",
            "show orders placed in 2026",
            "find software category products",
            "customers who are in smb segment",
            "filter records where city is chennai",
            "show only pending orders",
            "find products priced above 20000",
            "customers who signed up in 2025",
            "orders paid via card",
            "products supplied by cloudcore",
            "filter customers where churned equals 1",
        ],
        "AGGREGATION": [
            "calculate the average order amount",
            "what is the total revenue",
            "find the average unit price of products",
            "calculate total sales",
            "what is the maximum order total",
            "find minimum product price",
            "average shipping cost across orders",
            "sum of all line totals",
            "what is the average salary",
            "compute average customer tenure",
            "total stock value of all products",
            "average discount percentage on order items",
            "find the highest total amount",
            "calculate overall revenue",
            "what is the mean unit price",
            "sum of total purchases",
            "maximum support tickets per customer",
            "total shipping cost collected",
            "calculate average total amount",
            "compute sum of line_total",
            "what is the average cost price",
            "find minimum stock quantity",
            "average monthly tenure of customers",
            "total revenue across all orders",
            "what is the average purchase value",
        ],
        "GROUP_BY": [
            "show monthly revenue",
            "revenue by product category",
            "total sales per city",
            "orders count by payment method",
            "compare sales between two months",
            "average order value by customer segment",
            "revenue breakdown by month",
            "sales grouped by supplier",
            "number of customers per city",
            "monthly order volume trend",
            "total purchases by segment",
            "compare revenue between january and february",
            "sales per product category",
            "orders by status breakdown",
            "revenue per month over time",
            "average price by category",
            "customer count grouped by segment",
            "compare monthly sales for 2026-01 and 2026-02",
            "total sales grouped by payment method",
            "average tenure per city",
            "revenue by month for 2026",
            "product count by category",
            "breakdown of orders by status",
            "group customers by city",
            "compare revenue across segments",
        ],
        "SORTING": [
            "find the top 5 products by sales",
            "show me the top 10 customers based on total purchases",
            "sort products by price descending",
            "top 10 most expensive products",
            "lowest stock products sorted ascending",
            "highest spending 5 customers",
            "rank cities by total revenue",
            "show top 3 categories by revenue",
            "list largest 10 orders by amount",
            "sort customers by tenure descending",
            "cheapest 5 products in catalog",
            "top 5 best selling products",
            "order products by stock quantity ascending",
            "most recent 10 orders",
            "top customers by order count",
            "highest priced 5 items",
            "bottom 5 products by sales",
            "sort orders from highest to lowest amount",
            "rank top 5 suppliers by sales",
            "order customers by support tickets descending",
            "top 10 orders by total amount",
            "sort products from lowest to highest stock",
            "show top 5 cities by order count",
            "list bottom 10 products by unit price",
            "arrange orders by date descending",
        ],
        "JOIN": [
            "find customers who have not purchased anything",
            "show customers with their orders",
            "products that have never been ordered",
            "show customer name and order total",
            "list orders along with customer city",
            "which customers placed orders in pune",
            "join orders and customers table",
            "show product names in each order",
            "customers without any orders",
            "revenue by customer city from orders",
            "top customers with their total order amount",
            "orders matched with product category",
            "find products with zero sales",
            "show customer email for cancelled orders",
            "combine customers orders and products",
            "which cities generate the most order revenue",
            "customers who never bought anything",
            "list order items with product names",
            "match customers with order history",
            "show product category for each order item",
            "customers with no purchase records",
            "join products and order_items tables",
            "list orders with customer full name and segment",
            "products not present in any order",
            "connect orders to customers by customer_id",
        ],
        "COUNT": [
            "count total orders",
            "how many customers are there",
            "count customers from pune",
            "how many products are in electronics",
            "total number of completed orders",
            "count of churned customers",
            "how many orders were placed with upi",
            "number of products with low stock",
            "count distinct cities in customers",
            "how many order items exist",
            "total count of enterprise customers",
            "how many orders were refunded",
            "count records in products",
            "how many customers have not churned",
            "number of orders above 20000",
            "count total suppliers",
            "how many pending orders",
            "count customers in mumbai",
            "total number of rows in orders",
            "how many products cost over 10000",
            "count unique payment methods",
            "number of customers with support tickets",
            "how many cancelled orders are there",
            "count all products in catalog",
            "total number of customers in database",
        ],
        "DATA_QUALITY": [
            "check data quality",
            "run data quality analysis on customers",
            "find missing values in the table",
            "check for duplicate records",
            "validate email addresses in customers",
            "detect inconsistent formatting in city",
            "find invalid data types or negative numbers",
            "generate a data quality report",
            "scan tables for null values and duplicates",
            "audit quality of uploaded csv",
            "show column quality statistics",
            "find suspicious numerical values in products",
            "check data cleanliness",
            "identify broken emails and missing fields",
            "inspect data integrity issues",
            "check null counts across columns",
            "detect duplicate rows in table",
            "suggest data cleaning fixes",
            "analyze data consistency problems",
            "find unexpected categorical values",
        ],
        "ANOMALY_DETECTION": [
            "detect anomalies in orders",
            "run anomaly detection",
            "find unusual records in orders",
            "identify outliers in numerical columns",
            "run isolation forest on orders",
            "flag suspicious transactions for review",
            "detect abnormal order quantities or shipping",
            "find statistical outliers using local outlier factor",
            "which orders look anomalous",
            "score records for anomalies",
            "analyze outliers in dataset",
            "find unusual spending patterns",
            "run ml outlier detection",
            "show anomalous rows and explanations",
            "detect extreme values in orders",
            "find outlier orders using kmeans",
            "scan orders for abnormal amounts",
            "explain anomalous records in table",
            "highlight unusual numerical records",
            "run anomaly scoring model",
        ],
        "PREDICTION": [
            "predict customer churn",
            "which customers are likely to churn",
            "run predictive analytics for churn",
            "train churn prediction model",
            "forecast customer retention risk",
            "estimate churn probability for customers",
            "predict high risk customers",
            "run random forest churn prediction",
            "compare classification models for churn",
            "predict sales or order value",
            "which factors drive customer churn",
            "score customers by churn likelihood",
            "build predictive model on customer data",
            "show churn predictions and probabilities",
            "evaluate churn model accuracy and roc auc",
            "run xgboost churn classifier",
            "identify customers at risk of leaving",
            "predict future order amount",
            "show feature importance for churn",
            "run machine learning prediction",
        ],
        "REPORT_GENERATION": [
            "generate analysis report",
            "export results to csv",
            "download excel report",
            "create downloadable summary report",
            "export database analysis report",
            "save report to reports folder",
            "download quality and ml summary",
            "export table data as xlsx",
            "produce executive database report",
            "export query results",
            "generate full project report",
            "download analysis as csv or excel",
            "export data quality report to excel",
            "save analysis summary as csv",
            "create downloadable report file",
            "export flagged anomalies report",
            "generate summary report for database",
            "download predictions report",
        ],
    }

    corpus: list[tuple[str, str]] = []
    for intent, texts in samples.items():
        for txt in texts:
            corpus.append((txt, intent))
    return corpus


def train_and_save_intent_model(
    model_path: Path = INTENT_MODEL_PATH,
    metrics_path: Path = INTENT_METRICS_PATH,
    seed: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train TF-IDF + LogisticRegression classifier, evaluate via split & CV, and persist via Joblib."""
    corpus = get_labeled_training_corpus()
    raw_texts = [t for t, _ in corpus]
    labels = [y for _, y in corpus]
    processed_texts = [preprocess_nl_text(t) for t in raw_texts]

    X_train, X_test, y_train, y_test = train_test_split(
        processed_texts,
        labels,
        test_size=0.22,
        random_state=seed,
        stratify=labels,
    )

    def _build_pipeline() -> Pipeline:
        return Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "word_tfidf",
                                TfidfVectorizer(
                                    ngram_range=(1, 2),
                                    sublinear_tf=True,
                                    min_df=1,
                                    max_features=3000,
                                ),
                            ),
                            (
                                "char_tfidf",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    sublinear_tf=True,
                                    min_df=2,
                                    max_features=3000,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=8.0,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )

    pipeline = _build_pipeline()

    # Cross-validation on training split only (zero leakage)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")

    # Fit on training split and evaluate on held-out test split
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cls_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm_labels = sorted(list(set(labels)))
    cm = confusion_matrix(y_test, y_pred, labels=cm_labels).tolist()

    # Refit final artifact on full corpus after recording honest held-out metrics
    final_pipeline = _build_pipeline()
    final_pipeline.fit(processed_texts, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    metrics = {
        "model_type": "TF-IDF (1-2 ngrams) + LogisticRegression",
        "num_samples": len(corpus),
        "num_classes": len(cm_labels),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "cv_f1_macro_mean": round(float(np.mean(cv_scores)), 4),
        "cv_f1_macro_std": round(float(np.std(cv_scores)), 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1_macro": round(test_f1, 4),
        "labels": cm_labels,
        "confusion_matrix": cm,
        "classification_report": cls_report,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return final_pipeline, metrics


if __name__ == "__main__":
    _, eval_metrics = train_and_save_intent_model()
    print(
        f"Intent model trained: test_accuracy={eval_metrics['test_accuracy']}, "
        f"test_f1_macro={eval_metrics['test_f1_macro']}, "
        f"cv_f1_macro={eval_metrics['cv_f1_macro_mean']}"
    )
