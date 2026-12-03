"""Generate realistic multi-table relational datasets and SQLite sample database for DevAssist."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import DATASETS_DIR, SAMPLE_DB_PATH


def generate_all_datasets(seed: int = 42, force: bool = False) -> Path:
    """Create sample CSV datasets and populate devassist_sample.db with PK/FK constraints."""
    if SAMPLE_DB_PATH.exists() and not force:
        return SAMPLE_DB_PATH

    rng = np.random.default_rng(seed)

    # 1. Customers (450 rows)
    first_names = [
        "Aarav", "Ananya", "Vihaan", "Diya", "Rohan", "Ishita", "Kabir", "Meera",
        "Arjun", "Sneha", "Vikram", "Priya", "Aditya", "Neha", "Siddharth", "Kavya",
        "Rahul", "Pooja", "Nikhil", "Riya", "Karan", "Tanvi", "Manish", "Shruti",
    ]
    last_names = [
        "Sharma", "Patil", "Kulkarni", "Deshmukh", "Verma", "Nair", "Mehta", "Joshi",
        "Gupta", "Iyer", "Reddy", "Malhotra", "Chatterjee", "Kapoor", "Bhat", "Rao",
    ]
    cities = ["Pune", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]
    city_probs = [0.24, 0.20, 0.18, 0.12, 0.10, 0.07, 0.05, 0.04]
    segments = ["Retail", "SMB", "Enterprise"]
    seg_probs = [0.55, 0.30, 0.15]

    n_customers = 450
    base_date = datetime(2024, 1, 1)

    cust_rows = []
    for cid in range(1, n_customers + 1):
        fn = rng.choice(first_names)
        ln = rng.choice(last_names)
        full_name = f"{fn} {ln}"
        email = f"{fn.lower()}.{ln.lower()}{cid}@example.com"
        city = str(rng.choice(cities, p=city_probs))
        segment = str(rng.choice(segments, p=seg_probs))
        signup_dt = base_date + timedelta(days=int(rng.integers(0, 950)))
        tenure = max(1, int((datetime(2026, 11, 30) - signup_dt).days / 30))
        tickets = int(rng.poisson(1.4 if segment == "Retail" else 2.1))
        last_login = int(rng.integers(1, 120))

        # Realistic churn probability from behavioral drivers
        churn_logit = (
            -1.9
            + 0.48 * tickets
            + 0.025 * last_login
            - 0.055 * tenure
            + (0.55 if segment == "Retail" else -0.35 if segment == "Enterprise" else 0.0)
        )
        churn_prob = 1.0 / (1.0 + np.exp(-churn_logit))
        churned = int(rng.random() < churn_prob)

        # Introduce a few subtle realistic data quality flaws (5 emails, 4 casing issues)
        if cid in {17, 89, 204, 311, 422}:
            email = f"{fn.lower()}.{ln.lower()}@"  # invalid email
        if cid in {33, 145}:
            city = " pune "
        elif cid in {210, 388}:
            city = "PUNE"

        cust_rows.append(
            {
                "customer_id": cid,
                "full_name": full_name,
                "email": email,
                "city": city,
                "segment": segment,
                "signup_date": signup_dt.strftime("%Y-%m-%d"),
                "monthly_tenure": tenure,
                "support_tickets": tickets,
                "last_login_days_ago": last_login,
                "churned": churned,
            }
        )
    customers_df = pd.DataFrame(cust_rows)

    # 2. Products (40 rows)
    product_catalog = [
        ("ProBook 14 Laptop", "Electronics", 68500.0, 52000.0, 28, "TechSource India"),
        ("UltraView 27 Monitor", "Electronics", 24500.0, 17800.0, 42, "DisplayHub"),
        ("MechKey Pro Keyboard", "Accessories", 4800.0, 2900.0, 85, "PeriGear"),
        ("ErgoGlide Wireless Mouse", "Accessories", 2200.0, 1150.0, 110, "PeriGear"),
        ("CloudVault Backup Suite", "Software", 12000.0, 2400.0, 250, "CloudCore"),
        ("DataSync Enterprise License", "Software", 45000.0, 8500.0, 90, "CloudCore"),
        ("Gigabit Managed Switch 24P", "Networking", 18500.0, 13200.0, 7, "NetLink Systems"),
        ("WiFi 6E Mesh Router", "Networking", 14200.0, 9600.0, 6, "NetLink Systems"),
        ("ErgoMesh Executive Chair", "Office", 19500.0, 12800.0, 19, "WorkSpace Co"),
        ("Standing Desk Dual Motor", "Office", 32000.0, 22400.0, 5, "WorkSpace Co"),
        ("USB-C 10-in-1 Dock", "Accessories", 5600.0, 3200.0, 64, "PeriGear"),
        ("NoiseCancel Headset Pro", "Accessories", 8900.0, 5400.0, 8, "AudioCraft"),
        ("NVMe 2TB Enterprise SSD", "Electronics", 15800.0, 11400.0, 35, "TechSource India"),
        ("LaserJet Office Printer", "Office", 21500.0, 15900.0, 14, "PrintWorks"),
        ("Analytics BI Connector", "Software", 18000.0, 3500.0, 180, "CloudCore"),
        ("Cat6A Shielded Cable 100m", "Networking", 3400.0, 1950.0, 4, "NetLink Systems"),
        ("4K Conference Webcam", "Electronics", 11200.0, 7400.0, 22, "DisplayHub"),
        ("Smart UPS 1500VA", "Electronics", 13400.0, 9300.0, 9, "PowerSafe"),
        ("Desk Acoustic Partition", "Office", 6200.0, 3900.0, 31, "WorkSpace Co"),
        ("API Security Gateway", "Software", 55000.0, 11000.0, 60, "CloudCore"),
    ]
    prod_rows = []
    for idx, (name, cat, price, cost, stock, sup) in enumerate(product_catalog, start=1):
        prod_rows.append(
            {
                "product_id": idx,
                "product_name": name,
                "category": cat,
                "unit_price": price,
                "cost_price": cost,
                "stock_quantity": stock,
                "supplier": sup,
            }
        )
    # Add 20 more derived SKUs
    for idx in range(21, 41):
        base = product_catalog[(idx - 1) % len(product_catalog)]
        factor = float(rng.uniform(0.75, 1.35))
        price = round(base[2] * factor, -1)
        cost = round(price * float(rng.uniform(0.55, 0.72)), -1)
        stock = int(rng.integers(3, 140))
        prod_rows.append(
            {
                "product_id": idx,
                "product_name": f"{base[0]} v{1 + (idx // 20)}.{idx % 5}",
                "category": base[1],
                "unit_price": price,
                "cost_price": cost,
                "stock_quantity": stock,
                "supplier": base[5],
            }
        )
    products_df = pd.DataFrame(prod_rows)

    # 3. Orders (1,650 orders) - leave customers 426..450 with ZERO orders for anti-join tests
    active_cids = np.arange(1, 426)
    # Churned customers have fewer recent orders
    cust_churn_map = customers_df.set_index("customer_id")["churned"].to_dict()
    weights = np.array([0.45 if cust_churn_map[c] == 1 else 1.25 for c in active_cids])
    weights = weights / weights.sum()

    n_orders = 1650
    order_start = datetime(2025, 6, 1)
    statuses = ["Completed", "Completed", "Completed", "Completed", "Pending", "Cancelled", "Refunded"]
    pay_methods = ["UPI", "Card", "NetBanking", "Invoice"]

    order_rows = []
    item_rows = []
    item_id = 1

    # Anomaly indices in orders for ML Anomaly Detection
    anomaly_order_ids = set(rng.choice(np.arange(1, n_orders + 1), size=18, replace=False).tolist())

    for oid in range(1, n_orders + 1):
        cid = int(rng.choice(active_cids, p=weights))
        day_offset = int(rng.integers(0, 545))
        order_dt = order_start + timedelta(days=day_offset)
        status = str(rng.choice(statuses))
        pay = str(rng.choice(pay_methods, p=[0.38, 0.32, 0.18, 0.12]))

        n_items = int(rng.integers(1, 4))
        chosen_pids = rng.choice(products_df["product_id"].values, size=n_items, replace=False)

        order_total = 0.0
        for pid in chosen_pids:
            prod = products_df.loc[products_df["product_id"] == int(pid)].iloc[0]
            qty = int(rng.integers(1, 5))
            disc = float(rng.choice([0.0, 0.0, 5.0, 10.0, 15.0]))

            # Inject genuine statistical/multivariate anomalies on selected orders
            if oid in anomaly_order_ids:
                qty = int(rng.integers(22, 65))
                disc = float(rng.choice([45.0, 55.0, 0.0]))

            line_total = round(qty * float(prod["unit_price"]) * (1.0 - disc / 100.0), 2)
            order_total += line_total
            item_rows.append(
                {
                    "item_id": item_id,
                    "order_id": oid,
                    "product_id": int(pid),
                    "quantity": qty,
                    "unit_price": float(prod["unit_price"]),
                    "discount_pct": disc,
                    "line_total": line_total,
                }
            )
            item_id += 1

        # Add subtle processing delay / shipping_cost features useful for ML & anomaly detection
        shipping_cost = round(float(rng.uniform(80, 650)) if order_total < 25000 else 0.0, 2)
        if oid in anomaly_order_ids:
            shipping_cost = round(float(rng.uniform(4500, 12000)), 2)

        order_rows.append(
            {
                "order_id": oid,
                "customer_id": cid,
                "order_date": order_dt.strftime("%Y-%m-%d"),
                "status": status,
                "payment_method": pay,
                "shipping_cost": shipping_cost,
                "total_amount": round(order_total, 2),
            }
        )

    orders_df = pd.DataFrame(order_rows)
    order_items_df = pd.DataFrame(item_rows)

    # Save CSV copies for direct upload demos
    customers_df.to_csv(DATASETS_DIR / "customers.csv", index=False)
    products_df.to_csv(DATASETS_DIR / "products.csv", index=False)
    orders_df.to_csv(DATASETS_DIR / "orders.csv", index=False)
    order_items_df.to_csv(DATASETS_DIR / "order_items.csv", index=False)

    # Also generate a dedicated dirty CRM CSV for Data Quality Analyzer demonstrations
    dirty_crm = pd.DataFrame(
        [
            {"lead_id": 101, "full_name": "Suresh Menon", "email": "suresh.menon@corp.in", "city": "Pune", "age": 34, "annual_spend": 42500.0, "signup_date": "2025-04-12"},
            {"lead_id": 102, "full_name": "Priya Nair", "email": "priya.nair@invalid", "city": " pune ", "age": 29, "annual_spend": 18200.0, "signup_date": "12/05/2025"},
            {"lead_id": 103, "full_name": "Amit Kulkarni", "email": "amit.k@gmail.com", "city": "Mumbai", "age": -4, "annual_spend": 56000.0, "signup_date": "2025-06-01"},
            {"lead_id": 103, "full_name": "Amit Kulkarni", "email": "amit.k@gmail.com", "city": "Mumbai", "age": -4, "annual_spend": 56000.0, "signup_date": "2025-06-01"},
            {"lead_id": 104, "full_name": "Neha Joshi", "email": None, "city": "BENGALURU", "age": 41, "annual_spend": -1500.0, "signup_date": "2025-07-19"},
            {"lead_id": 105, "full_name": "Rohan Deshmukh", "email": "rohan.d@company.com", "city": "Bengaluru", "age": 210, "annual_spend": 920000.0, "signup_date": "2025/08/03"},
            {"lead_id": 106, "full_name": "Kavya Iyer", "email": "kavya.iyer@tech.io", "city": "Chennai", "age": 31, "annual_spend": None, "signup_date": "2025-09-14"},
            {"lead_id": 107, "full_name": "Vikram Rao", "email": "vikram@@mail.com", "city": "Unknown_City_99", "age": 38, "annual_spend": 31400.0, "signup_date": "2025-10-02"},
        ]
    )
    dirty_crm.to_csv(DATASETS_DIR / "dirty_crm_leads.csv", index=False)

    # Create SQLite database with explicit Primary Keys, Foreign Keys, and Indexes
    if SAMPLE_DB_PATH.exists():
        SAMPLE_DB_PATH.unlink()

    conn = sqlite3.connect(SAMPLE_DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT,
                city TEXT,
                segment TEXT,
                signup_date TEXT,
                monthly_tenure INTEGER,
                support_tickets INTEGER,
                last_login_days_ago INTEGER,
                churned INTEGER
            );

            CREATE TABLE products (
                product_id INTEGER PRIMARY KEY,
                product_name TEXT NOT NULL,
                category TEXT,
                unit_price REAL,
                cost_price REAL,
                stock_quantity INTEGER,
                supplier TEXT
            );

            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_date TEXT,
                status TEXT,
                payment_method TEXT,
                shipping_cost REAL,
                total_amount REAL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );

            CREATE TABLE order_items (
                item_id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER,
                unit_price REAL,
                discount_pct REAL,
                line_total REAL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id),
                FOREIGN KEY (product_id) REFERENCES products(product_id)
            );

            CREATE INDEX idx_orders_customer ON orders(customer_id);
            CREATE INDEX idx_orders_date ON orders(order_date);
            CREATE INDEX idx_items_order ON order_items(order_id);
            CREATE INDEX idx_items_product ON order_items(product_id);
            """
        )

        customers_df.to_sql("customers", conn, if_exists="append", index=False)
        products_df.to_sql("products", conn, if_exists="append", index=False)
        orders_df.to_sql("orders", conn, if_exists="append", index=False)
        order_items_df.to_sql("order_items", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()

    return SAMPLE_DB_PATH


if __name__ == "__main__":
    path = generate_all_datasets(force=True)
    print(f"Generated sample database at {path}")
