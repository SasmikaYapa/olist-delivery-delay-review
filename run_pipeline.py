"""Build the order dataset and backtest late-delivery predictions."""

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd
from model_features import build_features
from train_ranker import backtest

ROOT = Path(__file__).resolve().parent
SOURCE_FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
}
NUMERIC_FEATURES = [
    "promised_delivery_days", "item_count", "item_value_brl", "freight_brl", "seller_count"
]
TARGET = "delivered_late"


def build_orders(raw_dir):
    missing = [name for name in SOURCE_FILES.values() if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source files in {raw_dir}: {', '.join(missing)}")

    with duckdb.connect() as conn:
        for table, filename in SOURCE_FILES.items():
            conn.read_csv(str(raw_dir / filename), all_varchar=True).create_view(table)

        keys = (("orders", "order_id"), ("customers", "customer_id"),
                ("sellers", "seller_id"), ("products", "product_id"))
        for table, key in keys:
            total, unique = conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT {key}) FROM {table}"
            ).fetchone()
            if total != unique:
                raise ValueError(f"{table}.{key} contains duplicates or missing IDs.")

        raw_order_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        order_sql = (ROOT / "sql" / "build_orders.sql").read_text(encoding="utf-8")
        frame = conn.execute(order_sql).df()

    if frame.empty or frame["order_id"].duplicated().any():
        raise ValueError("Expected a nonempty table with one row per order.")
    if frame[NUMERIC_FEATURES].isna().any().any() or (frame[NUMERIC_FEATURES] < 0).any().any():
        raise ValueError("Model features contain missing values or negative quantities.")
    if (frame["item_count"] < 1).any() or (frame["seller_count"] < 1).any():
        raise ValueError("Each order must have at least one item and one seller.")
    labels = (frame["actual_delivery_date"] > frame["estimated_delivery_date"]).astype(int)
    if not labels.eq(frame[TARGET]).all():
        raise ValueError("Delivery labels do not match the source dates.")
    return frame, raw_order_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw")
    args = parser.parse_args()

    orders, raw_order_count = build_orders(args.raw_dir)
    print(f"Built {len(orders):,} orders. Evaluating two earlier validation windows.", flush=True)
    holdout, metrics = backtest(build_features(orders))
    metrics.update(
        raw_orders=raw_order_count,
        eligible_delivered_orders=len(orders),
        eligible_late_orders=int(orders[TARGET].sum()),
    )
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    orders.to_csv(output / "delivery_orders.csv", index=False)
    holdout.to_csv(output / "holdout_scores.csv", index=False)
    result = json.dumps(metrics, indent=2) + "\n"
    (output / "metrics.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
