"""Derive checkout features and history from outcomes observed before checkout."""

import numpy as np
import pandas as pd

CATEGORIES = [
    "customer_state", "seller_state", "primary_seller", "product_category",
    "destination_zone", "origin_zone", "state_route",
]
STATIC_NUMERIC = [
    "promised_delivery_days", "item_count", "item_value_brl", "freight_brl",
    "seller_count", "product_weight_g", "product_volume_cm3", "purchase_hour",
    "purchase_weekday", "purchase_month", "promise_weekday", "freight_value_ratio",
    "postcode_gap", "same_state",
]
HISTORY_GROUPS = {
    "seller": ["primary_seller"],
    "seller_destination": ["primary_seller", "customer_state"],
    "route": ["state_route"],
    "destination": ["customer_state"],
}
HISTORY_COLUMNS = [
    f"{prefix}_{stat}"
    for prefix in HISTORY_GROUPS
    for stat in ("count_90d", "late_rate_90d", "mean_days_90d")
]
FEATURES = [*CATEGORIES, *STATIC_NUMERIC, *HISTORY_COLUMNS]


def history_window(frame, group, prefix):
    """Attach 90 days of delivery outcomes strictly before each purchase day."""
    stats = ["orders", "late", "transit_days"]
    daily = (
        frame.assign(
            transit_days=(frame["actual_delivery_date"] - frame["purchase_day"]).dt.days
        )
        .groupby([*group, "actual_delivery_date"], as_index=False)
        .agg(orders=("order_id", "size"), late=("delivered_late", "sum"),
             transit_days=("transit_days", "sum"))
        .rename(columns={"actual_delivery_date": "delivery_day"})
        .sort_values("delivery_day")
    )
    daily[stats] = daily.groupby(group, sort=False)[stats].cumsum()
    lookups = frame[group].assign(row=frame.index, lookup_day=frame["purchase_day"])

    def totals_before(keys):
        return (
            pd.merge_asof(
                keys.sort_values("lookup_day"), daily,
                left_on="lookup_day", right_on="delivery_day", by=group,
                allow_exact_matches=False,
            )
            .set_index("row")[stats].reindex(frame.index).fillna(0)
        )

    recent = totals_before(lookups) - totals_before(
        lookups.assign(lookup_day=lookups["lookup_day"] - pd.Timedelta(days=90))
    )
    count = recent["orders"].astype(int)
    safe_count = count.replace(0, np.nan)
    return pd.DataFrame({
        f"{prefix}_count_90d": count,
        f"{prefix}_late_rate_90d": recent["late"] / safe_count,
        f"{prefix}_mean_days_90d": recent["transit_days"] / safe_count,
    })


def build_features(orders):
    frame = orders.reset_index(drop=True).copy()
    frame["purchase_timestamp"] = frame["purchase_timestamp"].astype("datetime64[ns]")
    frame["actual_delivery_date"] = frame["actual_delivery_date"].astype("datetime64[ns]")
    purchase = frame["purchase_timestamp"].dt
    frame["purchase_day"] = purchase.normalize()
    frame["purchase_hour"] = purchase.hour
    frame["purchase_weekday"] = purchase.dayofweek
    frame["purchase_month"] = purchase.month
    frame["promise_weekday"] = frame["estimated_delivery_date"].dt.dayofweek
    frame["freight_value_ratio"] = frame["freight_brl"] / frame["item_value_brl"].clip(lower=1)
    buyer_zip = pd.to_numeric(frame["customer_postcode"], errors="coerce")
    seller_zip = pd.to_numeric(frame["seller_postcode"], errors="coerce")
    frame["postcode_gap"] = (buyer_zip - seller_zip).abs()
    frame["destination_zone"] = frame["customer_postcode"].str[:2]
    frame["origin_zone"] = frame["seller_postcode"].str[:2]
    frame["same_state"] = frame["customer_state"].eq(frame["seller_state"]).astype(int)
    frame["state_route"] = frame["seller_state"] + "→" + frame["customer_state"]
    frame[CATEGORIES] = frame[CATEGORIES].fillna("unknown").astype(str)
    features = [frame]
    for prefix, group in HISTORY_GROUPS.items():
        features.append(history_window(frame, group, prefix))
    return pd.concat(features, axis=1)
