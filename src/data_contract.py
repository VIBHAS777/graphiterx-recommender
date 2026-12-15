"""Data loading, cleaning, minimum data contract tables, and chronological splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    EVENT_WEIGHTS,
    TEST_END_DATE,
    TEST_START_DATE,
    TRAIN_END_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
)


@dataclass
class DataBundle:
    """Cleaned tables and chronological splits conforming to the minimum data contract."""

    raw_events: pd.DataFrame
    organizations: pd.DataFrame
    products: pd.DataFrame
    orders: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    org_to_idx: Dict[str, int]
    idx_to_org: Dict[int, str]
    item_to_idx: Dict[str, int]
    idx_to_item: Dict[int, str]


def load_and_clean_events(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV, validate required fields, deduplicate events, and sort chronologically."""
    df = pd.read_csv(data_path)

    required_str_cols = [
        "event_id",
        "organization_id",
        "organization_type",
        "region",
        "size",
        "item_id",
        "item_name",
        "category",
        "supplier_id",
        "event_type",
    ]
    # Drop rows with genuine nulls BEFORE string conversion so NaNs never become "nan"
    df = df.dropna(subset=["event_id", "date", "organization_id", "item_id", "event_type"])

    for col in required_str_cols:
        if col in df.columns:
            df[col] = df[col].where(df[col].notna(), "").astype(str).str.strip()

    # Reject blank identifiers and unknown event types
    df = df[
        (df["event_id"] != "")
        & (df["organization_id"] != "")
        & (df["item_id"] != "")
        & (df["event_type"].isin(EVENT_WEIGHTS.keys()))
    ].copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["reference_price_usd"] = pd.to_numeric(df["reference_price_usd"], errors="coerce")
    df = df.dropna(subset=["date", "reference_price_usd"])
    df = df[df["reference_price_usd"] > 0].copy()

    # Handle missing or non-positive purchase quantities safely
    is_purchase = df["event_type"] == "purchase"
    df.loc[is_purchase, "quantity"] = pd.to_numeric(
        df.loc[is_purchase, "quantity"], errors="coerce"
    ).fillna(1.0)
    df = df[~(is_purchase & (df["quantity"] <= 0))].copy()

    # Sort chronologically BEFORE deduplicating event_id so earliest date wins
    df = df.sort_values(["date", "event_id"]).drop_duplicates(subset=["event_id"], keep="first")
    df["event_weight"] = df["event_type"].map(EVENT_WEIGHTS).astype(np.float32)

    return df.reset_index(drop=True)


def build_organizations_table(events: pd.DataFrame) -> pd.DataFrame:
    """Build Hospitals/Organizations table with default account permissions."""
    orgs = (
        events[["organization_id", "organization_type", "region", "size"]]
        .drop_duplicates(subset=["organization_id"])
        .sort_values("organization_id")
        .reset_index(drop=True)
    )
    # Deterministic default contract metadata for testing eligibility & access control
    orgs["authorized_user_id"] = "U_" + orgs["organization_id"]
    orgs["account_status"] = "active"
    return orgs


def build_products_table(events: pd.DataFrame) -> pd.DataFrame:
    """Build Products table keeping structured fields separate."""
    products = (
        events[["item_id", "item_name", "category", "supplier_id", "reference_price_usd"]]
        .drop_duplicates(subset=["item_id"])
        .sort_values("item_id")
        .reset_index(drop=True)
    )
    products["availability"] = True
    # Structured price tier bucket for exact specification matching (handles tied/constant prices)
    if products["reference_price_usd"].nunique() <= 1:
        products["price_tier"] = "standard"
    else:
        n_bins = min(4, int(products["reference_price_usd"].nunique()))
        tier_labels = ["economy", "standard", "premium", "specialty"][:n_bins]
        binned = pd.qcut(products["reference_price_usd"], q=n_bins, duplicates="drop")
        products["price_tier"] = binned.cat.rename_categories(
            tier_labels[: len(binned.cat.categories)]
        ).astype(str)
    return products


def build_orders_table(events: pd.DataFrame) -> pd.DataFrame:
    """Extract validated purchase orders/lines."""
    orders = events[events["event_type"] == "purchase"].copy()
    orders["status"] = "completed"
    return orders[
        [
            "transaction_id",
            "organization_id",
            "item_id",
            "quantity",
            "unit_price_usd",
            "total_usd",
            "date",
            "status",
        ]
    ].reset_index(drop=True)


def split_chronologically(
    events: pd.DataFrame,
    train_end: str = TRAIN_END_DATE,
    val_start: str = VAL_START_DATE,
    val_end: str = VAL_END_DATE,
    test_start: str = TEST_START_DATE,
    test_end: str = TEST_END_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split events strictly by time without random sampling or future leakage."""
    train = events[events["date"] <= pd.Timestamp(train_end)].copy()
    val = events[
        (events["date"] >= pd.Timestamp(val_start)) & (events["date"] <= pd.Timestamp(val_end))
    ].copy()
    test = events[
        (events["date"] >= pd.Timestamp(test_start)) & (events["date"] <= pd.Timestamp(test_end))
    ].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_data_bundle(data_path: Path = DATA_PATH) -> DataBundle:
    """Load, clean, construct contract tables, and perform chronological splits."""
    events = load_and_clean_events(data_path)
    organizations = build_organizations_table(events)
    products = build_products_table(events)
    orders = build_orders_table(events)
    train, val, test = split_chronologically(events)

    org_ids = organizations["organization_id"].tolist()
    item_ids = products["item_id"].tolist()

    org_to_idx = {oid: idx for idx, oid in enumerate(org_ids)}
    idx_to_org = {idx: oid for oid, idx in org_to_idx.items()}
    item_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}
    idx_to_item = {idx: iid for iid, idx in item_to_idx.items()}

    return DataBundle(
        raw_events=events,
        organizations=organizations,
        products=products,
        orders=orders,
        train=train,
        val=val,
        test=test,
        org_to_idx=org_to_idx,
        idx_to_org=idx_to_org,
        item_to_idx=item_to_idx,
        idx_to_item=idx_to_item,
    )
