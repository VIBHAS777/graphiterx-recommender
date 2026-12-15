"""Time-aware feature engineering and sparse org x SKU interaction matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import DECAY_HALF_LIFE_DAYS, EVENT_WEIGHTS


@dataclass
class HistorySnapshot:
    """Point-in-time aggregated state computed strictly from events <= cutoff_date."""

    cutoff_date: pd.Timestamp
    interaction_matrix: sparse.csr_matrix  # shape (n_orgs, n_items), decayed weighted sum
    binary_purchase_matrix: sparse.csr_matrix  # shape (n_orgs, n_items)
    org_item_last_date: Dict[Tuple[int, int], float]  # (org_idx, item_idx) -> days since last event
    org_item_purchase_30d: Dict[Tuple[int, int], float]
    org_item_purchase_90d: Dict[Tuple[int, int], float]
    org_item_purchase_all: Dict[Tuple[int, int], float]
    org_item_total_events: Dict[Tuple[int, int], float]
    org_cat_affinity: np.ndarray  # shape (n_orgs, n_categories), normalized
    org_sup_affinity: np.ndarray  # shape (n_orgs, n_suppliers), normalized
    org_avg_price: np.ndarray  # shape (n_orgs,)
    org_recent_items: Dict[int, List[Tuple[int, float, float]]]  # org_idx -> [(item_idx, weight, days_ago)]
    item_popularity: np.ndarray  # shape (n_items,), decayed purchase popularity
    item_purchase_count: np.ndarray  # shape (n_items,)
    cat_to_idx: Dict[str, int]
    sup_to_idx: Dict[str, int]
    item_cat_idx: np.ndarray
    item_sup_idx: np.ndarray
    item_prices: np.ndarray


def build_history_snapshot(
    events: pd.DataFrame,
    products: pd.DataFrame,
    org_to_idx: Dict[str, int],
    item_to_idx: Dict[str, int],
    cutoff_date: Optional[pd.Timestamp] = None,
    half_life_days: float = DECAY_HALF_LIFE_DAYS,
) -> HistorySnapshot:
    """
    Build all sparse matrices and lookup features strictly using events <= cutoff_date.
    """
    if cutoff_date is None:
        cutoff_date = events["date"].max() if not events.empty else pd.Timestamp("2025-12-31")

    hist = events[events["date"] <= cutoff_date].copy()
    n_orgs = len(org_to_idx)
    n_items = len(item_to_idx)

    cats = sorted(products["category"].unique().tolist())
    sups = sorted(products["supplier_id"].unique().tolist())
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    sup_to_idx = {s: i for i, s in enumerate(sups)}

    item_cat_idx = np.zeros(n_items, dtype=np.int32)
    item_sup_idx = np.zeros(n_items, dtype=np.int32)
    item_prices = np.zeros(n_items, dtype=np.float32)

    for _, row in products.iterrows():
        i_idx = item_to_idx.get(row["item_id"])
        if i_idx is not None:
            item_cat_idx[i_idx] = cat_to_idx[row["category"]]
            item_sup_idx[i_idx] = sup_to_idx[row["supplier_id"]]
            item_prices[i_idx] = float(row["reference_price_usd"])

    if hist.empty:
        return HistorySnapshot(
            cutoff_date=cutoff_date,
            interaction_matrix=sparse.csr_matrix((n_orgs, n_items), dtype=np.float32),
            binary_purchase_matrix=sparse.csr_matrix((n_orgs, n_items), dtype=np.float32),
            org_item_last_date={},
            org_item_purchase_30d={},
            org_item_purchase_90d={},
            org_item_purchase_all={},
            org_item_total_events={},
            org_cat_affinity=np.zeros((n_orgs, len(cats)), dtype=np.float32),
            org_sup_affinity=np.zeros((n_orgs, len(sups)), dtype=np.float32),
            org_avg_price=np.full(n_orgs, float(np.mean(item_prices)), dtype=np.float32),
            org_recent_items={},
            item_popularity=np.zeros(n_items, dtype=np.float32),
            item_purchase_count=np.zeros(n_items, dtype=np.float32),
            cat_to_idx=cat_to_idx,
            sup_to_idx=sup_to_idx,
            item_cat_idx=item_cat_idx,
            item_sup_idx=item_sup_idx,
            item_prices=item_prices,
        )

    hist["org_idx"] = hist["organization_id"].map(org_to_idx)
    hist["item_idx"] = hist["item_id"].map(item_to_idx)
    hist = hist.dropna(subset=["org_idx", "item_idx"]).copy()
    hist["org_idx"] = hist["org_idx"].astype(np.int32)
    hist["item_idx"] = hist["item_idx"].astype(np.int32)

    days_ago = (cutoff_date - hist["date"]).dt.days.clip(lower=0).to_numpy(dtype=np.float32)
    decay = np.power(0.5, days_ago / float(half_life_days)).astype(np.float32)
    base_w = hist["event_type"].map(EVENT_WEIGHTS).fillna(1.0).to_numpy(dtype=np.float32)
    decayed_w = base_w * decay

    org_idx_arr = hist["org_idx"].to_numpy()
    item_idx_arr = hist["item_idx"].to_numpy()

    interaction_matrix = sparse.coo_matrix(
        (decayed_w, (org_idx_arr, item_idx_arr)), shape=(n_orgs, n_items), dtype=np.float32
    ).tocsr()

    is_purch = (hist["event_type"] == "purchase").to_numpy()
    binary_purchase_matrix = sparse.coo_matrix(
        (np.ones(int(is_purch.sum()), dtype=np.float32), (org_idx_arr[is_purch], item_idx_arr[is_purch])),
        shape=(n_orgs, n_items),
        dtype=np.float32,
    ).tocsr()
    binary_purchase_matrix.data = np.ones_like(binary_purchase_matrix.data)

    # Aggregate per (org_idx, item_idx)
    hist["days_ago"] = days_ago
    hist["decayed_w"] = decayed_w
    hist["is_purch"] = is_purch.astype(np.float32)
    hist["purch_30d"] = ((is_purch) & (days_ago <= 30)).astype(np.float32)
    hist["purch_90d"] = ((is_purch) & (days_ago <= 90)).astype(np.float32)

    grouped = (
        hist.groupby(["org_idx", "item_idx"], sort=False)
        .agg(
            last_days=("days_ago", "min"),
            p_30d=("purch_30d", "sum"),
            p_90d=("purch_90d", "sum"),
            p_all=("is_purch", "sum"),
            total_ev=("decayed_w", "sum"),
        )
        .reset_index()
    )

    org_item_last_date: Dict[Tuple[int, int], float] = {}
    org_item_purchase_30d: Dict[Tuple[int, int], float] = {}
    org_item_purchase_90d: Dict[Tuple[int, int], float] = {}
    org_item_purchase_all: Dict[Tuple[int, int], float] = {}
    org_item_total_events: Dict[Tuple[int, int], float] = {}

    for row in grouped.itertuples(index=False):
        key = (int(row.org_idx), int(row.item_idx))
        org_item_last_date[key] = float(row.last_days)
        if row.p_30d > 0:
            org_item_purchase_30d[key] = float(row.p_30d)
        if row.p_90d > 0:
            org_item_purchase_90d[key] = float(row.p_90d)
        if row.p_all > 0:
            org_item_purchase_all[key] = float(row.p_all)
        org_item_total_events[key] = float(row.total_ev)

    # Category and supplier affinities per org
    org_cat_affinity = np.zeros((n_orgs, len(cats)), dtype=np.float32)
    org_sup_affinity = np.zeros((n_orgs, len(sups)), dtype=np.float32)
    cat_indices = item_cat_idx[item_idx_arr]
    sup_indices = item_sup_idx[item_idx_arr]
    np.add.at(org_cat_affinity, (org_idx_arr, cat_indices), decayed_w)
    np.add.at(org_sup_affinity, (org_idx_arr, sup_indices), decayed_w)

    cat_sums = org_cat_affinity.sum(axis=1, keepdims=True)
    org_cat_affinity = np.divide(org_cat_affinity, np.maximum(cat_sums, 1e-6))
    sup_sums = org_sup_affinity.sum(axis=1, keepdims=True)
    org_sup_affinity = np.divide(org_sup_affinity, np.maximum(sup_sums, 1e-6))

    # Org average price
    price_num = np.zeros(n_orgs, dtype=np.float32)
    price_den = np.zeros(n_orgs, dtype=np.float32)
    np.add.at(price_num, org_idx_arr, item_prices[item_idx_arr] * decayed_w)
    np.add.at(price_den, org_idx_arr, decayed_w)
    global_avg_price = float(np.mean(item_prices)) if len(item_prices) > 0 else 50.0
    org_avg_price = np.where(price_den > 0, price_num / np.maximum(price_den, 1e-6), global_avg_price)

    # Item popularity (decayed purchases + total count)
    item_popularity = np.zeros(n_items, dtype=np.float32)
    item_purchase_count = np.zeros(n_items, dtype=np.float32)
    np.add.at(item_popularity, item_idx_arr, decayed_w)
    np.add.at(item_purchase_count, item_idx_arr[is_purch], 1.0)
    if item_popularity.max() > 0:
        item_popularity = item_popularity / item_popularity.max()

    # Recent items per org (sorted by recency, newest sequence position, then weight; top 30 unique items)
    hist["_seq_pos"] = np.arange(len(hist), dtype=np.int64)
    hist_sorted = hist.sort_values(
        ["org_idx", "days_ago", "_seq_pos", "decayed_w"],
        ascending=[True, True, False, False],
    )
    hist_unique = hist_sorted.drop_duplicates(subset=["org_idx", "item_idx"], keep="first")
    org_recent_items: Dict[int, List[Tuple[int, float, float]]] = {}
    for row in hist_unique.itertuples(index=False):
        oid = int(row.org_idx)
        lst = org_recent_items.setdefault(oid, [])
        if len(lst) < 30:
            lst.append((int(row.item_idx), float(row.decayed_w), float(row.days_ago)))

    return HistorySnapshot(
        cutoff_date=cutoff_date,
        interaction_matrix=interaction_matrix,
        binary_purchase_matrix=binary_purchase_matrix,
        org_item_last_date=org_item_last_date,
        org_item_purchase_30d=org_item_purchase_30d,
        org_item_purchase_90d=org_item_purchase_90d,
        org_item_purchase_all=org_item_purchase_all,
        org_item_total_events=org_item_total_events,
        org_cat_affinity=org_cat_affinity,
        org_sup_affinity=org_sup_affinity,
        org_avg_price=org_avg_price.astype(np.float32),
        org_recent_items=org_recent_items,
        item_popularity=item_popularity,
        item_purchase_count=item_purchase_count,
        cat_to_idx=cat_to_idx,
        sup_to_idx=sup_to_idx,
        item_cat_idx=item_cat_idx,
        item_sup_idx=item_sup_idx,
        item_prices=item_prices,
    )
