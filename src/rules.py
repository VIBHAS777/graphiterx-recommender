"""Business rules, contractual eligibility, availability checks, and approved alternatives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd


@dataclass
class EligibilityPolicy:
    """Server-enforced procurement rules and contractual supplier/category constraints."""

    blocked_suppliers: Set[str] = field(default_factory=set)
    restricted_categories: Set[str] = field(default_factory=set)
    out_of_stock_items: Set[str] = field(default_factory=set)
    max_unit_price_usd: Optional[float] = None
    allowed_suppliers_only: Optional[Set[str]] = None

    def to_dict(self) -> Dict:
        return {
            "blocked_suppliers": sorted(self.blocked_suppliers),
            "restricted_categories": sorted(self.restricted_categories),
            "out_of_stock_items": sorted(self.out_of_stock_items),
            "max_unit_price_usd": self.max_unit_price_usd,
            "allowed_suppliers_only": (
                sorted(self.allowed_suppliers_only) if self.allowed_suppliers_only is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> "EligibilityPolicy":
        if not data:
            return cls()
        allowed = data.get("allowed_suppliers_only")
        return cls(
            blocked_suppliers=set(data.get("blocked_suppliers") or []),
            restricted_categories=set(data.get("restricted_categories") or []),
            out_of_stock_items=set(data.get("out_of_stock_items") or []),
            max_unit_price_usd=data.get("max_unit_price_usd"),
            allowed_suppliers_only=set(allowed) if allowed is not None else None,
        )


def is_item_eligible(product_row: pd.Series, policy: EligibilityPolicy) -> Tuple[bool, str]:
    """Check whether a single product satisfies all availability and procurement rules."""
    item_id = str(product_row["item_id"])
    supplier_id = str(product_row["supplier_id"])
    category = str(product_row["category"])
    price = float(product_row["reference_price_usd"])
    available = bool(product_row.get("availability", True))

    if not available or item_id in policy.out_of_stock_items:
        return False, "out_of_stock"
    if supplier_id in policy.blocked_suppliers:
        return False, "blocked_supplier"
    if policy.allowed_suppliers_only is not None and supplier_id not in policy.allowed_suppliers_only:
        return False, "non_contract_supplier"
    if category in policy.restricted_categories:
        return False, "restricted_category"
    if policy.max_unit_price_usd is not None and price > policy.max_unit_price_usd:
        return False, "exceeds_price_cap"
    return True, "eligible"


def get_eligible_item_set(products: pd.DataFrame, policy: EligibilityPolicy) -> Set[str]:
    """Return the set of all eligible item_ids under the given policy."""
    mask = pd.Series(True, index=products.index)
    if "availability" in products.columns:
        mask &= products["availability"].astype(bool)
    if policy.out_of_stock_items:
        mask &= ~products["item_id"].isin(policy.out_of_stock_items)
    if policy.blocked_suppliers:
        mask &= ~products["supplier_id"].isin(policy.blocked_suppliers)
    if policy.allowed_suppliers_only is not None:
        mask &= products["supplier_id"].isin(policy.allowed_suppliers_only)
    if policy.restricted_categories:
        mask &= ~products["category"].isin(policy.restricted_categories)
    if policy.max_unit_price_usd is not None:
        mask &= products["reference_price_usd"] <= float(policy.max_unit_price_usd)
    return set(products.loc[mask, "item_id"].tolist())


def filter_ranked_candidates(
    ranked_items: Iterable[Tuple[str, float, Dict]],
    eligible_items: Set[str],
    top_k: int,
    exclude_items: Optional[Set[str]] = None,
) -> List[Tuple[str, float, Dict]]:
    """Enforce eligibility and deduplication before returning top K items."""
    seen: Set[str] = set()
    excluded = exclude_items or set()
    results: List[Tuple[str, float, Dict]] = []
    for item_id, score, meta in ranked_items:
        if item_id in seen or item_id in excluded or item_id not in eligible_items:
            continue
        seen.add(item_id)
        results.append((item_id, float(score), meta))
        if len(results) >= top_k:
            break
    return results


def count_rule_violations(recommended_item_ids: Iterable[str], eligible_items: Set[str]) -> int:
    """Count any recommended SKU that violates eligibility rules (must be 0)."""
    return sum(1 for item_id in recommended_item_ids if item_id not in eligible_items)


def find_approved_alternatives(
    anchor_item_id: str,
    products: pd.DataFrame,
    eligible_items: Set[str],
    limit: int = 5,
) -> List[Dict]:
    """
    Return explicitly approved alternatives using exact structured field matching
    (same category and same price tier, excluding the anchor itself).
    Semantic similarity never implies interchangeability.
    """
    anchor_rows = products[products["item_id"] == anchor_item_id]
    if anchor_rows.empty:
        return []
    anchor = anchor_rows.iloc[0]

    candidates = products[
        (products["item_id"] != anchor_item_id)
        & (products["item_id"].isin(eligible_items))
        & (products["category"] == anchor["category"])
        & (products["price_tier"] == anchor["price_tier"])
    ].copy()

    candidates["price_diff"] = (
        candidates["reference_price_usd"] - float(anchor["reference_price_usd"])
    ).abs()
    candidates = candidates.sort_values("price_diff").head(limit)

    results = []
    for _, row in candidates.iterrows():
        results.append(
            {
                "item_id": row["item_id"],
                "item_name": row["item_name"],
                "category": row["category"],
                "supplier_id": row["supplier_id"],
                "reference_price_usd": float(row["reference_price_usd"]),
                "price_tier": str(row["price_tier"]),
                "match_reason": f"Exact category ({row['category']}) & {row['price_tier']} tier match",
            }
        )
    return results
