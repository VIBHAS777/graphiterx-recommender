"""Eligible popularity baseline and onboarding cold-start helper."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.features import HistorySnapshot


class PopularityRecommender:
    """Recommends globally popular eligible SKUs, optionally conditioned on org type."""

    model_version = "baseline_popularity_v1"

    def __init__(self, n_items: int, item_to_idx: Dict[str, int], idx_to_item: Dict[int, str]):
        self.n_items = n_items
        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        self.global_scores = np.zeros(n_items, dtype=np.float32)
        self.org_type_scores: Dict[str, np.ndarray] = {}

    def fit(self, train_events: pd.DataFrame, snapshot: HistorySnapshot) -> "PopularityRecommender":
        self.global_scores = snapshot.item_popularity.copy()

        # Segment-level popularity by organization_type for cold-start onboarding
        for org_type, grp in train_events.groupby("organization_type"):
            vec = np.zeros(self.n_items, dtype=np.float32)
            counts = grp.groupby("item_id")["event_weight"].sum()
            for item_id, w in counts.items():
                idx = self.item_to_idx.get(item_id)
                if idx is not None:
                    vec[idx] = float(w)
            if vec.max() > 0:
                vec /= vec.max()
            self.org_type_scores[str(org_type)] = vec
        return self

    def score_all(
        self,
        snapshot: Optional[HistorySnapshot] = None,
        organization_type: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        products: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        scores = snapshot.item_popularity.copy() if snapshot is not None else self.global_scores.copy()
        if organization_type and organization_type in self.org_type_scores:
            scores = 0.6 * scores + 0.4 * self.org_type_scores[organization_type]
        if preferred_categories and products is not None:
            cat_boost = products["category"].isin(preferred_categories).to_numpy(dtype=np.float32) * 0.25
            scores = scores + cat_boost
        return scores

    def recommend(
        self,
        snapshot: Optional[HistorySnapshot] = None,
        organization_type: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        products: Optional[pd.DataFrame] = None,
        top_n: int = 100,
        eligible_items: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        scores = self.score_all(snapshot, organization_type, preferred_categories, products)
        if eligible_items is not None:
            if not eligible_items:
                return []
            mask = np.array(
                [self.idx_to_item[i] in eligible_items for i in range(self.n_items)], dtype=bool
            )
            eligible_idx = np.flatnonzero(mask)
            order = eligible_idx[np.argsort(-scores[eligible_idx])[:top_n]]
        else:
            order = np.argsort(-scores)[:top_n]
        return [
            (
                self.idx_to_item[int(idx)],
                float(scores[idx]),
                {"source": "popularity", "popularity_score": float(scores[idx])},
            )
            for idx in order
        ]
