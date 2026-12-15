"""Approach A2: LightGBM LambdaMART ranker built atop Approach A candidate retrieval."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import LGBM_RELEVANCE_LABELS, RANDOM_SEED
from src.features import HistorySnapshot, build_history_snapshot
from src.models.approach_a_hybrid import HybridRetriever

FEATURE_NAMES = [
    "cf_score",
    "content_score",
    "recency_score",
    "hybrid_combined_score",
    "purch_30d",
    "purch_90d",
    "purch_all",
    "total_decayed_events",
    "days_since_last",
    "has_interacted",
    "cat_affinity",
    "sup_affinity",
    "item_popularity",
    "item_purchase_count",
    "reference_price_usd",
    "price_ratio_to_org_avg",
    "org_type_code",
    "org_size_code",
]

ORG_TYPE_MAP = {"Clinic": 0.0, "Hospital": 1.0, "Pharmacy": 2.0}
ORG_SIZE_MAP = {"Small": 0.0, "Medium": 1.0, "Large": 2.0}


def extract_candidate_features(
    org_idx: Optional[int],
    org_meta: Dict[str, str],
    candidate_indices: np.ndarray,
    retriever_scores: Dict[str, np.ndarray],
    snapshot: HistorySnapshot,
) -> np.ndarray:
    """Build dense feature matrix (n_candidates, n_features) strictly from snapshot."""
    n = len(candidate_indices)
    feats = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)

    org_type_code = ORG_TYPE_MAP.get(org_meta.get("organization_type", "Hospital"), 1.0)
    org_size_code = ORG_SIZE_MAP.get(org_meta.get("size", "Medium"), 1.0)

    if org_idx is not None and org_idx < len(snapshot.org_avg_price):
        org_avg_p = float(snapshot.org_avg_price[org_idx])
    else:
        org_avg_p = float(np.mean(snapshot.item_prices)) if len(snapshot.item_prices) else 50.0
    org_avg_p = max(org_avg_p, 1.0)

    cf_arr = retriever_scores["cf"]
    content_arr = retriever_scores["content"]
    recency_arr = retriever_scores["recency"]
    comb_arr = retriever_scores["combined"]

    for row_i, item_idx_np in enumerate(candidate_indices):
        item_idx = int(item_idx_np)
        key = (org_idx, item_idx) if org_idx is not None else (-1, -1)

        if org_idx is not None and key in snapshot.org_item_last_date:
            days_last = snapshot.org_item_last_date[key]
            has_interacted = 1.0
        else:
            days_last = 999.0
            has_interacted = 0.0

        p30 = snapshot.org_item_purchase_30d.get(key, 0.0)
        p90 = snapshot.org_item_purchase_90d.get(key, 0.0)
        pall = snapshot.org_item_purchase_all.get(key, 0.0)
        tot_ev = snapshot.org_item_total_events.get(key, 0.0)

        cat_i = int(snapshot.item_cat_idx[item_idx])
        sup_i = int(snapshot.item_sup_idx[item_idx])
        cat_aff = float(snapshot.org_cat_affinity[org_idx, cat_i]) if org_idx is not None else 0.0
        sup_aff = float(snapshot.org_sup_affinity[org_idx, sup_i]) if org_idx is not None else 0.0

        price = float(snapshot.item_prices[item_idx])
        feats[row_i] = [
            float(cf_arr[item_idx]),
            float(content_arr[item_idx]),
            float(recency_arr[item_idx]),
            float(comb_arr[item_idx]),
            p30,
            p90,
            pall,
            tot_ev,
            days_last,
            has_interacted,
            cat_aff,
            sup_aff,
            float(snapshot.item_popularity[item_idx]),
            float(snapshot.item_purchase_count[item_idx]),
            price,
            price / org_avg_p,
            org_type_code,
            org_size_code,
        ]
    return feats


class LightGBMRankerModel:
    """Approach A2: LightGBM LambdaMART learning-to-rank over retrieved candidates."""

    model_version = "approach_a_lgbm_v1"

    def __init__(
        self,
        retriever: HybridRetriever,
        org_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str],
        item_to_idx: Dict[str, int],
        n_candidates: int = 150,
    ):
        self.retriever = retriever
        self.org_to_idx = org_to_idx
        self.idx_to_item = idx_to_item
        self.item_to_idx = item_to_idx
        self.n_candidates = n_candidates
        self.ranker: Optional[lgb.LGBMRanker] = None
        self.feature_importances: Dict[str, float] = {}

    def _build_ranking_dataset(
        self,
        events: pd.DataFrame,
        products: pd.DataFrame,
        organizations: pd.DataFrame,
        windows: List[Tuple[str, str, str]],
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Construct chronological (snapshot_cutoff, label_start, label_end) ranking groups.
        No future leakage: features use strictly events <= snapshot_cutoff.
        """
        org_meta_lookup = organizations.set_index("organization_id").to_dict(orient="index")
        x_blocks: List[np.ndarray] = []
        y_blocks: List[np.ndarray] = []
        groups: List[int] = []

        for cutoff_str, label_start_str, label_end_str in windows:
            cutoff_ts = pd.Timestamp(cutoff_str)
            label_start_ts = pd.Timestamp(label_start_str)
            label_end_ts = pd.Timestamp(label_end_str)

            snap = build_history_snapshot(
                events=events,
                products=products,
                org_to_idx=self.org_to_idx,
                item_to_idx=self.item_to_idx,
                cutoff_date=cutoff_ts,
            )
            # Fit a point-in-time retriever strictly on events <= cutoff_ts (zero training-window leakage)
            window_retriever = HybridRetriever(
                item_to_idx=self.item_to_idx,
                idx_to_item=self.idx_to_item,
                min_support=self.retriever.min_support,
                top_neighbors=self.retriever.top_neighbors,
                weights=self.retriever.weights,
            ).fit(snap, products, popularity_helper=self.retriever.popularity_helper)

            future = events[(events["date"] >= label_start_ts) & (events["date"] <= label_end_ts)].copy()
            future["rel"] = future["event_type"].map(LGBM_RELEVANCE_LABELS).fillna(0).astype(int)
            # Max relevance per (org, item) in future window
            rel_lookup = (
                future.groupby(["organization_id", "item_id"])["rel"].max().to_dict()
            )

            for org_id, org_idx in self.org_to_idx.items():
                cand_indices, ret_scores = window_retriever.retrieve_candidates(
                    org_idx=org_idx,
                    snapshot=snap,
                    n_candidates=self.n_candidates,
                    products=products,
                )
                labels = np.array(
                    [
                        rel_lookup.get((org_id, self.idx_to_item[int(i_idx)]), 0)
                        for i_idx in cand_indices
                    ],
                    dtype=np.int32,
                )
                # Keep groups that have at least one positive signal for lambdarank
                if labels.max() == 0:
                    continue

                feats = extract_candidate_features(
                    org_idx=org_idx,
                    org_meta=org_meta_lookup.get(org_id, {}),
                    candidate_indices=cand_indices,
                    retriever_scores=ret_scores,
                    snapshot=snap,
                )
                x_blocks.append(feats)
                y_blocks.append(labels)
                groups.append(len(cand_indices))

        X = np.vstack(x_blocks)
        y = np.concatenate(y_blocks)
        return X, y, groups

    def fit(
        self,
        train_and_val_events: pd.DataFrame,
        products: pd.DataFrame,
        organizations: pd.DataFrame,
    ) -> "LightGBMRankerModel":
        # Train on 2023-2024 semi-annual windows using strictly <= 2024-12-31
        train_windows = [
            ("2023-06-30", "2023-07-01", "2023-12-31"),
            ("2023-12-31", "2024-01-01", "2024-06-30"),
            ("2024-06-30", "2024-07-01", "2024-12-31"),
        ]
        # Validate on 2025 using strictly <= 2024-12-31 snapshot
        val_windows = [
            ("2024-12-31", "2025-01-01", "2025-12-31"),
        ]

        X_train, y_train, g_train = self._build_ranking_dataset(
            train_and_val_events[train_and_val_events["date"] <= pd.Timestamp("2024-12-31")],
            products,
            organizations,
            train_windows,
        )
        X_val, y_val, g_val = self._build_ranking_dataset(
            train_and_val_events,
            products,
            organizations,
            val_windows,
        )

        self.ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )

        self.ranker.fit(
            X_train,
            y_train,
            group=g_train,
            eval_set=[(X_val, y_val)],
            eval_group=[g_val],
            eval_at=[10],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )

        imps = self.ranker.feature_importances_
        total = float(np.sum(imps)) or 1.0
        self.feature_importances = {
            name: round(float(val) / total, 4)
            for name, val in sorted(zip(FEATURE_NAMES, imps), key=lambda x: -x[1])
        }
        return self

    def recommend(
        self,
        org_idx: Optional[int],
        org_meta: Dict[str, str],
        snapshot: HistorySnapshot,
        products: pd.DataFrame,
        top_n: int = 150,
        organization_type: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        eligible_items: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        assert self.ranker is not None

        cand_indices, ret_scores = self.retriever.retrieve_candidates(
            org_idx=org_idx,
            snapshot=snapshot,
            n_candidates=self.n_candidates,
            organization_type=organization_type,
            preferred_categories=preferred_categories,
            products=products,
            eligible_items=eligible_items,
        )
        if len(cand_indices) == 0:
            return []
        feats = extract_candidate_features(
            org_idx=org_idx,
            org_meta=org_meta,
            candidate_indices=cand_indices,
            retriever_scores=ret_scores,
            snapshot=snapshot,
        )
        lgb_scores = self.ranker.predict(feats)
        order = np.argsort(-lgb_scores)[:top_n]

        results = []
        for pos in order:
            i_idx = int(cand_indices[pos])
            results.append(
                (
                    self.idx_to_item[i_idx],
                    float(lgb_scores[pos]),
                    {
                        "source": "approach_a_lgbm",
                        "cf_score": float(ret_scores["cf"][i_idx]),
                        "content_score": float(ret_scores["content"][i_idx]),
                        "recency_score": float(ret_scores["recency"][i_idx]),
                        "purch_all": float(feats[pos, FEATURE_NAMES.index("purch_all")]),
                        "cat_affinity": float(feats[pos, FEATURE_NAMES.index("cat_affinity")]),
                    },
                )
            )
        return results
