"""Approach A1: Traditional hybrid retrieval (Item-to-Item CF + Content-based + Recency)."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from src.config import HYBRID_WEIGHTS
from src.features import HistorySnapshot
from src.models.popularity import PopularityRecommender


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    mx = float(arr.max())
    mn = float(arr.min())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


class HybridRetriever:
    """
    Combines:
      1) Item-to-item collaborative filtering with minimum co-occurrence support
      2) Content-based filtering (one-hot category/supplier + scaled price + TF-IDF)
      3) Recency-weighted repeat/affinity signal
    """

    model_version = "approach_a_hybrid_v1"

    def __init__(
        self,
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str],
        min_support: int = 3,
        top_neighbors: int = 80,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        self.n_items = len(item_to_idx)
        self.min_support = min_support
        self.top_neighbors = top_neighbors
        self.weights = weights or dict(HYBRID_WEIGHTS)

        self.cf_sim: Optional[sparse.csr_matrix] = None
        self.content_matrix: Optional[np.ndarray] = None  # L2-normalized (n_items, d)
        self.popularity_helper: Optional[PopularityRecommender] = None

    def fit(
        self,
        train_snapshot: HistorySnapshot,
        products: pd.DataFrame,
        popularity_helper: Optional[PopularityRecommender] = None,
    ) -> "HybridRetriever":
        self.popularity_helper = popularity_helper

        # 1) Item-to-item collaborative similarity from sparse org x item matrix
        mat = train_snapshot.interaction_matrix.tocsc()  # (n_orgs, n_items)
        # Binary co-occurrence support
        bin_mat = (mat > 0).astype(np.float32)
        co_occur = (bin_mat.T @ bin_mat).tocsr()

        mat_norm = normalize(mat, norm="l2", axis=0)
        raw_sim = (mat_norm.T @ mat_norm).tocsr()

        # Zero out diagonal and pairs below minimum support threshold
        raw_sim.setdiag(0.0)
        support_mask = (co_occur >= self.min_support).astype(np.float32)
        filtered_sim = raw_sim.multiply(support_mask).tocsr()

        # Keep top_neighbors per item row for clean fast retrieval
        rows, cols, vals = [], [], []
        for i in range(self.n_items):
            start, end = filtered_sim.indptr[i], filtered_sim.indptr[i + 1]
            c = filtered_sim.indices[start:end]
            v = filtered_sim.data[start:end]
            if len(v) > self.top_neighbors:
                top_k_idx = np.argpartition(-v, self.top_neighbors)[: self.top_neighbors]
                c = c[top_k_idx]
                v = v[top_k_idx]
            rows.extend([i] * len(c))
            cols.extend(c.tolist())
            vals.extend(v.tolist())

        self.cf_sim = sparse.csr_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)),
            shape=(self.n_items, self.n_items),
            dtype=np.float32,
        )

        # 2) Content-based feature matrix aligned to item_to_idx order
        ordered_products = products.set_index("item_id").loc[
            [self.idx_to_item[i] for i in range(self.n_items)]
        ]

        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_sup_feat = ohe.fit_transform(ordered_products[["category", "supplier_id"]])

        scaler = StandardScaler()
        price_feat = scaler.fit_transform(ordered_products[["reference_price_usd"]].to_numpy())

        text_corpus = (
            ordered_products["category"].astype(str) + " " + ordered_products["item_name"].astype(str)
        ).tolist()
        tfidf = TfidfVectorizer(max_features=128, ngram_range=(1, 2))
        text_feat = tfidf.fit_transform(text_corpus).toarray()

        # Combine structured attributes with controlled weights
        combined = np.hstack([cat_sup_feat * 1.5, price_feat * 0.5, text_feat * 1.0]).astype(
            np.float32
        )
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        self.content_matrix = np.divide(combined, np.maximum(norms, 1e-8)).astype(np.float32)

        return self

    def score_for_org(
        self,
        org_idx: Optional[int],
        snapshot: HistorySnapshot,
        organization_type: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        products: Optional[pd.DataFrame] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute CF, content, recency, and weighted combined scores over all items."""
        assert self.cf_sim is not None and self.content_matrix is not None

        if org_idx is None or org_idx not in snapshot.org_recent_items or not snapshot.org_recent_items[org_idx]:
            # Cold-start organization fallback
            pop = (
                self.popularity_helper.score_all(
                    snapshot=snapshot,
                    organization_type=organization_type,
                    preferred_categories=preferred_categories,
                    products=products,
                )
                if self.popularity_helper is not None
                else snapshot.item_popularity.copy()
            )
            zeros = np.zeros(self.n_items, dtype=np.float32)
            return {
                "cf": zeros,
                "content": pop.astype(np.float32),
                "recency": zeros,
                "combined": _minmax_norm(pop),
            }

        org_vec = snapshot.interaction_matrix.getrow(org_idx)  # (1, n_items)
        cf_raw = np.asarray(org_vec.dot(self.cf_sim).todense()).ravel().astype(np.float32)

        # Build org content profile from recent weighted items
        recent = snapshot.org_recent_items[org_idx]
        profile = np.zeros(self.content_matrix.shape[1], dtype=np.float32)
        recency_raw = np.zeros(self.n_items, dtype=np.float32)

        for item_idx, w, days_ago in recent:
            profile += w * self.content_matrix[item_idx]
            recency_raw[item_idx] = max(recency_raw[item_idx], w * float(np.exp(-days_ago / 90.0)))

        # Also boost items sharing org's top category/supplier affinity softly in recency
        cat_aff = snapshot.org_cat_affinity[org_idx][snapshot.item_cat_idx]
        recency_raw = recency_raw + 0.25 * cat_aff

        p_norm = float(np.linalg.norm(profile))
        if p_norm > 1e-8:
            profile /= p_norm
        content_raw = (
            self.content_matrix.astype(np.float64) @ profile.astype(np.float64)
        ).astype(np.float32)

        cf_norm = _minmax_norm(cf_raw)
        content_norm = _minmax_norm(content_raw)
        recency_norm = _minmax_norm(recency_raw)

        combined = (
            self.weights["cf"] * cf_norm
            + self.weights["content"] * content_norm
            + self.weights["recency"] * recency_norm
        ).astype(np.float32)

        return {
            "cf": cf_norm,
            "content": content_norm,
            "recency": recency_norm,
            "combined": combined,
        }

    def score_for_anchor_item(self, anchor_item_id: str) -> Dict[str, np.ndarray]:
        """Product detail page mode: retrieve neighbors anchored on current SKU."""
        assert self.cf_sim is not None and self.content_matrix is not None
        anchor_idx = self.item_to_idx.get(anchor_item_id)
        if anchor_idx is None:
            zeros = np.zeros(self.n_items, dtype=np.float32)
            return {"cf": zeros, "content": zeros, "recency": zeros, "combined": zeros}

        cf_raw = np.asarray(self.cf_sim.getrow(anchor_idx).todense()).ravel().astype(np.float32)
        content_raw = (
            self.content_matrix.astype(np.float64) @ self.content_matrix[anchor_idx].astype(np.float64)
        ).astype(np.float32)
        cf_norm = _minmax_norm(cf_raw)
        content_norm = _minmax_norm(content_raw)
        combined = (0.6 * cf_norm + 0.4 * content_norm).astype(np.float32)
        combined[anchor_idx] = -1.0
        return {
            "cf": cf_norm,
            "content": content_norm,
            "recency": np.zeros(self.n_items, dtype=np.float32),
            "combined": combined,
        }

    def retrieve_candidates(
        self,
        org_idx: Optional[int],
        snapshot: HistorySnapshot,
        n_candidates: int = 150,
        organization_type: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        products: Optional[pd.DataFrame] = None,
        eligible_items: Optional[Set[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Generate candidate item indices and component scores for downstream ranking."""
        scores = self.score_for_org(
            org_idx=org_idx,
            snapshot=snapshot,
            organization_type=organization_type,
            preferred_categories=preferred_categories,
            products=products,
        )
        if eligible_items is not None:
            if not eligible_items:
                return np.array([], dtype=np.int64), scores
            pool = np.array(
                [i for i in range(self.n_items) if self.idx_to_item[i] in eligible_items],
                dtype=np.int64,
            )
        else:
            pool = np.arange(self.n_items, dtype=np.int64)

        per_source = min(len(pool), max(40, n_candidates // 2))
        cf_top = pool[np.argsort(-scores["cf"][pool])[:per_source]]
        content_top = pool[np.argsort(-scores["content"][pool])[:per_source]]
        pop_top = pool[np.argsort(-snapshot.item_popularity[pool])[: min(len(pool), 40)]]
        combined_top = pool[np.argsort(-scores["combined"][pool])[: min(len(pool), n_candidates)]]

        cand_set = np.unique(np.concatenate([combined_top, cf_top, content_top, pop_top]))
        # Trim to n_candidates ordered by combined score
        order = np.argsort(-scores["combined"][cand_set])[:n_candidates]
        return cand_set[order], scores

    def recommend(
        self,
        org_idx: Optional[int],
        snapshot: HistorySnapshot,
        top_n: int = 150,
        anchor_item_id: Optional[str] = None,
        organization_type: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        products: Optional[pd.DataFrame] = None,
        eligible_items: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        if anchor_item_id:
            scores = self.score_for_anchor_item(anchor_item_id)
        else:
            scores = self.score_for_org(
                org_idx=org_idx,
                snapshot=snapshot,
                organization_type=organization_type,
                preferred_categories=preferred_categories,
                products=products,
            )

        combined = scores["combined"]
        if eligible_items is not None:
            if not eligible_items:
                return []
            pool = np.array(
                [
                    i
                    for i in range(self.n_items)
                    if self.idx_to_item[i] in eligible_items and self.idx_to_item[i] != anchor_item_id
                ],
                dtype=np.int64,
            )
            top_indices = pool[np.argsort(-combined[pool])[:top_n]]
        else:
            top_indices = np.argsort(-combined)[:top_n]
        results = []
        for idx in top_indices:
            i = int(idx)
            results.append(
                (
                    self.idx_to_item[i],
                    float(combined[i]),
                    {
                        "source": "approach_a_hybrid",
                        "cf_score": float(scores["cf"][i]),
                        "content_score": float(scores["content"][i]),
                        "recency_score": float(scores["recency"][i]),
                    },
                )
            )
        return results
