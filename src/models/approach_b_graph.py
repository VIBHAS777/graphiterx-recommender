"""Approach B: Graph-based Deep Learning (Option B1: LightGCN, Option B2: Two-Tower)."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from src.config import RANDOM_SEED
from src.features import HistorySnapshot


def _build_norm_adj(interaction_matrix: sparse.csr_matrix, n_orgs: int, n_items: int) -> torch.Tensor:
    """Build bipartite symmetric normalized adjacency matrix D^-0.5 A D^-0.5 as sparse tensor."""
    r = (interaction_matrix > 0).astype(np.float32).tocoo()
    n_nodes = n_orgs + n_items

    rows = np.concatenate([r.row, r.col + n_orgs])
    cols = np.concatenate([r.col + n_orgs, r.row])
    vals = np.ones(len(rows), dtype=np.float32)

    adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    d_mat = sparse.diags(d_inv_sqrt)
    norm_adj = (d_mat @ adj @ d_mat).tocoo()

    indices = torch.tensor(
        np.vstack([norm_adj.row, norm_adj.col]), dtype=torch.long
    )
    values = torch.tensor(norm_adj.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce()


class _LightGCNModule(nn.Module):
    def __init__(self, n_orgs: int, n_items: int, emb_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_orgs = n_orgs
        self.n_items = n_items
        self.n_layers = n_layers
        self.org_emb = nn.Embedding(n_orgs, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.xavier_uniform_(self.org_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, norm_adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ego = torch.cat([self.org_emb.weight, self.item_emb.weight], dim=0)
        all_embs = [ego]
        cur = ego
        for _ in range(self.n_layers):
            cur = torch.sparse.mm(norm_adj, cur)
            all_embs.append(cur)
        final_emb = torch.stack(all_embs, dim=0).mean(dim=0)
        orgs, items = torch.split(final_emb, [self.n_orgs, self.n_items], dim=0)
        return orgs, items


class LightGCNRecommender:
    """Approach B1: LightGCN bipartite graph neural network with BPR loss."""

    model_version = "approach_b1_lightgcn_v1"

    def __init__(
        self,
        n_orgs: int,
        n_items: int,
        org_to_idx: Dict[str, int],
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str],
        emb_dim: int = 64,
        n_layers: int = 3,
    ):
        self.n_orgs = n_orgs
        self.n_items = n_items
        self.org_to_idx = org_to_idx
        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        self.emb_dim = emb_dim
        self.n_layers = n_layers

        self.org_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.training_history: List[Dict[str, float]] = []

    def fit(
        self,
        train_snapshot: HistorySnapshot,
        val_events: Optional[pd.DataFrame] = None,
        epochs: int = 35,
        batch_size: int = 2048,
        lr: float = 5e-3,
        reg: float = 1e-4,
    ) -> "LightGCNRecommender":
        torch.manual_seed(RANDOM_SEED)
        rng = np.random.default_rng(RANDOM_SEED)

        norm_adj = _build_norm_adj(train_snapshot.interaction_matrix, self.n_orgs, self.n_items)

        # Positive interactions from training snapshot
        pos_mat = train_snapshot.interaction_matrix.tocoo()
        pos_orgs = pos_mat.row.astype(np.int64)
        pos_items = pos_mat.col.astype(np.int64)
        pos_weights = np.clip(pos_mat.data, 1.0, 10.0)

        org_pos_sets: List[Set[int]] = [set() for _ in range(self.n_orgs)]
        for o, i in zip(pos_orgs, pos_items):
            org_pos_sets[int(o)].add(int(i))

        # Validation ground truth for early stopping
        val_gt: Dict[int, Set[int]] = {}
        if val_events is not None and not val_events.empty:
            vp = val_events[val_events["event_type"] == "purchase"]
            for row in vp.itertuples(index=False):
                oi = self.org_to_idx.get(row.organization_id)
                ii = self.item_to_idx.get(row.item_id)
                if oi is not None and ii is not None:
                    val_gt.setdefault(oi, set()).add(ii)

        model = _LightGCNModule(self.n_orgs, self.n_items, self.emb_dim, self.n_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        best_val_recall = -1.0
        best_state: Optional[Tuple[np.ndarray, np.ndarray]] = None
        n_edges = len(pos_orgs)

        for epoch in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_edges)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_edges, batch_size):
                idx = perm[start : start + batch_size]
                u_np = pos_orgs[idx]
                p_np = pos_items[idx]
                n_np = np.empty_like(p_np)
                for k, u in enumerate(u_np):
                    cand = int(rng.integers(0, self.n_items))
                    while cand in org_pos_sets[int(u)]:
                        cand = int(rng.integers(0, self.n_items))
                    n_np[k] = cand

                u_t = torch.tensor(u_np, dtype=torch.long)
                p_t = torch.tensor(p_np, dtype=torch.long)
                n_t = torch.tensor(n_np, dtype=torch.long)
                w_t = torch.tensor(np.log1p(pos_weights[idx]), dtype=torch.float32)

                orgs_emb, items_emb = model(norm_adj)
                u_e = orgs_emb[u_t]
                p_e = items_emb[p_t]
                n_e = items_emb[n_t]

                pos_scores = (u_e * p_e).sum(dim=1)
                neg_scores = (u_e * n_e).sum(dim=1)
                bpr_loss = -(F.logsigmoid(pos_scores - neg_scores) * w_t).mean()

                reg_loss = reg * (
                    model.org_emb.weight[u_t].pow(2).sum()
                    + model.item_emb.weight[p_t].pow(2).sum()
                    + model.item_emb.weight[n_t].pow(2).sum()
                ) / len(u_t)

                loss = bpr_loss + reg_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            # Evaluate Recall@10 on validation set
            model.eval()
            with torch.no_grad():
                o_e, i_e = model(norm_adj)
                o_np = o_e.cpu().numpy().astype(np.float32)
                i_np = i_e.cpu().numpy().astype(np.float32)

            val_recall = 0.0
            if val_gt:
                recalls = []
                scores_mat = o_np @ i_np.T
                for oi, gt_set in val_gt.items():
                    top10 = np.argpartition(-scores_mat[oi], 10)[:10]
                    hits = sum(1 for x in top10 if int(x) in gt_set)
                    recalls.append(hits / float(len(gt_set)))
                val_recall = float(np.mean(recalls))

            self.training_history.append(
                {
                    "epoch": float(epoch),
                    "loss": round(epoch_loss / max(n_batches, 1), 4),
                    "val_recall@10": round(val_recall, 4),
                }
            )

            if val_recall >= best_val_recall:
                best_val_recall = val_recall
                best_state = (o_np.copy(), i_np.copy())

        if best_state is not None:
            self.org_embeddings, self.item_embeddings = best_state
        return self

    def score_for_org(
        self,
        org_idx: Optional[int],
        snapshot: HistorySnapshot,
    ) -> np.ndarray:
        assert self.org_embeddings is not None and self.item_embeddings is not None
        if org_idx is None:
            return snapshot.item_popularity.copy()

        graph_scores = (
            self.org_embeddings[org_idx].astype(np.float64) @ self.item_embeddings.T.astype(np.float64)
        ).astype(np.float32)
        # Min-max normalize graph scores
        mn, mx = float(graph_scores.min()), float(graph_scores.max())
        if mx - mn > 1e-8:
            graph_norm = (graph_scores - mn) / (mx - mn)
        else:
            graph_norm = np.zeros_like(graph_scores)

        # Combine with dynamic recent activity & category affinity (Playbook page 5)
        recent_boost = np.zeros(self.n_items, dtype=np.float32)
        for item_idx, w, days_ago in snapshot.org_recent_items.get(org_idx, []):
            recent_boost[item_idx] = max(recent_boost[item_idx], float(np.exp(-days_ago / 90.0)))
        cat_aff = snapshot.org_cat_affinity[org_idx][snapshot.item_cat_idx]

        return (0.75 * graph_norm + 0.15 * recent_boost + 0.10 * cat_aff).astype(np.float32)

    def recommend(
        self,
        org_idx: Optional[int],
        snapshot: HistorySnapshot,
        top_n: int = 150,
        eligible_items: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        scores = self.score_for_org(org_idx, snapshot)
        if eligible_items is not None:
            if not eligible_items:
                return []
            pool = np.array(
                [i for i in range(self.n_items) if self.idx_to_item[i] in eligible_items],
                dtype=np.int64,
            )
            top_indices = pool[np.argsort(-scores[pool])[:top_n]]
        else:
            top_indices = np.argsort(-scores)[:top_n]
        return [
            (
                self.idx_to_item[int(idx)],
                float(scores[idx]),
                {"source": "approach_b1_lightgcn", "graph_affinity": float(scores[idx])},
            )
            for idx in top_indices
        ]


class _TwoTowerModule(nn.Module):
    def __init__(
        self,
        n_orgs: int,
        n_items: int,
        org_feat_dim: int,
        item_feat_dim: int,
        emb_dim: int = 64,
    ):
        super().__init__()
        self.org_id_emb = nn.Embedding(n_orgs, 32)
        self.item_id_emb = nn.Embedding(n_items, 32)

        self.org_tower = nn.Sequential(
            nn.Linear(32 + org_feat_dim, 96),
            nn.ReLU(),
            nn.Linear(96, emb_dim),
        )
        self.item_tower = nn.Sequential(
            nn.Linear(32 + item_feat_dim, 96),
            nn.ReLU(),
            nn.Linear(96, emb_dim),
        )

    def encode_org(self, org_idx: torch.Tensor, org_feats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.org_id_emb(org_idx), org_feats], dim=-1)
        return F.normalize(self.org_tower(x), p=2, dim=-1)

    def encode_item(self, item_idx: torch.Tensor, item_feats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_id_emb(item_idx), item_feats], dim=-1)
        return F.normalize(self.item_tower(x), p=2, dim=-1)


class TwoTowerRecommender:
    """Approach B2: Dual-encoder neural retrieval using org features + product metadata."""

    model_version = "approach_b2_twotower_v1"

    def __init__(
        self,
        n_orgs: int,
        n_items: int,
        org_to_idx: Dict[str, int],
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str],
        emb_dim: int = 64,
    ):
        self.n_orgs = n_orgs
        self.n_items = n_items
        self.org_to_idx = org_to_idx
        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        self.emb_dim = emb_dim

        self.module: Optional[_TwoTowerModule] = None
        self.org_static_feats: Optional[np.ndarray] = None
        self.item_feats: Optional[np.ndarray] = None
        self.item_vectors: Optional[np.ndarray] = None  # Precomputed product tower embeddings
        self.training_history: List[Dict[str, float]] = []

    @staticmethod
    def _build_static_features(
        organizations: pd.DataFrame,
        products: pd.DataFrame,
        org_to_idx: Dict[str, int],
        item_to_idx: Dict[str, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        org_types = sorted(organizations["organization_type"].unique().tolist())
        regions = sorted(organizations["region"].unique().tolist())
        sizes = sorted(organizations["size"].unique().tolist())

        org_static = np.zeros((len(org_to_idx), len(org_types) + len(regions) + len(sizes)), dtype=np.float32)
        for row in organizations.itertuples(index=False):
            oi = org_to_idx[row.organization_id]
            org_static[oi, org_types.index(row.organization_type)] = 1.0
            org_static[oi, len(org_types) + regions.index(row.region)] = 1.0
            org_static[oi, len(org_types) + len(regions) + sizes.index(row.size)] = 1.0

        cats = sorted(products["category"].unique().tolist())
        sups = sorted(products["supplier_id"].unique().tolist())
        p_mean = float(products["reference_price_usd"].mean())
        p_std = float(products["reference_price_usd"].std()) or 1.0

        item_feats = np.zeros((len(item_to_idx), len(cats) + len(sups) + 1), dtype=np.float32)
        for row in products.itertuples(index=False):
            ii = item_to_idx[row.item_id]
            item_feats[ii, cats.index(row.category)] = 1.0
            item_feats[ii, len(cats) + sups.index(row.supplier_id)] = 1.0
            item_feats[ii, -1] = (float(row.reference_price_usd) - p_mean) / p_std

        return org_static, item_feats

    def _build_dynamic_org_feats(self, snapshot: HistorySnapshot) -> np.ndarray:
        assert self.org_static_feats is not None
        avg_p = snapshot.org_avg_price.reshape(-1, 1) / 100.0
        return np.hstack([self.org_static_feats, snapshot.org_cat_affinity, avg_p]).astype(np.float32)

    def fit(
        self,
        train_snapshot: HistorySnapshot,
        organizations: pd.DataFrame,
        products: pd.DataFrame,
        val_events: Optional[pd.DataFrame] = None,
        epochs: int = 30,
        batch_size: int = 1024,
        lr: float = 3e-3,
    ) -> "TwoTowerRecommender":
        torch.manual_seed(RANDOM_SEED)
        rng = np.random.default_rng(RANDOM_SEED)

        self.org_static_feats, self.item_feats = self._build_static_features(
            organizations, products, self.org_to_idx, self.item_to_idx
        )
        org_dyn = self._build_dynamic_org_feats(train_snapshot)

        self.module = _TwoTowerModule(
            n_orgs=self.n_orgs,
            n_items=self.n_items,
            org_feat_dim=org_dyn.shape[1],
            item_feat_dim=self.item_feats.shape[1],
            emb_dim=self.emb_dim,
        )
        optimizer = torch.optim.Adam(self.module.parameters(), lr=lr, weight_decay=1e-5)

        pos_mat = train_snapshot.interaction_matrix.tocoo()
        pos_orgs = pos_mat.row.astype(np.int64)
        pos_items = pos_mat.col.astype(np.int64)

        org_pos_sets: List[Set[int]] = [set() for _ in range(self.n_orgs)]
        for o, i in zip(pos_orgs, pos_items):
            org_pos_sets[int(o)].add(int(i))

        val_gt: Dict[int, Set[int]] = {}
        if val_events is not None and not val_events.empty:
            vp = val_events[val_events["event_type"] == "purchase"]
            for row in vp.itertuples(index=False):
                oi = self.org_to_idx.get(row.organization_id)
                ii = self.item_to_idx.get(row.item_id)
                if oi is not None and ii is not None:
                    val_gt.setdefault(oi, set()).add(ii)

        org_dyn_t = torch.tensor(org_dyn, dtype=torch.float32)
        item_feats_t = torch.tensor(self.item_feats, dtype=torch.float32)
        all_item_idx_t = torch.arange(self.n_items, dtype=torch.long)
        all_org_idx_t = torch.arange(self.n_orgs, dtype=torch.long)

        best_val_recall = -1.0
        best_weights: Optional[Dict[str, torch.Tensor]] = None
        n_edges = len(pos_orgs)
        temperature = 0.15

        for epoch in range(1, epochs + 1):
            self.module.train()
            perm = rng.permutation(n_edges)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_edges, batch_size):
                idx = perm[start : start + batch_size]
                u_np = pos_orgs[idx]
                p_np = pos_items[idx]

                # Sample unobserved negative items (avoiding known positives)
                n_np = np.empty_like(p_np)
                for k, u in enumerate(u_np):
                    cand = int(rng.integers(0, self.n_items))
                    while cand in org_pos_sets[int(u)]:
                        cand = int(rng.integers(0, self.n_items))
                    n_np[k] = cand

                u_t = torch.tensor(u_np, dtype=torch.long)
                p_t = torch.tensor(p_np, dtype=torch.long)
                n_t = torch.tensor(n_np, dtype=torch.long)

                u_vec = self.module.encode_org(u_t, org_dyn_t[u_t])
                p_vec = self.module.encode_item(p_t, item_feats_t[p_t])
                n_vec = self.module.encode_item(n_t, item_feats_t[n_t])

                # Combine BPR pairwise loss with in-batch softmax contrastive signal
                pos_sim = (u_vec * p_vec).sum(dim=1) / temperature
                neg_sim = (u_vec * n_vec).sum(dim=1) / temperature
                bpr = -F.logsigmoid(pos_sim - neg_sim).mean()

                # In-batch InfoNCE (masking same-org positives via diagonal focus)
                logits_ib = (u_vec @ p_vec.T) / temperature
                labels_ib = torch.arange(len(u_t), dtype=torch.long)
                infonce = F.cross_entropy(logits_ib, labels_ib)
                loss = 0.5 * bpr + 0.5 * infonce

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            self.module.eval()
            with torch.no_grad():
                u_all = self.module.encode_org(all_org_idx_t, org_dyn_t).cpu().numpy()
                i_all = self.module.encode_item(all_item_idx_t, item_feats_t).cpu().numpy()

            val_recall = 0.0
            if val_gt:
                scores_mat = u_all @ i_all.T
                recalls = []
                for oi, gt_set in val_gt.items():
                    top10 = np.argpartition(-scores_mat[oi], 10)[:10]
                    recalls.append(sum(1 for x in top10 if int(x) in gt_set) / float(len(gt_set)))
                val_recall = float(np.mean(recalls))

            self.training_history.append(
                {
                    "epoch": float(epoch),
                    "loss": round(epoch_loss / max(n_batches, 1), 4),
                    "val_recall@10": round(val_recall, 4),
                }
            )
            if val_recall >= best_val_recall:
                best_val_recall = val_recall
                best_weights = {k: v.clone() for k, v in self.module.state_dict().items()}

        if best_weights is not None:
            self.module.load_state_dict(best_weights)

        self.module.eval()
        with torch.no_grad():
            self.item_vectors = (
                self.module.encode_item(all_item_idx_t, item_feats_t).cpu().numpy().astype(np.float32)
            )
        return self

    def score_for_org(self, org_idx: Optional[int], snapshot: HistorySnapshot) -> np.ndarray:
        assert self.module is not None and self.item_vectors is not None and self.org_static_feats is not None
        if org_idx is None:
            return snapshot.item_popularity.copy()

        avg_p = np.array([snapshot.org_avg_price[org_idx] / 100.0], dtype=np.float32)
        org_feat = np.concatenate([self.org_static_feats[org_idx], snapshot.org_cat_affinity[org_idx], avg_p])
        with torch.no_grad():
            u_t = torch.tensor([org_idx], dtype=torch.long)
            f_t = torch.tensor(org_feat, dtype=torch.float32).unsqueeze(0)
            u_vec = self.module.encode_org(u_t, f_t).cpu().numpy().ravel()

        scores = (self.item_vectors.astype(np.float64) @ u_vec.astype(np.float64)).astype(np.float32)
        mn, mx = float(scores.min()), float(scores.max())
        if mx - mn > 1e-8:
            scores = (scores - mn) / (mx - mn)
        return scores

    def recommend(
        self,
        org_idx: Optional[int],
        snapshot: HistorySnapshot,
        top_n: int = 150,
        eligible_items: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        scores = self.score_for_org(org_idx, snapshot)
        if eligible_items is not None:
            if not eligible_items:
                return []
            pool = np.array(
                [i for i in range(self.n_items) if self.idx_to_item[i] in eligible_items],
                dtype=np.int64,
            )
            top_indices = pool[np.argsort(-scores[pool])[:top_n]]
        else:
            top_indices = np.argsort(-scores)[:top_n]
        return [
            (
                self.idx_to_item[int(idx)],
                float(scores[idx]),
                {"source": "approach_b2_twotower", "two_tower_sim": float(scores[idx])},
            )
            for idx in top_indices
        ]
