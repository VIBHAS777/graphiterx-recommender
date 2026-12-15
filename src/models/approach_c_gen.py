"""Approach C: OneRec-inspired Generative Recommendation with Residual K-Means Semantic IDs."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from src.config import RANDOM_SEED
from src.features import HistorySnapshot

# Token vocabulary layout:
# 0: PAD
# 1: BOS
# 2..2+K-1: Level 1 codes
# 2+K..2+2K-1: Level 2 codes
# 2+2K..2+3K-1: Level 3 codes
# 2+3K..2+3K+MAX_COLLISION-1: Level 4 collision-resolution codes

EVENT_TYPE_TO_ID = {
    "pad": 0,
    "view": 1,
    "search_result_click": 2,
    "cart_add": 3,
    "purchase": 4,
}


class SemanticIDTokenizer:
    """
    Fits 3-level Residual K-Means on catalogue metadata + train collaborative signal
    and adds a 4th collision-resolution token for bijective SKU <-> Semantic ID mapping.
    """

    def __init__(self, n_clusters: int = 16, version: str = "semid_v1"):
        self.n_clusters = n_clusters
        self.version = version
        self.pad_token = 0
        self.bos_token = 1
        self.n_levels = 4

        self.max_collision = 1
        self.item_to_code: Dict[str, Tuple[int, int, int, int]] = {}
        self.code_to_item: Dict[Tuple[int, int, int, int], str] = {}
        self.valid_trie: Dict[int, Dict] = {}

    @property
    def vocab_size(self) -> int:
        return 2 + 3 * self.n_clusters + self.max_collision

    def _level_offset(self, level: int) -> int:
        if level < 3:
            return 2 + level * self.n_clusters
        return 2 + 3 * self.n_clusters

    def fit(
        self,
        products: pd.DataFrame,
        train_snapshot: HistorySnapshot,
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str],
    ) -> "SemanticIDTokenizer":
        n_items = len(item_to_idx)
        ordered = products.set_index("item_id").loc[[idx_to_item[i] for i in range(n_items)]]

        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_sup = ohe.fit_transform(ordered[["category", "supplier_id"]])
        price = StandardScaler().fit_transform(ordered[["reference_price_usd"]].to_numpy())
        tfidf = TfidfVectorizer(max_features=64).fit_transform(
            (ordered["category"] + " " + ordered["item_name"]).tolist()
        ).toarray()

        # Include collaborative structure from training interaction matrix (fit on train only)
        cf_mat = train_snapshot.interaction_matrix.T  # (n_items, n_orgs)
        svd = TruncatedSVD(n_components=32, random_state=RANDOM_SEED)
        cf_emb = normalize(svd.fit_transform(cf_mat), norm="l2")

        emb = np.hstack([cat_sup * 1.5, price * 0.5, tfidf * 1.0, cf_emb * 1.2]).astype(np.float32)

        # Residual K-Means (3 levels)
        residual = emb.copy()
        raw_codes = np.zeros((n_items, 3), dtype=np.int32)
        for lvl in range(3):
            km = KMeans(n_clusters=self.n_clusters, random_state=RANDOM_SEED + lvl, n_init=10)
            labels = km.fit_predict(residual)
            raw_codes[:, lvl] = labels
            residual = residual - km.cluster_centers_[labels]

        # Collision resolution for 4th token
        prefix_counts: Dict[Tuple[int, int, int], int] = {}
        collision_tokens = np.zeros(n_items, dtype=np.int32)
        for i in range(n_items):
            p = (int(raw_codes[i, 0]), int(raw_codes[i, 1]), int(raw_codes[i, 2]))
            cnt = prefix_counts.get(p, 0)
            collision_tokens[i] = cnt
            prefix_counts[p] = cnt + 1

        self.max_collision = max(1, int(collision_tokens.max()) + 1)
        self.item_to_code.clear()
        self.code_to_item.clear()
        self.valid_trie = {}

        for i in range(n_items):
            item_id = idx_to_item[i]
            t0 = self._level_offset(0) + int(raw_codes[i, 0])
            t1 = self._level_offset(1) + int(raw_codes[i, 1])
            t2 = self._level_offset(2) + int(raw_codes[i, 2])
            t3 = self._level_offset(3) + int(collision_tokens[i])
            code = (t0, t1, t2, t3)
            self.item_to_code[item_id] = code
            self.code_to_item[code] = item_id

            node = self.valid_trie
            for tok in code:
                node = node.setdefault(tok, {})

        return self

    def human_readable_code(self, item_id: str) -> str:
        code = self.item_to_code.get(item_id)
        if not code:
            return "UNMAPPED"
        c0 = code[0] - self._level_offset(0)
        c1 = code[1] - self._level_offset(1)
        c2 = code[2] - self._level_offset(2)
        c3 = code[3] - self._level_offset(3)
        return f"C{c0:02d}-C{c1:02d}-C{c2:02d}-#{c3}"


class _OneRecTransformer(nn.Module):
    """Compact encoder-decoder Transformer for semantic product ID generation."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        max_enc_len: int = 100,
        max_dec_len: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.event_emb = nn.Embedding(len(EVENT_TYPE_TO_ID), d_model, padding_idx=0)
        self.enc_pos_emb = nn.Embedding(max_enc_len, d_model)
        self.dec_pos_emb = nn.Embedding(max_dec_len, d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Linear(d_model, vocab_size)

    def encode(self, src_tokens: torch.Tensor, src_event_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = src_tokens.shape
        pos = torch.arange(L, device=src_tokens.device).unsqueeze(0).expand(B, L)
        src_pad_mask = src_tokens == 0
        x = (self.tok_emb(src_tokens) + self.event_emb(src_event_ids) + self.enc_pos_emb(pos)) * math.sqrt(
            self.d_model
        )
        memory = self.transformer.encoder(x, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask

    def decode_step(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T = tgt_tokens.shape
        pos = torch.arange(T, device=tgt_tokens.device).unsqueeze(0).expand(B, T)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_tokens.device)
        y = (self.tok_emb(tgt_tokens) + self.dec_pos_emb(pos)) * math.sqrt(self.d_model)
        out = self.transformer.decoder(
            y, memory, tgt_mask=tgt_mask, memory_key_padding_mask=src_pad_mask
        )
        return self.out_proj(out)

    def forward(
        self,
        src_tokens: torch.Tensor,
        src_event_ids: torch.Tensor,
        tgt_tokens: torch.Tensor,
    ) -> torch.Tensor:
        memory, src_pad_mask = self.encode(src_tokens, src_event_ids)
        return self.decode_step(tgt_tokens, memory, src_pad_mask)


class GenerativeOneRecRecommender:
    """
    Approach C: Semantic Product IDs + OneRec-inspired Encoder-Decoder Transformer
    with constrained trie beam search for guaranteed valid catalogue generation.
    """

    model_version = "approach_c_onerec_v1"

    def __init__(
        self,
        tokenizer: SemanticIDTokenizer,
        max_history_items: int = 15,
        d_model: int = 128,
        num_layers: int = 2,
    ):
        self.tokenizer = tokenizer
        self.max_history_items = max_history_items
        self.max_enc_len = max_history_items * 4
        self.d_model = d_model
        self.num_layers = num_layers
        self.model: Optional[_OneRecTransformer] = None
        self.training_history: List[Dict[str, float]] = []

    def _encode_sequence(
        self, event_seq: List[Tuple[str, str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert [(item_id, event_type), ...] into fixed-length token & event_type arrays."""
        recent = event_seq[-self.max_history_items :]
        tokens: List[int] = []
        ev_ids: List[int] = []
        for item_id, ev_type in recent:
            code = self.tokenizer.item_to_code.get(item_id)
            if code is None:
                continue
            eid = EVENT_TYPE_TO_ID.get(ev_type, 1)
            tokens.extend(code)
            ev_ids.extend([eid] * 4)

        tokens = tokens[-self.max_enc_len :]
        ev_ids = ev_ids[-self.max_enc_len :]
        pad_len = self.max_enc_len - len(tokens)
        if pad_len > 0:
            # Left-pad so most recent items align consistently near the right
            tokens = [0] * pad_len + tokens
            ev_ids = [0] * pad_len + ev_ids

        return np.array(tokens, dtype=np.int64), np.array(ev_ids, dtype=np.int64)

    def _build_training_sequences(
        self, events: pd.DataFrame, max_per_org: int = 35
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build chronological next-purchase training examples [P12, P31, P08] -> P44 across all orgs."""
        src_toks, src_evs, tgt_codes = [], [], []
        events_sorted = events.sort_values(["organization_id", "date", "event_id"])

        for _, grp in events_sorted.groupby("organization_id", sort=False):
            seq: List[Tuple[str, str]] = []
            org_samples: List[Tuple[np.ndarray, np.ndarray, List[int]]] = []
            for row in grp.itertuples(index=False):
                if row.event_type == "purchase" and len(seq) >= 3:
                    code = self.tokenizer.item_to_code.get(row.item_id)
                    if code is not None:
                        s_tok, s_ev = self._encode_sequence(seq)
                        org_samples.append((s_tok, s_ev, [self.tokenizer.bos_token, *code]))
                seq.append((row.item_id, row.event_type))
            for s_tok, s_ev, t_code in org_samples[-max_per_org:]:
                src_toks.append(s_tok)
                src_evs.append(s_ev)
                tgt_codes.append(t_code)

        return (
            np.stack(src_toks),
            np.stack(src_evs),
            np.array(tgt_codes, dtype=np.int64),
        )

    def fit(
        self,
        train_events: pd.DataFrame,
        val_events: Optional[pd.DataFrame] = None,
        epochs: int = 6,
        batch_size: int = 256,
        lr: float = 2e-3,
    ) -> "GenerativeOneRecRecommender":
        torch.manual_seed(RANDOM_SEED)
        rng = np.random.default_rng(RANDOM_SEED)

        X_tok, X_ev, Y_tgt = self._build_training_sequences(train_events)

        # Build validation sequences (chronological: train history -> val purchases)
        val_samples: List[Tuple[str, List[Tuple[str, str]], set]] = []
        if val_events is not None and not val_events.empty:
            val_p = val_events[val_events["event_type"] == "purchase"]
            train_hist_map: Dict[str, List[Tuple[str, str]]] = {}
            for oid, grp in train_events.sort_values(["date", "event_id"]).groupby("organization_id"):
                train_hist_map[oid] = list(zip(grp["item_id"], grp["event_type"]))

            val_gt_map: Dict[str, set] = {}
            for oid, grp in val_p.groupby("organization_id"):
                val_gt_map[oid] = set(grp["item_id"].tolist())

            for oid in list(val_gt_map.keys())[:40]:
                hist = train_hist_map.get(oid, [])
                if hist:
                    val_samples.append((oid, hist, val_gt_map[oid]))

        self.model = _OneRecTransformer(
            vocab_size=self.tokenizer.vocab_size,
            d_model=self.d_model,
            nhead=4,
            num_layers=self.num_layers,
            max_enc_len=self.max_enc_len,
            max_dec_len=5,
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        n_samples = len(X_tok)
        best_val_ndcg = -1.0
        best_weights: Optional[Dict[str, torch.Tensor]] = None

        for epoch in range(1, epochs + 1):
            self.model.train()
            perm = rng.permutation(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                s_tok = torch.tensor(X_tok[idx], dtype=torch.long)
                s_ev = torch.tensor(X_ev[idx], dtype=torch.long)
                tgt = torch.tensor(Y_tgt[idx], dtype=torch.long)

                tgt_in = tgt[:, :-1]  # [BOS, c1, c2, c3]
                tgt_out = tgt[:, 1:]  # [c1, c2, c3, c4]

                logits = self.model(s_tok, s_ev, tgt_in)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            # Validation NDCG@10 check
            val_ndcg = 0.0
            if val_samples:
                ndcgs = []
                for _, hist, gt in val_samples:
                    preds = self.generate_top_k(hist, beam_size=20, top_n=10)
                    dcg = 0.0
                    for rank_i, (item_id, _, _) in enumerate(preds[:10]):
                        if item_id in gt:
                            dcg += 1.0 / math.log2(rank_i + 2)
                    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(gt), 10)))
                    ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
                val_ndcg = float(np.mean(ndcgs))

            self.training_history.append(
                {
                    "epoch": float(epoch),
                    "loss": round(epoch_loss / max(n_batches, 1), 4),
                    "val_ndcg@10": round(val_ndcg, 4),
                }
            )
            print(f"      [OneRec] epoch {epoch}/{epochs}: loss={self.training_history[-1]['loss']:.4f}, val_ndcg@10={val_ndcg:.4f}", flush=True)
            if val_ndcg >= best_val_ndcg:
                best_val_ndcg = val_ndcg
                best_weights = {k: v.clone() for k, v in self.model.state_dict().items()}

        if best_weights is not None:
            self.model.load_state_dict(best_weights)
        return self

    def generate_top_k(
        self,
        event_seq: List[Tuple[str, str]],
        beam_size: int = 50,
        top_n: int = 50,
    ) -> List[Tuple[str, float, Dict]]:
        """Constrained beam search over valid catalogue trie -> guaranteed valid SKUs."""
        assert self.model is not None
        if not event_seq:
            return []

        self.model.eval()
        s_tok_np, s_ev_np = self._encode_sequence(event_seq)
        if int(s_tok_np.sum()) == 0:
            return []

        s_tok = torch.tensor(s_tok_np, dtype=torch.long).unsqueeze(0)
        s_ev = torch.tensor(s_ev_np, dtype=torch.long).unsqueeze(0)

        with torch.no_grad():
            memory, src_pad_mask = self.model.encode(s_tok, s_ev)

            # Beam state: (prefix_tokens_list, cumulative_log_prob, trie_node)
            beams: List[Tuple[List[int], float, Dict]] = [
                ([self.tokenizer.bos_token], 0.0, self.tokenizer.valid_trie)
            ]

            for step in range(4):
                # Batch evaluate all active beams at current decoding step
                tgt_batch = torch.tensor([b[0] for b in beams], dtype=torch.long)
                mem_exp = memory.expand(len(beams), -1, -1)
                mask_exp = src_pad_mask.expand(len(beams), -1)

                logits = self.model.decode_step(tgt_batch, mem_exp, mask_exp)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1).cpu().numpy()

                candidates: List[Tuple[List[int], float, Dict]] = []
                for b_idx, (seq_toks, score, node) in enumerate(beams):
                    if not node:
                        continue
                    valid_next = list(node.keys())
                    lp_row = log_probs[b_idx]
                    for tok in valid_next:
                        candidates.append((seq_toks + [tok], score + float(lp_row[tok]), node[tok]))

                candidates.sort(key=lambda x: -x[1])
                beams = candidates[:beam_size]

        results: List[Tuple[str, float, Dict]] = []
        seen_items = set()
        for seq_toks, log_prob, _ in beams:
            code = tuple(seq_toks[1:])  # drop BOS
            item_id = self.tokenizer.code_to_item.get(code)  # type: ignore[arg-type]
            if item_id is None or item_id in seen_items:
                continue
            seen_items.add(item_id)
            prob_score = float(math.exp(max(log_prob / 4.0, -20.0)))
            results.append(
                (
                    item_id,
                    prob_score,
                    {
                        "source": "approach_c_onerec",
                        "semantic_id": self.tokenizer.human_readable_code(item_id),
                        "seq_log_prob": round(float(log_prob), 4),
                    },
                )
            )
            if len(results) >= top_n:
                break

        return results

    def recommend(
        self,
        org_id: str,
        events_history: pd.DataFrame,
        snapshot: HistorySnapshot,
        idx_to_item: Dict[int, str],
        top_n: int = 50,
        beam_size: int = 30,
        eligible_items: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, Dict]]:
        """Generate recommendations for org_id preserving true event order and padding eligible tail."""
        if eligible_items is not None and not eligible_items:
            return []

        org_ev = events_history[events_history["organization_id"] == org_id]
        if "_seq_order" in org_ev.columns:
            org_ev = org_ev.sort_values(["date", "_seq_order"], kind="mergesort")
        else:
            # Preserve incoming chronological row order rather than sorting UUID event_ids alphabetically
            org_ev = org_ev.sort_values(["date"], kind="mergesort")
        seq = list(zip(org_ev["item_id"].tolist(), org_ev["event_type"].tolist()))

        raw_generated = self.generate_top_k(seq, beam_size=beam_size, top_n=max(top_n, beam_size))
        generated = [
            entry
            for entry in raw_generated
            if eligible_items is None or entry[0] in eligible_items
        ][:top_n]
        seen = {x[0] for x in generated}

        # Metadata / popularity fallback for remaining tail or heavily restricted catalogues
        if len(generated) < top_n:
            pop_order = np.argsort(-snapshot.item_popularity)
            for idx in pop_order:
                item_id = idx_to_item[int(idx)]
                if item_id in seen:
                    continue
                if eligible_items is not None and item_id not in eligible_items:
                    continue
                seen.add(item_id)
                generated.append(
                    (
                        item_id,
                        float(snapshot.item_popularity[int(idx)]) * 0.1,
                        {
                            "source": "approach_c_fallback",
                            "semantic_id": self.tokenizer.human_readable_code(item_id),
                            "seq_log_prob": None,
                        },
                    )
                )
                if len(generated) >= top_n:
                    break
        return generated
