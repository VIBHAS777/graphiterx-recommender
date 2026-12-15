"""Unified serving pipeline and artifact persistence for GraphiteRx models."""

from __future__ import annotations

import json
import pickle
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.config import ARTIFACTS_DIR, DEFAULT_TOP_K, RUNTIME_DB_PATH
from src.data_contract import DataBundle, build_data_bundle
from src.features import HistorySnapshot, build_history_snapshot
from src.models.approach_a_hybrid import HybridRetriever
from src.models.approach_a_lgbm import LightGBMRankerModel
from src.models.approach_b_graph import LightGCNRecommender, TwoTowerRecommender
from src.models.approach_c_gen import GenerativeOneRecRecommender, SemanticIDTokenizer
from src.models.popularity import PopularityRecommender
from src.rules import (
    EligibilityPolicy,
    count_rule_violations,
    filter_ranked_candidates,
    find_approved_alternatives,
    get_eligible_item_set,
)
from src.storage import RuntimeStore

MODEL_LABELS = {
    "popularity": "Baseline — Eligible Popularity",
    "approach_a_hybrid": "Approach A1 — Traditional Hybrid (CF + Content + Recency)",
    "approach_a_lgbm": "Approach A2 — LightGBM LambdaMART Ranker",
    "approach_b1_lightgcn": "Approach B1 — LightGCN Graph Deep Learning",
    "approach_b2_twotower": "Approach B2 — Two-Tower Neural Retrieval",
    "approach_c_onerec": "Approach C — OneRec Generative Transformer + Semantic IDs",
}

VALID_MODES = {"dashboard", "product_anchor"}


def normalize_org_id(raw_id: Optional[str]) -> Optional[str]:
    """Normalize facility / user ID strings consistently."""
    if raw_id is None:
        return None
    token = str(raw_id).strip().upper()
    if not token:
        return None
    if token.startswith("U_"):
        token = token[2:].strip()
    return token or None


class RecommenderEngine:
    """Orchestrates feature snapshots, model scoring, eligibility checks, and impression logging."""

    def __init__(
        self,
        bundle: DataBundle,
        popularity: PopularityRecommender,
        hybrid: HybridRetriever,
        lgbm: LightGBMRankerModel,
        lightgcn: LightGCNRecommender,
        twotower: TwoTowerRecommender,
        onerec: GenerativeOneRecRecommender,
        store: Optional[RuntimeStore] = None,
        serving_cutoff: Optional[str] = None,
    ):
        self.bundle = bundle
        self.popularity = popularity
        self.hybrid = hybrid
        self.lgbm = lgbm
        self.lightgcn = lightgcn
        self.twotower = twotower
        self.onerec = onerec
        self.store = store or RuntimeStore(RUNTIME_DB_PATH)
        self.serving_cutoff = pd.Timestamp(serving_cutoff) if serving_cutoff else None

        self._state_lock = threading.RLock()
        self._org_lookup: Dict[str, Dict[str, Any]] = {}
        self._org_to_idx: Dict[str, int] = {}
        self._prod_lookup = bundle.products.set_index("item_id").to_dict(orient="index")

        base = bundle.raw_events
        if self.serving_cutoff is not None:
            base = base[base["date"] <= self.serving_cutoff].copy()
        self._base_events = base.reset_index(drop=True)
        self._base_max_date = (
            self._base_events["date"].max().strftime("%Y-%m-%d")
            if not self._base_events.empty
            else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        )

        self._cached_revision: Optional[tuple] = None
        self._live_events_df: pd.DataFrame = pd.DataFrame()
        self._combined_events: pd.DataFrame = self._base_events
        self._live_snapshot: Optional[HistorySnapshot] = None

        self.refresh_live_state(force=True)

    def get_all_organizations_df(self) -> pd.DataFrame:
        """Return base organizations merged with newly registered accounts."""
        reg = self.store.get_registered_organizations()
        if not reg:
            return self.bundle.organizations
        reg_df = pd.DataFrame(reg)[
            ["organization_id", "organization_type", "region", "size", "authorized_user_id"]
        ].copy()
        reg_df["account_status"] = "active"
        combined = pd.concat([self.bundle.organizations, reg_df], ignore_index=True)
        return combined.drop_duplicates(subset=["organization_id"], keep="last").reset_index(drop=True)

    def register_organization(
        self,
        organization_id: str,
        organization_type: str,
        region: str,
        size: str,
        preferred_categories: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            rec = self.store.register_organization(
                organization_id=organization_id,
                organization_type=organization_type,
                region=region,
                size=size,
                preferred_categories=preferred_categories,
            )
            self.refresh_live_state(force=True)
            return rec

    def _simulation_event_date(self) -> str:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.serving_cutoff is not None:
            return self.serving_cutoff.strftime("%Y-%m-%d")
        return max(today_str, self._base_max_date)

    def log_event(
        self,
        organization_id: str,
        item_id: str,
        event_type: str,
        quantity: float = 1.0,
        unit_price_usd: float = 0.0,
    ) -> Dict[str, Any]:
        """Atomically log a live interaction and serialize state refresh."""
        norm_oid = normalize_org_id(organization_id) or organization_id
        with self._state_lock:
            ev = self.store.log_live_event(
                organization_id=norm_oid,
                item_id=item_id,
                event_type=event_type,
                date_str=self._simulation_event_date(),
                quantity=quantity,
                unit_price_usd=unit_price_usd,
            )
            self.refresh_live_state(force=True)
            return ev

    def log_events_batch(
        self,
        organization_id: str,
        items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Atomically log multiple live interactions and serialize state refresh."""
        norm_oid = normalize_org_id(organization_id) or organization_id
        with self._state_lock:
            created = self.store.log_live_events_batch(
                organization_id=norm_oid,
                items=items,
                date_str=self._simulation_event_date(),
            )
            self.refresh_live_state(force=True)
            return created

    def refresh_live_state(self, force: bool = False) -> None:
        """Merge base historical events with live UI/API events and rebuild snapshot atomically."""
        with self._state_lock:
            rev = self.store.get_state_revision()
            if not force and rev == self._cached_revision and self._live_snapshot is not None:
                return

            reg_orgs = self.store.get_registered_organizations()
            all_orgs_df = self.get_all_organizations_df()
            live_df = self.store.get_live_events_df(self.bundle.products, all_orgs_df)

            org_lookup = self.bundle.organizations.set_index("organization_id").to_dict(orient="index")
            org_to_idx = dict(self.bundle.org_to_idx)
            for rec in reg_orgs:
                oid = rec["organization_id"]
                org_lookup[oid] = rec
                if oid not in org_to_idx:
                    org_to_idx[oid] = len(org_to_idx)

            if live_df.empty:
                combined_events = self._base_events
            else:
                common_cols = [c for c in self._base_events.columns if c in live_df.columns]
                base_part = self._base_events[common_cols].copy()
                base_part["_seq_order"] = range(len(base_part))
                live_part = live_df[common_cols].copy()
                # Preserve exact insertion order from live_events rowid
                if "_live_rowid" in live_df.columns:
                    live_part["_seq_order"] = len(base_part) + live_df["_live_rowid"].to_numpy()
                else:
                    live_part["_seq_order"] = range(len(base_part), len(base_part) + len(live_part))

                # Align optional numeric columns to avoid pandas all-NA concat warnings
                for col in common_cols:
                    if live_part[col].isna().all():
                        live_part[col] = live_part[col].astype(base_part[col].dtype)

                combined_events = (
                    pd.concat([base_part, live_part], ignore_index=True)
                    .sort_values(["date", "_seq_order"], kind="mergesort")
                    .drop(columns=["_seq_order"])
                    .reset_index(drop=True)
                )

            max_date = combined_events["date"].max()
            snapshot = build_history_snapshot(
                events=combined_events,
                products=self.bundle.products,
                org_to_idx=org_to_idx,
                item_to_idx=self.bundle.item_to_idx,
                cutoff_date=max_date,
            )

            # Publish state atomically under lock
            self._org_lookup = org_lookup
            self._org_to_idx = org_to_idx
            self._live_events_df = live_df
            self._combined_events = combined_events
            self._live_snapshot = snapshot
            self._cached_revision = rev

    def get_org_history(self, organization_id: str, limit: int = 50) -> pd.DataFrame:
        norm_oid = normalize_org_id(organization_id) or organization_id
        with self._state_lock:
            self.refresh_live_state()
            df = self._combined_events[self._combined_events["organization_id"] == norm_oid]
            return df.iloc[::-1].head(limit).copy()

    def recommend(
        self,
        model_key: str,
        organization_id: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
        mode: str = "dashboard",
        anchor_item_id: Optional[str] = None,
        policy: Optional[EligibilityPolicy] = None,
        cold_start_profile: Optional[Dict[str, Any]] = None,
        log_impression: bool = True,
        snapshot_override: Optional[HistorySnapshot] = None,
        events_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Execute serving pipeline: validate -> auth context -> retrieve/gen -> rules -> rank -> top K."""
        if model_key not in MODEL_LABELS:
            raise ValueError(f"Unknown model_key: {model_key}")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > 100:
            raise ValueError(f"top_k must be an integer between 1 and 100 (got {top_k!r})")
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode: {mode!r}. Expected one of {sorted(VALID_MODES)}")
        if mode == "product_anchor":
            if not anchor_item_id or anchor_item_id not in self._prod_lookup:
                raise ValueError(f"Valid anchor_item_id is required for mode='product_anchor' (got {anchor_item_id!r})")

        t0 = time.perf_counter()
        if snapshot_override is None:
            with self._state_lock:
                self.refresh_live_state()
                snapshot = self._live_snapshot
                events_df = self._combined_events
                org_map = self._org_to_idx
                org_lookup = self._org_lookup
        else:
            snapshot = snapshot_override
            events_df = events_override if events_override is not None else self._combined_events
            org_map = self.bundle.org_to_idx
            org_lookup = self._org_lookup
        assert snapshot is not None

        active_policy = policy if policy is not None else self.store.get_policy()
        eligible_items: Set[str] = get_eligible_item_set(self.bundle.products, active_policy)

        norm_org_id = normalize_org_id(organization_id)
        if cold_start_profile is not None:
            # Explicit cold-start simulation ignores prior org history consistently
            org_idx = None
            has_interactions = False
            is_cold_start = True
            org_meta = dict(cold_start_profile)
        else:
            has_registered_org = norm_org_id is not None and norm_org_id in org_map
            org_idx = org_map[norm_org_id] if has_registered_org else None  # type: ignore[index]
            has_interactions = org_idx is not None and bool(snapshot.org_recent_items.get(org_idx))
            is_cold_start = not has_interactions
            org_meta = dict(org_lookup.get(norm_org_id or "", {}))

        org_type = org_meta.get("organization_type")
        pref_cats = org_meta.get("preferred_categories")

        exclude_items: Set[str] = set()
        if mode == "product_anchor" and anchor_item_id:
            exclude_items.add(anchor_item_id)

        raw_candidates: List[Tuple[str, float, Dict]] = []
        actual_model_key = model_key
        if mode == "product_anchor" and anchor_item_id:
            raw_candidates = self.hybrid.recommend(
                org_idx=org_idx,
                snapshot=snapshot,
                top_n=max(top_k, 50),
                anchor_item_id=anchor_item_id,
                products=self.bundle.products,
                eligible_items=eligible_items,
            )
            actual_model_key = "approach_a_hybrid"
            model_version = f"anchor_{self.hybrid.model_version}"
        elif model_key == "popularity":
            raw_candidates = self.popularity.recommend(
                snapshot=snapshot,
                organization_type=org_type,
                preferred_categories=pref_cats,
                products=self.bundle.products,
                top_n=max(top_k, 50),
                eligible_items=eligible_items,
            )
            model_version = self.popularity.model_version
        elif model_key == "approach_a_hybrid":
            raw_candidates = self.hybrid.recommend(
                org_idx=org_idx if has_interactions else None,
                snapshot=snapshot,
                top_n=max(top_k, 50),
                organization_type=org_type,
                preferred_categories=pref_cats,
                products=self.bundle.products,
                eligible_items=eligible_items,
            )
            model_version = self.hybrid.model_version
        elif model_key == "approach_a_lgbm":
            raw_candidates = self.lgbm.recommend(
                org_idx=org_idx if has_interactions else None,
                org_meta=org_meta,
                snapshot=snapshot,
                products=self.bundle.products,
                top_n=max(top_k, 50),
                organization_type=org_type,
                preferred_categories=pref_cats,
                eligible_items=eligible_items,
            )
            model_version = self.lgbm.model_version
        elif model_key == "approach_b1_lightgcn":
            if not has_interactions or org_idx is None or org_idx >= self.lightgcn.n_orgs:
                raw_candidates = self.hybrid.recommend(
                    org_idx=org_idx if has_interactions else None,
                    snapshot=snapshot,
                    top_n=max(top_k, 50),
                    organization_type=org_type,
                    preferred_categories=pref_cats,
                    products=self.bundle.products,
                    eligible_items=eligible_items,
                )
                actual_model_key = "approach_a_hybrid"
                model_version = f"{self.lightgcn.model_version}_fallback_{self.hybrid.model_version}"
            else:
                raw_candidates = self.lightgcn.recommend(
                    org_idx=org_idx,
                    snapshot=snapshot,
                    top_n=max(top_k, 50),
                    eligible_items=eligible_items,
                )
                model_version = self.lightgcn.model_version
        elif model_key == "approach_b2_twotower":
            if not has_interactions or org_idx is None or org_idx >= self.twotower.n_orgs:
                raw_candidates = self.hybrid.recommend(
                    org_idx=org_idx if has_interactions else None,
                    snapshot=snapshot,
                    top_n=max(top_k, 50),
                    organization_type=org_type,
                    preferred_categories=pref_cats,
                    products=self.bundle.products,
                    eligible_items=eligible_items,
                )
                actual_model_key = "approach_a_hybrid"
                model_version = f"{self.twotower.model_version}_fallback_{self.hybrid.model_version}"
            else:
                raw_candidates = self.twotower.recommend(
                    org_idx=org_idx,
                    snapshot=snapshot,
                    top_n=max(top_k, 50),
                    eligible_items=eligible_items,
                )
                model_version = self.twotower.model_version
        else:  # approach_c_onerec
            if not has_interactions or not norm_org_id:
                raw_candidates = self.hybrid.recommend(
                    org_idx=None,
                    snapshot=snapshot,
                    top_n=max(top_k, 50),
                    organization_type=org_type,
                    preferred_categories=pref_cats,
                    products=self.bundle.products,
                    eligible_items=eligible_items,
                )
                actual_model_key = "approach_a_hybrid"
                model_version = f"{self.onerec.model_version}_fallback_{self.hybrid.model_version}"
            else:
                raw_candidates = self.onerec.recommend(
                    org_id=norm_org_id,
                    events_history=events_df,
                    snapshot=snapshot,
                    idx_to_item=self.bundle.idx_to_item,
                    top_n=max(40, top_k * 3),
                    beam_size=25,
                    eligible_items=eligible_items,
                )
                model_version = self.onerec.model_version

        filtered = filter_ranked_candidates(
            ranked_items=raw_candidates,
            eligible_items=eligible_items,
            top_k=top_k,
            exclude_items=exclude_items,
        )

        rec_items: List[Dict[str, Any]] = []
        for rank_idx, (item_id, score, meta) in enumerate(filtered, start=1):
            prod = self._prod_lookup[item_id]
            sem_code = self.onerec.tokenizer.human_readable_code(item_id)
            rec_items.append(
                {
                    "rank": rank_idx,
                    "item_id": item_id,
                    "item_name": prod["item_name"],
                    "category": prod["category"],
                    "supplier_id": prod["supplier_id"],
                    "reference_price_usd": float(prod["reference_price_usd"]),
                    "price_tier": prod["price_tier"],
                    "semantic_id": sem_code,
                    "score": round(float(score), 5),
                    "explanation": meta,
                }
            )

        violations = count_rule_violations([r["item_id"] for r in rec_items], eligible_items)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        request_id = f"REQ_{uuid.uuid4().hex[:10].upper()}"

        if log_impression and rec_items:
            self.store.log_impressions(
                request_id=request_id,
                organization_id=norm_org_id or "COLD_START_ORG",
                items=rec_items,
                model_version=model_version,
                mode=mode,
                anchor_item_id=anchor_item_id,
            )

        approved_alts = (
            find_approved_alternatives(anchor_item_id, self.bundle.products, eligible_items, limit=5)
            if mode == "product_anchor" and anchor_item_id
            else []
        )

        return {
            "request_id": request_id,
            "organization_id": norm_org_id or "COLD_START_ORG",
            "organization_meta": org_meta,
            "is_cold_start": is_cold_start,
            "model_key": model_key,
            "actual_model_key": actual_model_key,
            "model_version": model_version,
            "mode": mode,
            "anchor_item_id": anchor_item_id,
            "eligible_catalogue_count": len(eligible_items),
            "rule_violations": violations,
            "latency_ms": latency_ms,
            "recommendations": rec_items,
            "approved_alternatives": approved_alts,
        }

    def save_artifacts(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "popularity": self.popularity,
            "hybrid": self.hybrid,
            "lgbm": self.lgbm,
            "lightgcn": self.lightgcn,
            "twotower": self.twotower,
            "onerec": self.onerec,
        }
        with open(artifacts_dir / "models.pkl", "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load_from_artifacts(
        cls,
        artifacts_dir: Path = ARTIFACTS_DIR,
        db_path: Path = RUNTIME_DB_PATH,
        serving_cutoff: Optional[str] = None,
    ) -> "RecommenderEngine":
        bundle = build_data_bundle()
        with open(artifacts_dir / "models.pkl", "rb") as f:
            payload = pickle.load(f)
        return cls(
            bundle=bundle,
            popularity=payload["popularity"],
            hybrid=payload["hybrid"],
            lgbm=payload["lgbm"],
            lightgcn=payload["lightgcn"],
            twotower=payload["twotower"],
            onerec=payload["onerec"],
            store=RuntimeStore(db_path),
            serving_cutoff=serving_cutoff,
        )


def load_benchmark_results(artifacts_dir: Path = ARTIFACTS_DIR) -> Optional[Dict[str, Any]]:
    path = artifacts_dir / "benchmark_results.json"
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)
