"""Shared evaluation suite across all three generations on the chronological test split."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd

from src.config import DEFAULT_TOP_K
from src.features import build_history_snapshot
from src.pipeline import MODEL_LABELS, RecommenderEngine
from src.rules import EligibilityPolicy, count_rule_violations, get_eligible_item_set


def _ndcg_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for idx, item_id in enumerate(recommended[:k]):
        if item_id in relevant:
            dcg += 1.0 / math.log2(idx + 2)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_all_models(
    engine: RecommenderEngine,
    k: int = DEFAULT_TOP_K,
    eval_org_limit: Optional[int] = None,
    cold_start_org_sample: int = 50,
) -> Dict[str, Any]:
    """
    Evaluate Popularity, Approach A1/A2, Approach B1/B2, and Approach C on the exact same
    chronological test split (2026) using strictly pre-2026 history and identical eligibility rules.
    """
    bundle = engine.bundle
    test_df = bundle.test
    pre_test_events = pd.concat([bundle.train, bundle.val], ignore_index=True).sort_values(
        ["date", "event_id"]
    )
    pre_test_snapshot = build_history_snapshot(
        events=pre_test_events,
        products=bundle.products,
        org_to_idx=bundle.org_to_idx,
        item_to_idx=bundle.item_to_idx,
        cutoff_date=pre_test_events["date"].max(),
    )

    # Realistic test eligibility policy (blocks 2 suppliers & 10 out-of-stock SKUs to test rule enforcement)
    suppliers = sorted(bundle.products["supplier_id"].unique().tolist())
    items = sorted(bundle.products["item_id"].unique().tolist())
    test_policy = EligibilityPolicy(
        blocked_suppliers=set(suppliers[:2]),
        out_of_stock_items=set(items[:10]),
    )
    eligible_set = get_eligible_item_set(bundle.products, test_policy)

    # Ground truth: eligible test purchases per organization
    test_purchases = test_df[
        (test_df["event_type"] == "purchase") & (test_df["item_id"].isin(eligible_set))
    ]
    gt_by_org: Dict[str, Set[str]] = {}
    for oid, grp in test_purchases.groupby("organization_id"):
        gt_by_org[str(oid)] = set(grp["item_id"].tolist())

    eval_orgs = sorted(gt_by_org.keys())
    if eval_org_limit is not None:
        eval_orgs = eval_orgs[:eval_org_limit]

    org_meta_map = bundle.organizations.set_index("organization_id").to_dict(orient="index")
    cold_orgs = eval_orgs[:cold_start_org_sample]

    model_keys = list(MODEL_LABELS.keys())
    results: List[Dict[str, Any]] = []

    for mkey in model_keys:
        recalls, precisions, ndcgs, latencies = [], [], [], []
        covered_items: Set[str] = set()
        total_violations = 0

        for oid in eval_orgs:
            t0 = time.perf_counter()
            resp = engine.recommend(
                model_key=mkey,
                organization_id=oid,
                top_k=k,
                mode="dashboard",
                policy=test_policy,
                log_impression=False,
                snapshot_override=pre_test_snapshot,
                events_override=pre_test_events,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            rec_ids = [r["item_id"] for r in resp["recommendations"]]
            gt = gt_by_org[oid]
            hits = len(set(rec_ids[:k]) & gt)

            recalls.append(hits / float(len(gt)))
            precisions.append(hits / float(k))
            ndcgs.append(_ndcg_at_k(rec_ids, gt, k))
            covered_items.update(rec_ids[:k])
            total_violations += count_rule_violations(rec_ids, eligible_set)

        # Cold-start evaluation (masking history so model uses onboarding type/metadata fallback)
        cs_recalls = []
        for oid in cold_orgs:
            meta = org_meta_map[oid]
            resp = engine.recommend(
                model_key=mkey,
                organization_id=None,
                top_k=k,
                mode="dashboard",
                policy=test_policy,
                cold_start_profile={
                    "organization_type": meta["organization_type"],
                    "region": meta["region"],
                    "size": meta["size"],
                },
                log_impression=False,
                snapshot_override=pre_test_snapshot,
                events_override=pre_test_events,
            )
            rec_ids = [r["item_id"] for r in resp["recommendations"]]
            gt = gt_by_org[oid]
            cs_recalls.append(len(set(rec_ids[:k]) & gt) / float(len(gt)))

        results.append(
            {
                "model_key": mkey,
                "model_name": MODEL_LABELS[mkey],
                f"recall@{k}": round(float(np.mean(recalls)), 4),
                f"precision@{k}": round(float(np.mean(precisions)), 4),
                f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
                f"coverage@{k}": round(len(covered_items) / float(len(eligible_set)), 4),
                f"cold_start_recall@{k}": round(float(np.mean(cs_recalls)), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                "rule_violations": int(total_violations),
            }
        )

    return {
        "k": k,
        "n_eval_orgs": len(eval_orgs),
        "n_eligible_items": len(eligible_set),
        "n_total_items": len(bundle.products),
        "split_summary": {
            "train_rows": len(bundle.train),
            "train_range": f"{bundle.train['date'].min().date()} -> {bundle.train['date'].max().date()}",
            "val_rows": len(bundle.val),
            "val_range": f"{bundle.val['date'].min().date()} -> {bundle.val['date'].max().date()}",
            "test_rows": len(bundle.test),
            "test_range": f"{bundle.test['date'].min().date()} -> {bundle.test['date'].max().date()}",
        },
        "test_policy": test_policy.to_dict(),
        "models": results,
        "lgbm_feature_importance": engine.lgbm.feature_importances,
        "training_curves": {
            "lightgcn": engine.lightgcn.training_history,
            "twotower": engine.twotower.training_history,
            "onerec": engine.onerec.training_history,
        },
    }
