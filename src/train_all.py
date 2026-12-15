"""End-to-end training & benchmark runner for all three recommendation generations."""

from __future__ import annotations

import json
import time

import pandas as pd

from src.config import ARTIFACTS_DIR, DEFAULT_TOP_K
from src.data_contract import build_data_bundle
from src.evaluate import evaluate_all_models
from src.features import build_history_snapshot
from src.models.approach_a_hybrid import HybridRetriever
from src.models.approach_a_lgbm import LightGBMRankerModel
from src.models.approach_b_graph import LightGCNRecommender, TwoTowerRecommender
from src.models.approach_c_gen import GenerativeOneRecRecommender, SemanticIDTokenizer
from src.models.popularity import PopularityRecommender
from src.pipeline import RecommenderEngine


def train_and_benchmark() -> RecommenderEngine:
    t_start = time.perf_counter()
    print("[1/7] Loading data contract and chronological splits...")
    bundle = build_data_bundle()
    print(
        f"      Train: {len(bundle.train):,} | Val: {len(bundle.val):,} | Test: {len(bundle.test):,}"
    )

    train_snapshot = build_history_snapshot(
        events=bundle.train,
        products=bundle.products,
        org_to_idx=bundle.org_to_idx,
        item_to_idx=bundle.item_to_idx,
        cutoff_date=bundle.train["date"].max(),
    )

    print("[2/7] Fitting Baseline Popularity + Approach A1 (Hybrid CF + Content)...")
    popularity = PopularityRecommender(
        n_items=len(bundle.products),
        item_to_idx=bundle.item_to_idx,
        idx_to_item=bundle.idx_to_item,
    ).fit(bundle.train, train_snapshot)

    hybrid = HybridRetriever(
        item_to_idx=bundle.item_to_idx,
        idx_to_item=bundle.idx_to_item,
    ).fit(train_snapshot, bundle.products, popularity_helper=popularity)

    print("[3/7] Training Approach A2 (LightGBM LambdaMART Ranker)...")
    train_val_events = pd.concat([bundle.train, bundle.val], ignore_index=True).sort_values(
        ["date", "event_id"]
    )
    lgbm = LightGBMRankerModel(
        retriever=hybrid,
        org_to_idx=bundle.org_to_idx,
        idx_to_item=bundle.idx_to_item,
        item_to_idx=bundle.item_to_idx,
        n_candidates=150,
    ).fit(train_val_events, bundle.products, bundle.organizations)
    print(f"      Top LightGBM features: {list(lgbm.feature_importances.items())[:5]}")

    print("[4/7] Training Approach B1 (LightGCN Bipartite Graph Neural Network)...")
    lightgcn = LightGCNRecommender(
        n_orgs=len(bundle.organizations),
        n_items=len(bundle.products),
        org_to_idx=bundle.org_to_idx,
        item_to_idx=bundle.item_to_idx,
        idx_to_item=bundle.idx_to_item,
        emb_dim=64,
        n_layers=3,
    ).fit(train_snapshot, val_events=bundle.val, epochs=35)
    print(f"      LightGCN last epoch: {lightgcn.training_history[-1]}")

    print("[5/7] Training Approach B2 (Two-Tower Neural Retrieval)...")
    twotower = TwoTowerRecommender(
        n_orgs=len(bundle.organizations),
        n_items=len(bundle.products),
        org_to_idx=bundle.org_to_idx,
        item_to_idx=bundle.item_to_idx,
        idx_to_item=bundle.idx_to_item,
        emb_dim=64,
    ).fit(
        train_snapshot,
        organizations=bundle.organizations,
        products=bundle.products,
        val_events=bundle.val,
        epochs=30,
    )
    print(f"      Two-Tower last epoch: {twotower.training_history[-1]}")

    print("[6/7] Fitting Semantic Product IDs + Training Approach C (OneRec Transformer)...")
    tokenizer = SemanticIDTokenizer(n_clusters=16).fit(
        products=bundle.products,
        train_snapshot=train_snapshot,
        item_to_idx=bundle.item_to_idx,
        idx_to_item=bundle.idx_to_item,
    )
    onerec = GenerativeOneRecRecommender(
        tokenizer=tokenizer,
        max_history_items=15,
        d_model=128,
        num_layers=2,
    ).fit(bundle.train, val_events=bundle.val, epochs=6)
    print(f"      OneRec last epoch: {onerec.training_history[-1]}", flush=True)

    engine = RecommenderEngine(
        bundle=bundle,
        popularity=popularity,
        hybrid=hybrid,
        lgbm=lgbm,
        lightgcn=lightgcn,
        twotower=twotower,
        onerec=onerec,
    )
    engine.save_artifacts(ARTIFACTS_DIR)
    print(f"      Saved models to {ARTIFACTS_DIR / 'models.pkl'}")

    print("[7/7] Benchmarking all 6 models on chronological Test Split (2026)...")
    bench = evaluate_all_models(engine, k=DEFAULT_TOP_K)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "benchmark_results.json", "w") as f:
        json.dump(bench, f, indent=2)

    print("\n=== Chronological Test Benchmark (2026) ===")
    for row in bench["models"]:
        print(
            f"  {row['model_key']:22s} | Recall@10={row['recall@10']:.4f} "
            f"| Prec@10={row['precision@10']:.4f} | NDCG@10={row['ndcg@10']:.4f} "
            f"| Cov@10={row['coverage@10']:.4f} | CS={row['cold_start_recall@10']:.4f} "
            f"| {row['avg_latency_ms']:.1f}ms | Viol={row['rule_violations']}"
        )
    print(f"\nTotal training + benchmark time: {time.perf_counter() - t_start:.1f}s")
    return engine


if __name__ == "__main__":
    train_and_benchmark()
