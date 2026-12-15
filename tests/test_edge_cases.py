"""Comprehensive edge-case and stress tests for the GraphiteRx recommendation system."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_engine
from src.config import ARTIFACTS_DIR
from src.features import build_history_snapshot
from src.pipeline import MODEL_LABELS, RecommenderEngine
from src.rules import EligibilityPolicy, count_rule_violations, get_eligible_item_set


@pytest.fixture()
def isolated_engine():
    """Provide a RecommenderEngine backed by a temporary isolated SQLite DB."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "edge_runtime.db"
        engine = RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR, db_path=db_path)
        yield engine


@pytest.fixture()
def isolated_client(isolated_engine):
    """FastAPI TestClient wired to the isolated engine so runtime.db is untouched."""
    app.dependency_overrides = {}
    # Monkeypatch cached get_engine inside api.main
    import api.main as api_main

    orig_get_engine = api_main.get_engine
    api_main.get_engine = lambda: isolated_engine
    try:
        yield TestClient(app)
    finally:
        api_main.get_engine = orig_get_engine


def test_point_in_time_snapshot_has_no_future_leakage(isolated_engine):
    bundle = isolated_engine.bundle
    cutoff = pd.Timestamp("2024-12-31")
    snap = build_history_snapshot(
        events=bundle.raw_events,
        products=bundle.products,
        org_to_idx=bundle.org_to_idx,
        item_to_idx=bundle.item_to_idx,
        cutoff_date=cutoff,
    )
    train_p = int((bundle.train["event_type"] == "purchase").sum())
    assert int(snap.item_purchase_count.sum()) == train_p
    assert snap.cutoff_date == cutoff


def test_cold_start_all_facility_types_and_preferences(isolated_engine):
    all_cats = sorted(isolated_engine.bundle.products["category"].unique().tolist())
    target_cat = all_cats[0]

    for org_type in ("Hospital", "Clinic", "Pharmacy"):
        for model_key in MODEL_LABELS:
            resp = isolated_engine.recommend(
                model_key=model_key,
                organization_id=None,
                top_k=10,
                cold_start_profile={
                    "organization_type": org_type,
                    "region": "South",
                    "size": "Medium",
                    "preferred_categories": [target_cat],
                },
                log_impression=False,
            )
            assert resp["is_cold_start"] is True
            assert resp["rule_violations"] == 0
            recs = resp["recommendations"]
            assert len(recs) == 10
            assert len({r["item_id"] for r in recs}) == 10
            for r in recs:
                assert math.isfinite(r["score"])

        # Preferred category should surface strongly in baseline/hybrid cold-start
        hybrid_resp = isolated_engine.recommend(
            model_key="approach_a_hybrid",
            organization_id=None,
            top_k=10,
            cold_start_profile={
                "organization_type": org_type,
                "region": "South",
                "size": "Medium",
                "preferred_categories": [target_cat],
            },
            log_impression=False,
        )
        assert any(r["category"] == target_cat for r in hybrid_resp["recommendations"][:5])


def test_extreme_rule_restrictions_scarcity_and_zero_eligible(isolated_engine):
    prods = isolated_engine.bundle.products
    all_cats = sorted(prods["category"].unique().tolist())
    all_sups = sorted(prods["supplier_id"].unique().tolist())

    # 1) Total lockout: restrict all categories -> must return 0 items cleanly with 0 violations
    lockout_policy = EligibilityPolicy(restricted_categories=set(all_cats))
    for model_key in MODEL_LABELS:
        resp = isolated_engine.recommend(
            model_key=model_key,
            organization_id="O0001",
            top_k=10,
            policy=lockout_policy,
            log_impression=False,
        )
        assert resp["eligible_catalogue_count"] == 0
        assert resp["recommendations"] == []
        assert resp["rule_violations"] == 0

    # 2) Price cap below minimum price -> 0 items, no crash
    price_lockout = EligibilityPolicy(max_unit_price_usd=0.01)
    resp_p = isolated_engine.recommend(
        model_key="approach_a_lgbm",
        organization_id="O0001",
        top_k=10,
        policy=price_lockout,
        log_impression=False,
    )
    assert resp_p["recommendations"] == []
    assert resp_p["rule_violations"] == 0

    # 3) Near-empty catalog (< top_k eligible SKUs): leave exactly 3 eligible SKUs
    all_item_ids = prods["item_id"].tolist()
    kept_three = set(all_item_ids[:3])
    scarce_policy = EligibilityPolicy(out_of_stock_items=set(all_item_ids[3:]))
    eligible_set = get_eligible_item_set(prods, scarce_policy)
    assert eligible_set == kept_three

    for model_key in MODEL_LABELS:
        resp_s = isolated_engine.recommend(
            model_key=model_key,
            organization_id="O0001",
            top_k=10,
            policy=scarce_policy,
            log_impression=False,
        )
        rec_ids = [r["item_id"] for r in resp_s["recommendations"]]
        assert len(rec_ids) <= 3
        assert count_rule_violations(rec_ids, eligible_set) == 0
        assert resp_s["rule_violations"] == 0


def test_product_anchor_approved_alternatives_and_invalid_anchor(isolated_engine):
    prods = isolated_engine.bundle.products
    anchor_row = prods.iloc[0]
    anchor_id = anchor_row["item_id"]

    # Block anchor's supplier except keep some same-category/tier items eligible
    policy = EligibilityPolicy(out_of_stock_items={anchor_id})
    eligible_set = get_eligible_item_set(prods, policy)

    resp = isolated_engine.recommend(
        model_key="approach_a_hybrid",
        organization_id="O0001",
        top_k=10,
        mode="product_anchor",
        anchor_item_id=anchor_id,
        policy=policy,
        log_impression=False,
    )
    rec_ids = [r["item_id"] for r in resp["recommendations"]]
    assert anchor_id not in rec_ids
    assert count_rule_violations(rec_ids, eligible_set) == 0

    for alt in resp["approved_alternatives"]:
        assert alt["item_id"] != anchor_id
        assert alt["item_id"] in eligible_set
        assert alt["category"] == anchor_row["category"]
        alt_tier = prods.loc[prods["item_id"] == alt["item_id"], "price_tier"].iloc[0]
        assert alt_tier == anchor_row["price_tier"]

    # Unknown anchor SKU raises ValueError on engine
    with pytest.raises(ValueError):
        isolated_engine.recommend(
            model_key="approach_a_hybrid",
            organization_id="O0001",
            top_k=5,
            mode="product_anchor",
            anchor_item_id="NONEXISTENT_SKU",
            log_impression=False,
        )


def test_cross_hospital_privacy_and_isolation(isolated_engine):
    isolated_engine.register_organization("O0998", "Hospital", "East", "Large", [])
    isolated_engine.register_organization("O0999", "Clinic", "West", "Small", [])

    # O0998 buys I0500
    isolated_engine.log_event("O0998", "I0500", "purchase", quantity=10, unit_price_usd=21.82)

    hist_998 = isolated_engine.get_org_history("O0998", limit=10)
    hist_999 = isolated_engine.get_org_history("O0999", limit=10)
    assert "I0500" in hist_998["item_id"].tolist()
    assert hist_999.empty


def test_onerec_live_sequence_generates_valid_catalog_skus(isolated_engine):
    isolated_engine.register_organization("O0777", "Pharmacy", "Midwest", "Medium", [])
    # Inject a fresh sequence of interactions
    for sku, ev in [("I0100", "view"), ("I0200", "cart_add"), ("I0300", "purchase")]:
        isolated_engine.log_event("O0777", sku, ev, quantity=2, unit_price_usd=25.0)

    resp = isolated_engine.recommend(
        model_key="approach_c_onerec",
        organization_id="O0777",
        top_k=10,
        log_impression=False,
    )
    assert len(resp["recommendations"]) == 10
    valid_skus = set(isolated_engine.bundle.products["item_id"].tolist())
    for r in resp["recommendations"]:
        assert r["item_id"] in valid_skus
        assert r["semantic_id"].startswith("C")
    assert resp["rule_violations"] == 0


def test_top_k_variations_and_deduplication(isolated_engine):
    for k in (1, 5, 10, 25):
        for model_key in MODEL_LABELS:
            resp = isolated_engine.recommend(
                model_key=model_key,
                organization_id="O0010",
                top_k=k,
                log_impression=False,
            )
            ids = [r["item_id"] for r in resp["recommendations"]]
            assert len(ids) == k
            assert len(set(ids)) == k


def test_api_edge_cases_and_validation(isolated_client):
    # Whitespace and lowercase login
    r_login = isolated_client.post("/auth/login", json={"user_or_org_id": "  u_o0005  "})
    assert r_login.status_code == 200
    assert r_login.json()["organization"]["organization_id"] == "O0005"

    # Unknown account -> 404
    r_bad_login = isolated_client.post("/auth/login", json={"user_or_org_id": "DOES_NOT_EXIST"})
    assert r_bad_login.status_code == 404

    # Duplicate registration -> 409 Conflict; deliberate profile update via PUT -> 200
    r_reg1 = isolated_client.post(
        "/auth/register",
        json={"organization_id": "O0888", "organization_type": "Clinic", "region": "South", "size": "Small"},
    )
    assert r_reg1.status_code == 200
    r_reg_dup = isolated_client.post(
        "/auth/register",
        json={"organization_id": "u_o0888", "organization_type": "Hospital", "region": "West", "size": "Large"},
    )
    assert r_reg_dup.status_code == 409
    r_upd = isolated_client.put(
        "/organizations/O0888",
        json={"organization_type": "Hospital", "region": "West", "size": "Large"},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["organization"]["organization_type"] == "Hospital"

    # Storefront for unknown org -> 404
    assert isolated_client.get("/storefront/UNKNOWN_ORG").status_code == 404

    # Unknown model_key -> 400
    assert (
        isolated_client.post("/recommend", json={"model_key": "fake_model", "organization_id": "O0001"}).status_code
        == 400
    )

    # Invalid top_k -> 422
    assert (
        isolated_client.post("/recommend", json={"model_key": "approach_a_lgbm", "top_k": 0}).status_code == 422
    )
    assert (
        isolated_client.post("/recommend", json={"model_key": "approach_a_lgbm", "top_k": 999}).status_code == 422
    )

    # Invalid event_type -> 422, unknown item_id -> 404
    assert (
        isolated_client.post(
            "/events", json={"organization_id": "O0001", "item_id": "I0001", "event_type": "invalid_evt"}
        ).status_code
        == 422
    )
    assert (
        isolated_client.post(
            "/events", json={"organization_id": "O0001", "item_id": "BAD_SKU", "event_type": "view"}
        ).status_code
        == 404
    )

    # Special regex/SQL characters in search query must not crash
    for q in [".*", "[invalid", "' OR 1=1 --", "   "]:
        res = isolated_client.get("/catalog", params={"q": q})
        assert res.status_code == 200

    # Checkout + Orders verification on newly created O0888
    chk = isolated_client.post(
        "/checkout",
        json={"organization_id": "O0888", "items": [{"item_id": "I0005", "quantity": 3}]},
    )
    assert chk.status_code == 200
    orders = isolated_client.get("/orders/O0888").json()["orders"]
    assert any(o["item_id"] == "I0005" for o in orders)
