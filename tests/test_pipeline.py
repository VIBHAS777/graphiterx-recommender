"""End-to-end verification tests for data splits, eligibility rules, models, and FastAPI."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from src.config import ARTIFACTS_DIR
from src.data_contract import build_data_bundle
from src.pipeline import MODEL_LABELS, RecommenderEngine
from src.rules import EligibilityPolicy, count_rule_violations, get_eligible_item_set
from src.storage import RuntimeStore


def test_chronological_splits_have_zero_leakage():
    bundle = build_data_bundle()
    assert bundle.train["date"].max() < bundle.val["date"].min()
    assert bundle.val["date"].max() < bundle.test["date"].min()
    assert len(bundle.organizations) == 500
    assert len(bundle.products) == 1000


def test_all_models_enforce_zero_rule_violations_and_real_time_events():
    assert (ARTIFACTS_DIR / "models.pkl").exists(), "Run python3 -m src.train_all first"
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_runtime.db"
        engine = RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR, db_path=db_path)

        suppliers = sorted(engine.bundle.products["supplier_id"].unique().tolist())
        policy = EligibilityPolicy(
            blocked_suppliers=set(suppliers[:5]),
            restricted_categories={"Storage accessories"},
            max_unit_price_usd=80.0,
        )
        eligible = get_eligible_item_set(engine.bundle.products, policy)

        for model_key in MODEL_LABELS:
            resp = engine.recommend(
                model_key=model_key,
                organization_id="O0001",
                top_k=10,
                policy=policy,
                log_impression=True,
            )
            assert resp["rule_violations"] == 0
            rec_ids = [r["item_id"] for r in resp["recommendations"]]
            assert len(rec_ids) == 10
            assert len(set(rec_ids)) == 10
            assert count_rule_violations(rec_ids, eligible) == 0

        # Cold-start organization test
        cs_resp = engine.recommend(
            model_key="approach_a_lgbm",
            organization_id=None,
            top_k=10,
            policy=policy,
            cold_start_profile={
                "organization_type": "Hospital",
                "region": "West",
                "size": "Large",
                "preferred_categories": ["Packaging supplies"],
            },
            log_impression=False,
        )
        assert cs_resp["is_cold_start"] is True
        assert cs_resp["rule_violations"] == 0
        assert len(cs_resp["recommendations"]) == 10

        # Product anchor test (Related vs Approved Alternatives)
        anchor_resp = engine.recommend(
            model_key="approach_a_hybrid",
            organization_id="O0001",
            top_k=5,
            mode="product_anchor",
            anchor_item_id="I0001",
            policy=policy,
            log_impression=False,
        )
        assert "I0001" not in [r["item_id"] for r in anchor_resp["recommendations"]]
        assert isinstance(anchor_resp["approved_alternatives"], list)

        # Real-time event logging & sequence update
        engine.log_event("O0001", "I0010", "purchase", quantity=5, unit_price_usd=20.0)
        hist = engine.get_org_history("O0001", limit=5)
        assert hist["item_id"].iloc[0] == "I0010"

        # Verify impressions were logged
        imps = engine.store.get_recent_impressions(limit=20)
        assert len(imps) >= 10


def test_semantic_ids_bijective():
    engine = RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR)
    tok = engine.onerec.tokenizer
    assert len(tok.item_to_code) == 1000
    assert len(tok.code_to_item) == 1000


def test_fastapi_endpoints():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Bespoke GraphiteRx web UI served at root
    ui_r = client.get("/")
    assert ui_r.status_code == 200
    assert "GraphiteRx" in ui_r.text

    # Auth login + storefront + product detail + catalog search
    login_r = client.post("/auth/login", json={"user_or_org_id": "U_O0001"})
    assert login_r.status_code == 200
    assert login_r.json()["organization"]["organization_id"] == "O0001"

    sf_r = client.get("/storefront/O0001")
    assert sf_r.status_code == 200
    sf = sf_r.json()
    assert len(sf["recommended_for_you"]) == 12

    prod_r = client.get("/product/I0001?organization_id=O0001")
    assert prod_r.status_code == 200
    assert prod_r.json()["product"]["item_id"] == "I0001"

    # Ensure open policy for deterministic API checks, then restore
    client.put("/rules", json={"blocked_suppliers": []})

    cat_r = client.get("/catalog?q=Packaging")
    assert cat_r.status_code == 200
    assert cat_r.json()["total_matches"] > 0

    rec = client.post(
        "/recommend",
        json={"model_key": "approach_c_onerec", "organization_id": "O0001", "top_k": 5, "log_impression": False},
    )
    assert rec.status_code == 200
    body = rec.json()
    assert len(body["recommendations"]) == 5
    assert body["rule_violations"] == 0


def test_new_facility_registration_persists_search_and_relogin_personalization():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "new_org_runtime.db"
        engine1 = RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR, db_path=db_path)

        # Register brand-new account O0501 (starts with facility-type/popularity recommendations, not random)
        engine1.register_organization(
            organization_id="O0501",
            organization_type="Hospital",
            region="West",
            size="Large",
            preferred_categories=[],
        )
        initial = engine1.recommend(
            model_key="approach_a_lgbm",
            organization_id="O0501",
            top_k=8,
            log_impression=False,
        )
        assert initial["is_cold_start"] is True
        assert len(initial["recommendations"]) == 8

        # User searches & clicks / views a specific category item (e.g. Packaging supplies)
        pkg_sku = engine1.bundle.products[
            engine1.bundle.products["category"] == "Packaging supplies"
        ].iloc[0]["item_id"]
        engine1.log_event("O0501", pkg_sku, "search_result_click", unit_price_usd=25.0)
        engine1.log_event("O0501", pkg_sku, "cart_add", unit_price_usd=25.0)

        # Simulate signing out and signing back in with a fresh engine instance reading the same DB
        engine2 = RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR, db_path=db_path)
        after_relogin = engine2.recommend(
            model_key="approach_a_lgbm",
            organization_id="O0501",
            top_k=8,
            log_impression=False,
        )
        assert after_relogin["is_cold_start"] is False
        cats_after = [r["category"] for r in after_relogin["recommendations"]]
        assert "Packaging supplies" in cats_after
        assert after_relogin["recommendations"] != initial["recommendations"]
