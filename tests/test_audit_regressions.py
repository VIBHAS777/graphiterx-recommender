"""Regression tests covering release-blocker checks from the GraphiteRx QA audit."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.config import ARTIFACTS_DIR
from src.pipeline import MODEL_LABELS, RecommenderEngine


@pytest.fixture()
def audit_client():
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = RecommenderEngine.load_from_artifacts(
            ARTIFACTS_DIR, db_path=Path(tmpdir) / "audit.db"
        )
        orig_get_engine = api_main.get_engine
        api_main.get_engine = lambda: engine
        try:
            with TestClient(api_main.app) as c:
                assert c.put("/rules", json={}).is_success
                yield c, engine
        finally:
            api_main.get_engine = orig_get_engine


def _all_storefront_items(data):
    return data["recommended_for_you"] + data["inspired_items"] + data["buy_again"]


@pytest.mark.parametrize("model", list(MODEL_LABELS))
def test_category_cannot_reopen_restricted_items(audit_client, model):
    client, _ = audit_client
    cat = "Packaging supplies"
    client.put("/rules", json={"restricted_categories": [cat]})
    assert client.get("/catalog", params={"category": cat}).json()["total_matches"] == 0
    data = client.get("/storefront/O0001", params={"category": cat, "model_key": model}).json()
    assert (data["eligible_catalogue_count"], len(_all_storefront_items(data))) == (0, 0)


@pytest.mark.parametrize("model", list(MODEL_LABELS))
def test_category_retains_allowlist(audit_client, model):
    client, _ = audit_client
    client.put("/rules", json={"allowed_suppliers_only": ["S001"]})
    data = client.get(
        "/storefront/O0001", params={"category": "Packaging supplies", "model_key": model}
    ).json()
    assert not {i["supplier_id"] for i in _all_storefront_items(data)} - {"S001"}


@pytest.mark.parametrize("model", list(MODEL_LABELS))
def test_fills_when_enough_eligible(audit_client, model):
    client, _ = audit_client
    client.put("/rules", json={"allowed_suppliers_only": ["S001"]})
    data = client.post("/recommend", json={"organization_id": "O0001", "model_key": model, "top_k": 10}).json()
    assert data["eligible_catalogue_count"] == 25
    assert len(data["recommendations"]) == 10


@pytest.mark.parametrize(
    "rule",
    [
        {"allowed_suppliers_only": []},
        {"max_unit_price_usd": 10},
        {"out_of_stock_items": ["I0500"]},
        {"blocked_suppliers": ["S021"]},  # I0500's actual supplier in dataset
        {"restricted_categories": ["Packaging supplies"]},
    ],
)
def test_checkout_obeys_active_policy(audit_client, rule):
    client, engine = audit_client
    client.put("/rules", json=rule)
    assert not client.get("/product/I0500").json()["product"]["is_eligible"]
    n = len(engine.get_org_history("O0001", 10000))
    r = client.post("/checkout", json={"organization_id": "O0001", "items": [{"item_id": "I0500"}]})
    assert 400 <= r.status_code < 500
    assert len(engine.get_org_history("O0001", 10000)) == n


def test_atomic_checkout_and_negative_event_validation(audit_client):
    client, engine = audit_client
    n = len(engine.get_org_history("O0001", 10000))
    r = client.post(
        "/checkout",
        json={"organization_id": "O0001", "items": [{"item_id": "I0001"}, {"item_id": "MISSING"}]},
    )
    assert 400 <= r.status_code < 500
    assert len(engine.get_org_history("O0001", 10000)) == n

    r_empty = client.post("/checkout", json={"organization_id": "O0001", "items": []})
    assert r_empty.status_code == 422

    r_neg = client.post(
        "/events",
        json={"organization_id": "O0001", "item_id": "I0001", "quantity": -3, "event_type": "purchase"},
    )
    assert r_neg.status_code == 422


def test_consistent_id_invalid_context_alternatives_and_suggested_id(audit_client):
    client, _ = audit_client

    r_case = client.post("/recommend", json={"organization_id": "o0001"})
    assert r_case.status_code == 200
    assert r_case.json()["organization_id"] == "O0001"
    assert not r_case.json()["is_cold_start"]

    for body in [
        {"mode": "unknown"},
        {"mode": "product_anchor"},
        {"mode": "product_anchor", "anchor_item_id": "MISSING"},
        {"top_k": True},
        {"top_k": "3"},
    ]:
        r_bad = client.post("/recommend", json=body)
        assert 400 <= r_bad.status_code < 500

    d = client.get("/product/I0001").json()
    assert d["approved_alternatives"]
    assert all(a.get("price_tier") == d["product"]["price_tier"] for a in d["approved_alternatives"])

    assert client.post("/auth/register", json={"organization_id": "O0502"}).status_code == 200
    proposed = client.get("/metadata").json()["next_suggested_org_id"]
    assert client.post("/auth/login", json={"user_or_org_id": proposed}).status_code == 404
