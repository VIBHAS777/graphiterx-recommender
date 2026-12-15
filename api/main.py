"""FastAPI serving layer + GraphiteRx Marketplace Web UI backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, BASE_DIR, DEFAULT_TOP_K
from src.pipeline import MODEL_LABELS, RecommenderEngine, load_benchmark_results
from src.rules import EligibilityPolicy, get_eligible_item_set

FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="GraphiteRx Marketplace & Three-Generation Recommender API",
    description="Serving API and bespoke GraphiteRx B2B Marketplace UI.",
    version="1.1.0",
)


@lru_cache(maxsize=1)
def get_engine() -> RecommenderEngine:
    return RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR)


class ColdStartProfile(BaseModel):
    organization_type: str = "Hospital"
    region: str = "Northeast"
    size: str = "Medium"
    preferred_categories: List[str] = Field(default_factory=list)


class LoginRequest(BaseModel):
    user_or_org_id: str


class RegisterOrgRequest(BaseModel):
    organization_id: str
    organization_type: str = "Hospital"
    region: str = "Northeast"
    size: str = "Medium"
    preferred_categories: List[str] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    model_key: str = "approach_a_lgbm"
    organization_id: Optional[str] = None
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    mode: str = "dashboard"
    anchor_item_id: Optional[str] = None
    cold_start_profile: Optional[ColdStartProfile] = None
    log_impression: bool = True


class EventRequest(BaseModel):
    organization_id: str
    item_id: str
    event_type: str = Field(..., pattern="^(view|search_result_click|cart_add|purchase)$")
    quantity: float = 1.0


class CheckoutItem(BaseModel):
    item_id: str
    quantity: float = Field(default=1.0, ge=1.0)


class CheckoutRequest(BaseModel):
    organization_id: str
    items: List[CheckoutItem]


class FeedbackRequest(BaseModel):
    organization_id: str
    item_id: str
    action_type: str
    request_id: Optional[str] = None


class PolicyUpdateRequest(BaseModel):
    blocked_suppliers: List[str] = Field(default_factory=list)
    restricted_categories: List[str] = Field(default_factory=list)
    out_of_stock_items: List[str] = Field(default_factory=list)
    max_unit_price_usd: Optional[float] = None
    allowed_suppliers_only: Optional[List[str]] = None


def _human_reason(item: Dict[str, Any]) -> str:
    exp = item.get("explanation") or {}
    purch_all = float(exp.get("purch_all") or 0.0)
    cf = float(exp.get("cf_score") or 0.0)
    rec = float(exp.get("recency_score") or 0.0)
    src = exp.get("source", "")
    if purch_all >= 2:
        return f"Frequently reordered ({int(purch_all)} orders)"
    if rec > 0.45:
        return "Based on recent activity"
    if cf > 0.45:
        return "Popular with similar facilities"
    if "lightgcn" in src:
        return "Matched to your supply network"
    if "onerec" in src:
        return "Predicted next restock"
    if "twotower" in src:
        return "Matched to facility profile"
    return "Recommended for your facility"


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_ui() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/health")
def health() -> Dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "organizations": len(engine.get_all_organizations_df()),
        "products": len(engine.bundle.products),
        "available_models": list(MODEL_LABELS.keys()),
    }


@app.get("/models")
def list_models() -> Dict[str, str]:
    return MODEL_LABELS


@app.get("/organizations")
def list_organizations(limit: int = 550) -> List[Dict[str, Any]]:
    engine = get_engine()
    return engine.get_all_organizations_df().head(limit).to_dict(orient="records")


@app.post("/auth/login")
def login(req: LoginRequest) -> Dict[str, Any]:
    engine = get_engine()
    engine.refresh_live_state()
    token = req.user_or_org_id.strip().upper()
    if token.startswith("U_"):
        token = token[2:]
    orgs = engine.get_all_organizations_df()
    match = orgs[orgs["organization_id"] == token]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Account '{req.user_or_org_id}' not found.")
    row = match.iloc[0].to_dict()
    return {"organization": row}


@app.post("/auth/register")
def register(req: RegisterOrgRequest) -> Dict[str, Any]:
    engine = get_engine()
    clean_id = req.organization_id.strip().upper()
    if clean_id.startswith("U_"):
        clean_id = clean_id[2:]
    if not clean_id:
        raise HTTPException(status_code=400, detail="Facility ID cannot be empty.")
    rec = engine.register_organization(
        organization_id=clean_id,
        organization_type=req.organization_type,
        region=req.region,
        size=req.size,
        preferred_categories=req.preferred_categories,
    )
    return {"organization": rec}


@app.get("/metadata")
def catalog_metadata() -> Dict[str, Any]:
    engine = get_engine()
    prods = engine.bundle.products
    return {
        "categories": sorted(prods["category"].unique().tolist()),
        "suppliers": sorted(prods["supplier_id"].unique().tolist()),
        "next_suggested_org_id": f"O{len(engine.get_all_organizations_df()) + 1:04d}",
        "models": MODEL_LABELS,
    }


@app.get("/storefront/{organization_id}")
def get_storefront(
    organization_id: str,
    model_key: str = Query(default="approach_a_lgbm"),
    category: str = Query(default="All"),
    anchor_item_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    engine = get_engine()
    engine.refresh_live_state()
    if model_key not in MODEL_LABELS:
        raise HTTPException(status_code=400, detail=f"Unknown model_key: {model_key}")

    orgs = engine.get_all_organizations_df()
    match = orgs[orgs["organization_id"] == organization_id.upper()]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Organization '{organization_id}' not found.")
    org_info = match.iloc[0].to_dict()

    base_policy = engine.store.get_policy()
    if category != "All":
        restricted = set(engine.bundle.products["category"].unique()) - {category}
        display_policy = EligibilityPolicy(
            blocked_suppliers=base_policy.blocked_suppliers,
            restricted_categories=restricted,
            out_of_stock_items=base_policy.out_of_stock_items,
            max_unit_price_usd=base_policy.max_unit_price_usd,
        )
    else:
        display_policy = base_policy

    rec_resp = engine.recommend(
        model_key=model_key,
        organization_id=org_info["organization_id"],
        top_k=12,
        mode="dashboard",
        policy=display_policy,
        log_impression=True,
    )
    for item in rec_resp["recommendations"]:
        item["reason_label"] = _human_reason(item)

    # Buy it again (recent repeat purchases for this org)
    hist = engine.get_org_history(org_info["organization_id"], limit=150)
    eligible_set = get_eligible_item_set(engine.bundle.products, display_policy)
    prod_lookup = engine.bundle.products.set_index("item_id").to_dict(orient="index")

    past_purchases = (
        hist[(hist["event_type"] == "purchase") & (hist["item_id"].isin(eligible_set))]
        .drop_duplicates(subset=["item_id"])
        .head(4)
    )
    buy_again = []
    for row in past_purchases.itertuples(index=False):
        p = prod_lookup[row.item_id]
        buy_again.append(
            {
                "item_id": row.item_id,
                "item_name": p["item_name"],
                "category": p["category"],
                "supplier_id": p["supplier_id"],
                "reference_price_usd": float(p["reference_price_usd"]),
                "price_tier": p["price_tier"],
                "reason_label": "Previously ordered by your facility",
            }
        )

    # Inspired by recent activity
    resolved_anchor = anchor_item_id
    if not resolved_anchor and not hist.empty:
        resolved_anchor = str(hist.iloc[0]["item_id"])

    inspired_anchor = None
    inspired_items: List[Dict[str, Any]] = []
    if resolved_anchor and resolved_anchor in prod_lookup:
        ap = prod_lookup[resolved_anchor]
        inspired_anchor = {
            "item_id": resolved_anchor,
            "item_name": ap["item_name"],
            "category": ap["category"],
        }
        sim_resp = engine.recommend(
            model_key="approach_a_hybrid",
            organization_id=org_info["organization_id"],
            top_k=4,
            mode="product_anchor",
            anchor_item_id=resolved_anchor,
            policy=display_policy,
            log_impression=False,
        )
        for item in sim_resp["recommendations"]:
            item["reason_label"] = f"Similar to {resolved_anchor}"
        inspired_items = sim_resp["recommendations"]

    return {
        "organization": org_info,
        "is_cold_start": rec_resp["is_cold_start"],
        "model_key": model_key,
        "eligible_catalogue_count": rec_resp["eligible_catalogue_count"],
        "total_catalogue_count": len(engine.bundle.products),
        "recommended_for_you": rec_resp["recommendations"],
        "buy_again": buy_again,
        "inspired_anchor": inspired_anchor,
        "inspired_items": inspired_items,
    }


@app.get("/product/{item_id}")
def get_product_detail(
    item_id: str,
    organization_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    engine = get_engine()
    engine.refresh_live_state()
    prods = engine.bundle.products
    match = prods[prods["item_id"] == item_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Product '{item_id}' not found.")

    prod = match.iloc[0].to_dict()
    policy = engine.store.get_policy()
    eligible_set = get_eligible_item_set(prods, policy)
    prod["is_eligible"] = item_id in eligible_set
    prod["semantic_id"] = engine.onerec.tokenizer.human_readable_code(item_id)

    anchor_resp = engine.recommend(
        model_key="approach_a_hybrid",
        organization_id=organization_id,
        top_k=4,
        mode="product_anchor",
        anchor_item_id=item_id,
        policy=policy,
        log_impression=True,
    )
    for r in anchor_resp["recommendations"]:
        r["reason_label"] = "Customers also purchased"

    return {
        "product": prod,
        "related_products": anchor_resp["recommendations"],
        "approved_alternatives": anchor_resp["approved_alternatives"],
    }


@app.get("/catalog")
def search_catalog(
    q: str = Query(default=""),
    category: str = Query(default="All"),
    limit: int = Query(default=24, ge=1, le=100),
) -> Dict[str, Any]:
    engine = get_engine()
    prods = engine.bundle.products.copy()
    policy = engine.store.get_policy()
    eligible_set = get_eligible_item_set(prods, policy)
    prods = prods[prods["item_id"].isin(eligible_set)]

    if category != "All":
        prods = prods[prods["category"] == category]
    if q.strip():
        ql = q.strip().lower()
        mask = (
            prods["item_id"].str.lower().str.contains(ql, regex=False)
            | prods["item_name"].str.lower().str.contains(ql, regex=False)
            | prods["category"].str.lower().str.contains(ql, regex=False)
            | prods["supplier_id"].str.lower().str.contains(ql, regex=False)
        )
        prods = prods[mask]

    return {
        "total_matches": int(len(prods)),
        "items": prods.head(limit).to_dict(orient="records"),
    }


@app.get("/orders/{organization_id}")
def get_orders(organization_id: str, limit: int = 40) -> Dict[str, Any]:
    engine = get_engine()
    hist = engine.get_org_history(organization_id.upper(), limit=200)
    orders = hist[hist["event_type"] == "purchase"].head(limit).copy()
    if orders.empty:
        return {"orders": []}
    orders["date"] = orders["date"].dt.strftime("%Y-%m-%d")
    cols = [
        "event_id",
        "transaction_id",
        "date",
        "item_id",
        "item_name",
        "category",
        "supplier_id",
        "quantity",
        "reference_price_usd",
    ]
    records = orders[[c for c in cols if c in orders.columns]].fillna("").to_dict(orient="records")
    return {"orders": records}


@app.post("/checkout")
def checkout(req: CheckoutRequest) -> Dict[str, Any]:
    engine = get_engine()
    prod_lookup = engine.bundle.products.set_index("item_id").to_dict(orient="index")
    logged = []
    for item in req.items:
        if item.item_id not in prod_lookup:
            raise HTTPException(status_code=404, detail=f"Unknown item_id: {item.item_id}")
        price = float(prod_lookup[item.item_id]["reference_price_usd"])
        ev = engine.log_event(
            organization_id=req.organization_id.upper(),
            item_id=item.item_id,
            event_type="purchase",
            quantity=item.quantity,
            unit_price_usd=price,
        )
        logged.append(ev)
    return {"status": "order_placed", "orders": logged}


@app.get("/products")
def list_products(limit: int = 100) -> List[Dict[str, Any]]:
    engine = get_engine()
    return engine.bundle.products.head(limit).to_dict(orient="records")


@app.post("/recommend")
def recommend(req: RecommendRequest) -> Dict[str, Any]:
    engine = get_engine()
    if req.model_key not in MODEL_LABELS:
        raise HTTPException(status_code=400, detail=f"Unknown model_key: {req.model_key}")
    return engine.recommend(
        model_key=req.model_key,
        organization_id=req.organization_id,
        top_k=req.top_k,
        mode=req.mode,
        anchor_item_id=req.anchor_item_id,
        cold_start_profile=req.cold_start_profile.model_dump() if req.cold_start_profile else None,
        log_impression=req.log_impression,
    )


@app.post("/events")
def log_event(req: EventRequest) -> Dict[str, Any]:
    engine = get_engine()
    prod_rows = engine.bundle.products[engine.bundle.products["item_id"] == req.item_id]
    if prod_rows.empty:
        raise HTTPException(status_code=404, detail=f"Unknown item_id: {req.item_id}")
    price = float(prod_rows.iloc[0]["reference_price_usd"])
    ev = engine.log_event(
        organization_id=req.organization_id.upper(),
        item_id=req.item_id,
        event_type=req.event_type,
        quantity=req.quantity,
        unit_price_usd=price,
    )
    return {"status": "logged", "event": ev}


@app.delete("/events")
def clear_events() -> Dict[str, Any]:
    engine = get_engine()
    deleted = engine.store.clear_live_events()
    engine.refresh_live_state(force=True)
    return {"status": "cleared", "deleted_count": deleted}


@app.post("/feedback")
def log_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    engine = get_engine()
    engine.store.log_feedback(
        organization_id=req.organization_id,
        item_id=req.item_id,
        action_type=req.action_type,
        request_id=req.request_id,
    )
    return {"status": "recorded"}


@app.get("/rules")
def get_rules() -> Dict[str, Any]:
    engine = get_engine()
    return engine.store.get_policy().to_dict()


@app.put("/rules")
def update_rules(req: PolicyUpdateRequest) -> Dict[str, Any]:
    engine = get_engine()
    policy = EligibilityPolicy.from_dict(req.model_dump())
    engine.store.save_policy(policy)
    return {"status": "updated", "policy": policy.to_dict()}


@app.get("/impressions")
def get_impressions(limit: int = 100) -> List[Dict[str, Any]]:
    engine = get_engine()
    return engine.store.get_recent_impressions(limit=limit)


@app.get("/benchmark")
def get_benchmark() -> Dict[str, Any]:
    res = load_benchmark_results(ARTIFACTS_DIR)
    if res is None:
        raise HTTPException(status_code=404, detail="Benchmark results not found. Run src/train_all.py first.")
    return res
