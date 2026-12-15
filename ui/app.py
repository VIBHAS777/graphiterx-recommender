"""GraphiteRx — Personalized Hospital Procurement Storefront (Amazon-style Testing UI)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR
from src.pipeline import MODEL_LABELS, RecommenderEngine
from src.rules import EligibilityPolicy, get_eligible_item_set

st.set_page_config(
    page_title="GraphiteRx — Healthcare Procurement Marketplace",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Storefront CSS (Clean B2B Amazon-style Medical Marketplace) ────────────────
st.markdown(
    """
    <style>
    /* Hide default Streamlit sidebar toggle & padding clutter when logged out/in */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }
    .grx-topbar {
        background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
        color: #ffffff;
        padding: 14px 22px;
        border-radius: 12px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .grx-brand {
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .grx-brand span {
        color: #2dd4bf;
    }
    .grx-sub {
        font-size: 0.85rem;
        color: #cbd5e1;
        margin-top: 2px;
    }
    .grx-hero {
        background: linear-gradient(120deg, #0f766e 0%, #0f172a 100%);
        color: #ffffff;
        padding: 22px 28px;
        border-radius: 14px;
        margin-bottom: 22px;
    }
    .grx-hero h2 {
        margin: 0 0 6px 0;
        font-size: 1.45rem;
        color: #ffffff;
    }
    .grx-hero p {
        margin: 0;
        color: #ccfbf1;
        font-size: 0.95rem;
    }
    .prod-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 16px;
        min-height: 215px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 8px;
    }
    .prod-cat {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #0f766e;
        background: #f0fdfa;
        padding: 3px 8px;
        border-radius: 999px;
        display: inline-block;
        margin-bottom: 8px;
    }
    .prod-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.3;
        margin-bottom: 6px;
    }
    .prod-meta {
        font-size: 0.80rem;
        color: #64748b;
        margin-bottom: 8px;
    }
    .prod-price {
        font-size: 1.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 4px;
    }
    .prod-reason {
        font-size: 0.76rem;
        color: #0369a1;
        background: #f0f9ff;
        padding: 4px 8px;
        border-radius: 6px;
        margin-top: 6px;
    }
    .eligible-badge {
        font-size: 0.73rem;
        color: #15803d;
        font-weight: 600;
    }
    .login-box {
        max-width: 520px;
        margin: 24px auto;
        padding: 28px 32px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Connecting to GraphiteRx Catalogue & Personalization Engine...")
def get_engine() -> RecommenderEngine:
    return RecommenderEngine.load_from_artifacts(ARTIFACTS_DIR)


def _init_session_state() -> None:
    defaults = {
        "logged_in_org": None,  # e.g. "O0001" or None if cold-start / signed out
        "logged_in_user": None,  # e.g. "U_O0001"
        "cold_start_profile": None,
        "page": "home",  # "home" | "product" | "cart" | "orders" | "search"
        "selected_sku": None,
        "search_query": "",
        "selected_category": "All",
        "cart": {},  # item_id -> quantity
        "active_model": "approach_a_lgbm",
        "last_viewed_anchor": None,
        "toast_msg": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _human_reason(item: Dict[str, Any]) -> str:
    exp = item.get("explanation") or {}
    purch_all = float(exp.get("purch_all") or 0.0)
    cf = float(exp.get("cf_score") or 0.0)
    rec = float(exp.get("recency_score") or 0.0)
    src = exp.get("source", "")
    if purch_all >= 2:
        return f"Frequently reordered by your facility ({int(purch_all)} orders)"
    if rec > 0.45:
        return "Based on your recent browsing & cart activity"
    if cf > 0.45:
        return "Popular with similar healthcare facilities"
    if "lightgcn" in src:
        return "Graph-matched to your facility's supply network"
    if "onerec" in src:
        return "Predicted next item from your order sequence"
    if "twotower" in src:
        return "Matched to your facility profile & category mix"
    return "Recommended for your facility"


def _resolve_login(raw_input: str, orgs_df: pd.DataFrame) -> Optional[Dict[str, str]]:
    token = raw_input.strip().upper()
    if not token:
        return None
    if token.startswith("U_"):
        token = token[2:]
    match = orgs_df[orgs_df["organization_id"] == token]
    if match.empty:
        return None
    row = match.iloc[0]
    return {
        "organization_id": row["organization_id"],
        "authorized_user_id": row["authorized_user_id"],
        "organization_type": row["organization_type"],
        "region": row["region"],
        "size": row["size"],
    }


def _add_to_cart(engine: RecommenderEngine, item_id: str, qty: int = 1, prod_price: float = 0.0) -> None:
    cart = st.session_state.cart
    cart[item_id] = int(cart.get(item_id, 0)) + int(qty)
    st.session_state.cart = cart
    st.session_state.last_viewed_anchor = item_id
    if st.session_state.logged_in_org:
        engine.log_event(
            organization_id=st.session_state.logged_in_org,
            item_id=item_id,
            event_type="cart_add",
            quantity=float(qty),
            unit_price_usd=prod_price,
        )
    st.session_state.toast_msg = f"Added {item_id} (x{qty}) to cart."


def _open_product_page(engine: RecommenderEngine, item_id: str, prod_price: float, from_search: bool = False) -> None:
    st.session_state.selected_sku = item_id
    st.session_state.last_viewed_anchor = item_id
    st.session_state.page = "product"
    if st.session_state.logged_in_org:
        ev_type = "search_result_click" if from_search else "view"
        engine.log_event(
            organization_id=st.session_state.logged_in_org,
            item_id=item_id,
            event_type=ev_type,
            unit_price_usd=prod_price,
        )


def _buy_now(engine: RecommenderEngine, item_id: str, qty: int, prod_price: float) -> None:
    if st.session_state.logged_in_org:
        engine.log_event(
            organization_id=st.session_state.logged_in_org,
            item_id=item_id,
            event_type="purchase",
            quantity=float(qty),
            unit_price_usd=prod_price,
        )
        st.session_state.last_viewed_anchor = item_id
        st.session_state.toast_msg = f"Order placed for {item_id} (x{qty})! Recommendations updated."
    else:
        st.session_state.toast_msg = "Sign in with a facility account to place orders."


def _render_product_card(
    col: Any,
    engine: RecommenderEngine,
    item: Dict[str, Any],
    key_prefix: str,
    show_reason: bool = True,
    from_search: bool = False,
) -> None:
    item_id = item["item_id"]
    price = float(item["reference_price_usd"])
    reason_html = f'<div class="prod-reason">✨ {_human_reason(item)}</div>' if show_reason else ""
    with col:
        st.markdown(
            f"""
            <div class="prod-card">
                <div>
                    <span class="prod-cat">{item['category']}</span>
                    <div class="prod-title">{item['item_name']}</div>
                    <div class="prod-meta">SKU <b>{item_id}</b> • Supplier {item['supplier_id']}</div>
                </div>
                <div>
                    <div class="prod-price">${price:,.2f}</div>
                    <div class="eligible-badge">✓ Contract Eligible • In Stock</div>
                    {reason_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        if b1.button("View", key=f"{key_prefix}_view_{item_id}", use_container_width=True):
            _open_product_page(engine, item_id, price, from_search=from_search)
            st.rerun()
        if b2.button("Add to Cart", key=f"{key_prefix}_cart_{item_id}", type="primary", use_container_width=True):
            _add_to_cart(engine, item_id, qty=1, prod_price=price)
            st.rerun()


def _render_login_screen(engine: RecommenderEngine) -> None:
    st.markdown(
        """
        <div class="grx-topbar">
            <div>
                <div class="grx-brand">Graphite<span>Rx</span></div>
                <div class="grx-sub">Hospital &amp; Healthcare Procurement Marketplace</div>
            </div>
            <div style="font-size:0.85rem; color:#94a3b8;">Sign in to access contracted catalog</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    orgs_df = engine.get_all_organizations_df()
    sample_ids = orgs_df["organization_id"].head(20).tolist()
    all_cats = sorted(engine.bundle.products["category"].unique().tolist())

    c_left, c_mid, c_right = st.columns([1, 1.4, 1])
    with c_mid:
        st.markdown("### Sign in to GraphiteRx")
        st.caption("Sign in with your existing facility User ID (`U_O0001` or `O0001`) to load your personalized procurement storefront.")

        tab_existing, tab_new = st.tabs(["Existing Facility Account", "Create New Facility Account"])

        with tab_existing:
            quick_pick = st.selectbox(
                "Quick-select an existing facility ID",
                options=orgs_df["organization_id"].tolist(),
                format_func=lambda oid: (
                    f"{oid} (User: U_{oid}) — "
                    f"{orgs_df.loc[orgs_df['organization_id'] == oid, 'organization_type'].iloc[0]} • "
                    f"{orgs_df.loc[orgs_df['organization_id'] == oid, 'region'].iloc[0]}"
                ),
                index=0,
                key="login_quick_pick",
            )
            typed_id = st.text_input(
                "Or enter User / Organization ID directly",
                value="",
                placeholder="e.g. U_O0042 or O0042",
                key="login_typed_id",
            )
            if st.button("Sign In to Storefront", type="primary", use_container_width=True, key="login_submit_existing"):
                target = typed_id.strip() if typed_id.strip() else quick_pick
                info = _resolve_login(target, orgs_df)
                if info is None:
                    st.error(f"Account `{target}` not found. Try an ID like `O0001` or `U_O0001`.")
                else:
                    st.session_state.logged_in_org = info["organization_id"]
                    st.session_state.logged_in_user = info["authorized_user_id"]
                    st.session_state.cold_start_profile = None
                    st.session_state.page = "home"
                    st.session_state.cart = {}
                    st.session_state.last_viewed_anchor = None
                    st.rerun()

            st.caption(f"Sample IDs: {', '.join(sample_ids[:8])}")

        with tab_new:
            next_num = len(orgs_df) + 1
            default_new_id = f"O{next_num:04d}"
            new_org_id = st.text_input(
                "Choose a Facility ID",
                value=default_new_id,
                placeholder="e.g. O0501",
                key="new_org_id_input",
            ).strip().upper()
            cs_type = st.selectbox("Facility Type", ["Hospital", "Clinic", "Pharmacy"], key="cs_type")
            cs_region = st.selectbox("Region", ["Northeast", "Midwest", "South", "West"], key="cs_region")
            cs_size = st.selectbox("Facility Size", ["Small", "Medium", "Large"], key="cs_size")
            cs_cats = st.multiselect("Primary Supply Needs (Optional)", all_cats, default=[], key="cs_cats")
            if st.button("Create Account & Sign In", type="primary", use_container_width=True, key="login_submit_new"):
                clean_id = new_org_id[2:] if new_org_id.startswith("U_") else new_org_id
                if not clean_id:
                    st.error("Please enter a valid Facility ID.")
                else:
                    reg = engine.register_organization(
                        organization_id=clean_id,
                        organization_type=cs_type,
                        region=cs_region,
                        size=cs_size,
                        preferred_categories=cs_cats,
                    )
                    st.session_state.logged_in_org = reg["organization_id"]
                    st.session_state.logged_in_user = reg["authorized_user_id"]
                    st.session_state.cold_start_profile = None
                    st.session_state.page = "home"
                    st.session_state.cart = {}
                    st.session_state.last_viewed_anchor = None
                    st.session_state.toast_msg = f"Account {reg['organization_id']} created! Sign back in anytime with {reg['organization_id']} or {reg['authorized_user_id']}."
                    st.rerun()


def _render_header(engine: RecommenderEngine, org_info: Optional[Dict[str, Any]]) -> None:
    if org_info:
        deliver_label = (
            f"Delivering to <b>{org_info['organization_id']}</b> "
            f"({org_info['organization_type']} • {org_info['region']} • {org_info['size']}) "
            f"| Signed in as <code>{org_info['authorized_user_id']}</code>"
        )
    else:
        cs = st.session_state.cold_start_profile or {}
        deliver_label = (
            f"New Onboarding Account ({cs.get('organization_type', 'Hospital')} • "
            f"{cs.get('region', 'West')} • {cs.get('size', 'Medium')})"
        )

    cart_count = sum(st.session_state.cart.values())

    st.markdown(
        f"""
        <div class="grx-topbar">
            <div>
                <div class="grx-brand">Graphite<span>Rx</span></div>
                <div class="grx-sub">{deliver_label}</div>
            </div>
            <div style="font-size:0.85rem; color:#cbd5e1;">
                Contracted Healthcare Supply Marketplace
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Amazon-style navigation + search bar
    c_home, c_search, c_go, c_orders, c_cart, c_signout = st.columns([0.9, 3.6, 0.8, 1.1, 1.0, 1.0])
    if c_home.button("🏠 Storefront", use_container_width=True):
        st.session_state.page = "home"
        st.session_state.search_query = ""
        st.rerun()

    query_val = c_search.text_input(
        "Search GraphiteRx catalogue",
        value=st.session_state.search_query,
        placeholder="Search supplies, SKU ID (e.g. I0240), category, or supplier...",
        label_visibility="collapsed",
        key="header_search_input",
    )
    if c_go.button("🔍 Search", use_container_width=True, key="header_search_btn"):
        st.session_state.search_query = query_val
        st.session_state.page = "search" if query_val.strip() else "home"
        st.rerun()

    if c_orders.button("📦 Orders", use_container_width=True):
        st.session_state.page = "orders"
        st.rerun()

    if c_cart.button(f"🛒 Cart ({cart_count})", type="primary" if cart_count > 0 else "secondary", use_container_width=True):
        st.session_state.page = "cart"
        st.rerun()

    if c_signout.button("Switch User", use_container_width=True):
        st.session_state.logged_in_org = None
        st.session_state.logged_in_user = None
        st.session_state.cold_start_profile = None
        st.session_state.page = "home"
        st.rerun()

    # Category quick bar
    all_cats = ["All"] + sorted(engine.bundle.products["category"].unique().tolist())
    cat_cols = st.columns(len(all_cats))
    for idx, cat in enumerate(all_cats):
        is_sel = st.session_state.selected_category == cat
        label = cat if cat == "All" else cat.replace(" supplies", "").replace(" accessories", "")
        if cat_cols[idx].button(
            label,
            key=f"cat_pill_{idx}",
            type="primary" if is_sel else "secondary",
            use_container_width=True,
        ):
            st.session_state.selected_category = cat
            if st.session_state.page != "home":
                st.session_state.page = "home"
            st.rerun()

    # Subtle compact test controls (collapsed by default so storefront stays uncluttered)
    with st.expander("⚙️ Procurement Policy & Engine Controls (Testing)", expanded=False):
        p_col1, p_col2, p_col3 = st.columns([2, 2, 1])
        with p_col1:
            model_choice = st.selectbox(
                "Personalization Engine",
                options=list(MODEL_LABELS.keys()),
                index=list(MODEL_LABELS.keys()).index(st.session_state.active_model),
                format_func=lambda k: MODEL_LABELS[k],
                key="hdr_model_choice",
            )
            if model_choice != st.session_state.active_model:
                st.session_state.active_model = model_choice
                st.rerun()
        with p_col2:
            cur_pol = engine.store.get_policy()
            all_sups = sorted(engine.bundle.products["supplier_id"].unique().tolist())
            blocked = st.multiselect(
                "Contractually Blocked Suppliers",
                all_sups,
                default=sorted(cur_pol.blocked_suppliers),
                key="hdr_blocked_sups",
            )
        with p_col3:
            st.write("")
            st.write("")
            if st.button("Apply Policy", use_container_width=True, key="hdr_apply_policy"):
                engine.store.save_policy(
                    EligibilityPolicy(
                        blocked_suppliers=set(blocked),
                        restricted_categories=set(cur_pol.restricted_categories),
                        out_of_stock_items=set(cur_pol.out_of_stock_items),
                        max_unit_price_usd=cur_pol.max_unit_price_usd,
                        allowed_suppliers_only=(
                            set(cur_pol.allowed_suppliers_only)
                            if cur_pol.allowed_suppliers_only is not None
                            else None
                        ),
                    )
                )
                st.rerun()


def _render_home(engine: RecommenderEngine, org_info: Optional[Dict[str, Any]]) -> None:
    org_id = st.session_state.logged_in_org
    cs_profile = st.session_state.cold_start_profile
    policy = engine.store.get_policy()
    selected_cat = st.session_state.selected_category
    all_cats = set(engine.bundle.products["category"].unique())

    # Intersect selected category with saved policy restrictions & preserve allowlist
    effective_restricted = (
        set(policy.restricted_categories) | (all_cats - {selected_cat})
        if selected_cat != "All"
        else set(policy.restricted_categories)
    )
    display_policy = EligibilityPolicy(
        blocked_suppliers=set(policy.blocked_suppliers),
        restricted_categories=effective_restricted,
        out_of_stock_items=set(policy.out_of_stock_items),
        max_unit_price_usd=policy.max_unit_price_usd,
        allowed_suppliers_only=(
            set(policy.allowed_suppliers_only)
            if policy.allowed_suppliers_only is not None
            else None
        ),
    )

    if org_info:
        hero_title = f"Welcome back, {org_info['organization_type']} {org_info['organization_id']}"
        hero_sub = (
            f"Personalized restocks, contract-eligible supplies, and recommendations tailored to your "
            f"{org_info['size'].lower()} {org_info['region']} facility."
        )
    else:
        hero_title = "Welcome to GraphiteRx"
        hero_sub = "Curated starter essentials based on your facility profile and contracted catalog."

    st.markdown(
        f"""
        <div class="grx-hero">
            <h2>{hero_title}</h2>
            <p>{hero_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Section 1: Personalized Recommendations ("Recommended for your facility") ──
    resp = engine.recommend(
        model_key=st.session_state.active_model,
        organization_id=org_id,
        top_k=8,
        mode="dashboard",
        policy=display_policy,
        cold_start_profile=cs_profile,
        log_impression=True,
    )
    recs = resp["recommendations"]

    st.markdown("### Recommended for your facility")
    if not recs:
        st.info("No eligible products match the active category/supplier rules.")
    else:
        for row_start in range(0, len(recs), 4):
            cols = st.columns(4)
            for idx, item in enumerate(recs[row_start : row_start + 4]):
                _render_product_card(cols[idx], engine, item, key_prefix=f"rec_{row_start}_{idx}", show_reason=True)

    # ── Section 2: Buy it again (Repeat Procurement) ─────────────────────────────
    if org_id is not None:
        hist = engine.get_org_history(org_id, limit=120)
        past_purchases = hist[hist["event_type"] == "purchase"].drop_duplicates(subset=["item_id"])
        eligible_set = get_eligible_item_set(engine.bundle.products, display_policy)
        past_purchases = past_purchases[past_purchases["item_id"].isin(eligible_set)].head(4)

        if not past_purchases.empty:
            st.divider()
            st.markdown("### Buy it again")
            cols = st.columns(4)
            prod_lookup = engine.bundle.products.set_index("item_id").to_dict(orient="index")
            for idx, row in enumerate(past_purchases.itertuples(index=False)):
                p = prod_lookup[row.item_id]
                card_item = {
                    "item_id": row.item_id,
                    "item_name": p["item_name"],
                    "category": p["category"],
                    "supplier_id": p["supplier_id"],
                    "reference_price_usd": float(p["reference_price_usd"]),
                    "explanation": {"purch_all": 2, "source": "repeat_purchase"},
                }
                _render_product_card(cols[idx], engine, card_item, key_prefix=f"again_{idx}", show_reason=False)

        # ── Section 3: Inspired by your recent activity ──────────────────────────
        anchor_sku = st.session_state.last_viewed_anchor
        if not anchor_sku and not hist.empty:
            anchor_sku = str(hist.iloc[0]["item_id"])

        if anchor_sku:
            anchor_row = engine.bundle.products[engine.bundle.products["item_id"] == anchor_sku]
            if not anchor_row.empty:
                st.divider()
                ar = anchor_row.iloc[0]
                st.markdown(f"### Inspired by your recent interest in **{ar['item_name']}** (`{anchor_sku}`)")
                sim_resp = engine.recommend(
                    model_key="approach_a_hybrid",
                    organization_id=org_id,
                    top_k=4,
                    mode="product_anchor",
                    anchor_item_id=anchor_sku,
                    policy=display_policy,
                    log_impression=False,
                )
                if sim_resp["recommendations"]:
                    cols = st.columns(4)
                    for idx, item in enumerate(sim_resp["recommendations"]):
                        _render_product_card(
                            cols[idx],
                            engine,
                            item,
                            key_prefix=f"inspired_{idx}",
                            show_reason=False,
                        )


def _render_product_detail(engine: RecommenderEngine) -> None:
    sku = st.session_state.selected_sku
    if not sku:
        st.session_state.page = "home"
        st.rerun()
        return

    prods = engine.bundle.products
    match = prods[prods["item_id"] == sku]
    if match.empty:
        st.error(f"Product `{sku}` not found.")
        return

    row = match.iloc[0]
    price = float(row["reference_price_usd"])
    policy = engine.store.get_policy()
    eligible_set = get_eligible_item_set(prods, policy)
    is_eligible = sku in eligible_set

    if st.button("← Back to Storefront"):
        st.session_state.page = "home"
        st.rerun()

    left, right = st.columns([2, 1])
    with left:
        st.markdown(f"<span class='prod-cat'>{row['category']}</span>", unsafe_allow_html=True)
        st.markdown(f"## {row['item_name']}")
        st.markdown(
            f"**SKU:** `{sku}` &nbsp;|&nbsp; **Supplier:** `{row['supplier_id']}` &nbsp;|&nbsp; "
            f"**Tier:** `{row['price_tier'].title()}`"
        )
        st.markdown(f"### ${price:,.2f} <span style='font-size:0.9rem;color:#64748b;'>/ unit</span>", unsafe_allow_html=True)
        if is_eligible:
            st.success("✓ In Stock & Approved under your facility's supplier contract")
        else:
            st.error("⚠ Currently restricted or out of stock under your facility's procurement rules")

        st.markdown(
            "Standardized clinical/nonclinical supply item from the GraphiteRx contracted catalog. "
            "Exact specifications and supplier eligibility are validated prior to checkout."
        )

    with right:
        st.markdown("#### Order Options")
        qty = st.number_input("Order Quantity", min_value=1, max_value=200, value=5, step=1)
        st.markdown(f"**Line Total:** `${price * qty:,.2f}`")
        if st.button("🛒 Add to Cart", type="primary", use_container_width=True, disabled=not is_eligible):
            _add_to_cart(engine, sku, qty=int(qty), prod_price=price)
            st.rerun()
        if st.button("⚡ Buy Now (1-Click Order)", use_container_width=True, disabled=not is_eligible):
            _buy_now(engine, sku, qty=int(qty), prod_price=price)
            st.rerun()

    # Related Products ("Customers who viewed/bought this also bought")
    st.divider()
    anchor_resp = engine.recommend(
        model_key="approach_a_hybrid",
        organization_id=st.session_state.logged_in_org,
        top_k=4,
        mode="product_anchor",
        anchor_item_id=sku,
        policy=policy,
        cold_start_profile=st.session_state.cold_start_profile,
        log_impression=True,
    )
    st.markdown("### Related & frequently co-viewed supplies")
    if anchor_resp["recommendations"]:
        cols = st.columns(4)
        for idx, item in enumerate(anchor_resp["recommendations"]):
            _render_product_card(cols[idx], engine, item, key_prefix=f"pdp_rel_{idx}", show_reason=False)

    # Approved Alternatives (Strictly separate structured specification match)
    alts = anchor_resp["approved_alternatives"]
    if alts:
        st.divider()
        st.markdown("### Approved Contract Alternatives")
        st.caption("Matched strictly on exact Category and Price Tier — verified separately from similarity recommendations.")
        alt_cols = st.columns(min(4, len(alts)))
        for idx, alt in enumerate(alts[:4]):
            card_item = {
                "item_id": alt["item_id"],
                "item_name": alt["item_name"],
                "category": alt["category"],
                "supplier_id": alt["supplier_id"],
                "reference_price_usd": alt["reference_price_usd"],
                "explanation": {},
            }
            _render_product_card(alt_cols[idx], engine, card_item, key_prefix=f"pdp_alt_{idx}", show_reason=False)


def _render_search(engine: RecommenderEngine) -> None:
    q = st.session_state.search_query.strip().lower()
    st.markdown(f"### Search results for `\"{st.session_state.search_query}\"`")

    prods = engine.bundle.products.copy()
    policy = engine.store.get_policy()
    eligible_set = get_eligible_item_set(prods, policy)
    prods = prods[prods["item_id"].isin(eligible_set)]

    mask = (
        prods["item_id"].str.lower().str.contains(q, regex=False)
        | prods["item_name"].str.lower().str.contains(q, regex=False)
        | prods["category"].str.lower().str.contains(q, regex=False)
        | prods["supplier_id"].str.lower().str.contains(q, regex=False)
    )
    hits = prods[mask].head(16)

    if hits.empty:
        st.info("No matching eligible supplies found. Try searching for a category like `Packaging` or SKU like `I0100`.")
        return

    items = hits.to_dict(orient="records")
    for row_start in range(0, len(items), 4):
        cols = st.columns(4)
        for idx, row in enumerate(items[row_start : row_start + 4]):
            card_item = {
                "item_id": row["item_id"],
                "item_name": row["item_name"],
                "category": row["category"],
                "supplier_id": row["supplier_id"],
                "reference_price_usd": float(row["reference_price_usd"]),
                "explanation": {},
            }
            _render_product_card(
                cols[idx],
                engine,
                card_item,
                key_prefix=f"search_{row_start}_{idx}",
                show_reason=False,
                from_search=True,
            )


def _render_cart(engine: RecommenderEngine) -> None:
    st.markdown("### 🛒 Procurement Cart")
    cart = st.session_state.cart
    if not cart:
        st.info("Your procurement cart is empty.")
        if st.button("Browse Personalized Recommendations", type="primary"):
            st.session_state.page = "home"
            st.rerun()
        return

    prod_lookup = engine.bundle.products.set_index("item_id").to_dict(orient="index")
    subtotal = 0.0
    for sku, qty in list(cart.items()):
        p = prod_lookup[sku]
        line_total = float(p["reference_price_usd"]) * int(qty)
        subtotal += line_total

        c1, c2, c3, c4 = st.columns([3.5, 1.2, 1.2, 1])
        c1.markdown(f"**{p['item_name']}** (`{sku}`)  \n{p['category']} • Supplier {p['supplier_id']}")
        c2.markdown(f"${p['reference_price_usd']:.2f} × {qty}")
        c3.markdown(f"**${line_total:,.2f}**")
        if c4.button("Remove", key=f"rm_{sku}"):
            del st.session_state.cart[sku]
            st.rerun()
        st.divider()

    st.markdown(f"#### Order Subtotal: **${subtotal:,.2f}**")
    b1, b2 = st.columns([1.5, 3])
    if b1.button("✅ Place Procurement Order", type="primary", use_container_width=True):
        org_id = st.session_state.logged_in_org
        if not org_id:
            st.warning("New onboarding accounts cannot persist orders yet — sign in with an existing facility ID.")
        else:
            eligible_set = get_eligible_item_set(engine.bundle.products, engine.store.get_policy())
            ineligible = [s for s in cart if s not in eligible_set]
            if ineligible:
                st.error(f"Cannot place order: {', '.join(ineligible)} restricted/out of stock under current rules.")
            else:
                batch = [
                    {
                        "item_id": sku,
                        "event_type": "purchase",
                        "quantity": float(qty),
                        "unit_price_usd": float(prod_lookup[sku]["reference_price_usd"]),
                    }
                    for sku, qty in list(cart.items())
                ]
                engine.log_events_batch(organization_id=org_id, items=batch)
                last_sku = batch[-1]["item_id"]
                st.session_state.cart = {}
                st.session_state.last_viewed_anchor = last_sku
                st.session_state.page = "home"
                st.session_state.toast_msg = "Procurement order confirmed! Your homepage recommendations have updated."
                st.rerun()


def _render_orders(engine: RecommenderEngine) -> None:
    st.markdown("### 📦 Your Facility Orders & Recent Activity")
    org_id = st.session_state.logged_in_org
    if not org_id:
        st.info("No order history yet for this onboarding account.")
        return

    hist = engine.get_org_history(org_id, limit=30)
    orders = hist[hist["event_type"] == "purchase"].copy()
    if orders.empty:
        st.info("No orders found.")
        return

    orders["date"] = orders["date"].dt.strftime("%Y-%m-%d")
    disp = orders[["date", "item_id", "item_name", "category", "supplier_id", "quantity", "reference_price_usd"]].rename(
        columns={
            "date": "Order Date",
            "item_id": "SKU",
            "item_name": "Product",
            "category": "Category",
            "supplier_id": "Supplier",
            "quantity": "Qty",
            "reference_price_usd": "Unit Price ($)",
        }
    )
    st.dataframe(disp, use_container_width=True, hide_index=True)


def main() -> None:
    if not (ARTIFACTS_DIR / "models.pkl").exists():
        st.error("Model artifacts missing. Run `python3 -m src.train_all` first.")
        st.stop()

    _init_session_state()
    engine = get_engine()
    engine.refresh_live_state()

    if st.session_state.toast_msg:
        st.toast(st.session_state.toast_msg)
        st.session_state.toast_msg = None

    is_authenticated = (
        st.session_state.logged_in_org is not None or st.session_state.cold_start_profile is not None
    )

    if not is_authenticated:
        _render_login_screen(engine)
        return

    org_info = None
    if st.session_state.logged_in_org:
        all_orgs_df = engine.get_all_organizations_df()
        org_row = all_orgs_df[
            all_orgs_df["organization_id"] == st.session_state.logged_in_org
        ].iloc[0]
        org_info = org_row.to_dict()

    _render_header(engine, org_info)

    page = st.session_state.page
    if page == "product":
        _render_product_detail(engine)
    elif page == "search":
        _render_search(engine)
    elif page == "cart":
        _render_cart(engine)
    elif page == "orders":
        _render_orders(engine)
    else:
        _render_home(engine, org_info)


if __name__ == "__main__":
    main()
