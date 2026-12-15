const state = {
  org: null,
  activeModel: localStorage.getItem("grx_active_model") || "approach_a_lgbm",
  category: "All",
  searchQuery: "",
  view: "home", // home | product | search | orders
  selectedSku: null,
  anchorItemId: null,
  cart: {}, // item_id -> { item, qty }
  metadata: { categories: [], suppliers: [], models: {}, next_suggested_org_id: "O0501" },
  policy: {
    blocked_suppliers: [],
    restricted_categories: [],
    out_of_stock_items: [],
    max_unit_price_usd: null,
    allowed_suppliers_only: null,
  },
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function money(val) {
  return `$${Number(val || 0).toFixed(2)}`;
}

// ── Init & Metadata ────────────────────────────────────────────────────────
async function bootstrap() {
  state.metadata = await api("/metadata");
  state.policy = await api("/rules");

  // Populate register categories
  const catBox = $("reg-categories");
  catBox.innerHTML = state.metadata.categories
    .map(
      (cat) => `
      <label class="cat-check-item">
        <input type="checkbox" name="reg-cat" value="${cat}" />
        <span>${cat}</span>
      </label>
    `
    )
    .join("");
  $("reg-org-id").value = state.metadata.next_suggested_org_id || "O0501";

  // Populate settings model select
  const sel = $("model-select");
  sel.innerHTML = Object.entries(state.metadata.models)
    .map(([k, label]) => `<option value="${k}" ${k === state.activeModel ? "selected" : ""}>${label}</option>`)
    .join("");

  // Populate blocked suppliers
  renderSupplierCheckboxes();

  // Check URL/localStorage saved facility session
  const savedOrg = localStorage.getItem("grx_org_id");
  if (savedOrg) {
    try {
      const res = await api("/auth/login", {
        method: "POST",
        body: JSON.stringify({ user_or_org_id: savedOrg }),
      });
      enterMarketplace(res.organization);
      return;
    } catch {
      localStorage.removeItem("grx_org_id");
    }
  }
  showAuthView();
}

function renderSupplierCheckboxes() {
  const blocked = new Set(state.policy.blocked_suppliers || []);
  $("blocked-suppliers-box").innerHTML = state.metadata.suppliers
    .map(
      (sup) => `
      <label class="sup-check">
        <input type="checkbox" name="blk-sup" value="${sup}" ${blocked.has(sup) ? "checked" : ""} />
        <span>${sup}</span>
      </label>
    `
    )
    .join("");
}

function showAuthView() {
  $("auth-view").classList.remove("hidden");
  $("app-view").classList.add("hidden");
}

function enterMarketplace(org) {
  state.org = org;
  state.view = "home";
  state.category = "All";
  state.searchQuery = "";
  state.anchorItemId = null;
  state.cart = {};
  localStorage.setItem("grx_org_id", org.organization_id);

  $("auth-view").classList.add("hidden");
  $("app-view").classList.remove("hidden");
  $("deliver-org").textContent = `${org.organization_id} (${org.organization_type} • ${org.region})`;
  renderCategoryPills();
  updateCartBadge();
  loadHome();
}

function renderCategoryPills() {
  const cats = ["All", ...state.metadata.categories];
  $("category-pills").innerHTML = cats
    .map((cat) => {
      const label =
        cat === "All"
          ? "All Supplies"
          : cat.replace(" supplies", "").replace(" accessories", "");
      return `<button type="button" class="cat-pill ${state.category === cat ? "active" : ""}" data-cat="${cat}">${label}</button>`;
    })
    .join("");

  document.querySelectorAll(".cat-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.category = btn.dataset.cat;
      renderCategoryPills();
      if (state.view === "search") {
        loadSearch();
      } else {
        loadHome();
      }
    });
  });
}

// ── Product Card Renderer ──────────────────────────────────────────────────
function productCardHTML(item, { showReason = true, fromSearch = false } = {}) {
  const reasonHtml =
    showReason && item.reason_label
      ? `<div class="reason-chip">✨ ${item.reason_label}</div>`
      : "";
  return `
    <div class="product-card" data-sku="${item.item_id}">
      <div>
        <div class="card-cat-row">
          <span class="cat-tag">${item.category}</span>
          <span class="sku-tag">${item.item_id}</span>
        </div>
        <div class="card-title" data-action="view" data-sku="${item.item_id}" data-search="${fromSearch}">${item.item_name}</div>
        <div class="card-supplier">Supplier ${item.supplier_id} • ${item.price_tier || "standard"} tier</div>
      </div>
      <div>
        <div class="card-price-row">
          <span class="card-price">${money(item.reference_price_usd)}</span>
          <span class="eligible-tag">✓ Contract Eligible</span>
        </div>
        ${reasonHtml}
        <div class="card-actions">
          <button type="button" class="btn btn-secondary btn-sm" data-action="view" data-sku="${item.item_id}" data-search="${fromSearch}">View</button>
          <button type="button" class="btn btn-primary btn-sm" data-action="add" data-sku="${item.item_id}">Add to Cart</button>
        </div>
      </div>
    </div>
  `;
}

function bindCardEvents(container, itemsMap) {
  container.querySelectorAll("[data-action='view']").forEach((el) => {
    el.addEventListener("click", async () => {
      const sku = el.dataset.sku;
      const fromSearch = el.dataset.search === "true";
      await openProductDetail(sku, fromSearch);
    });
  });
  container.querySelectorAll("[data-action='add']").forEach((el) => {
    el.addEventListener("click", async () => {
      const sku = el.dataset.sku;
      const item = itemsMap[sku];
      if (item) await addToCart(item, 1);
    });
  });
}

// ── Home View ──────────────────────────────────────────────────────────────
async function loadHome() {
  state.view = "home";
  const main = $("main-content");
  main.innerHTML = `<div class="muted" style="padding:30px 0;">Loading personalized storefront for ${state.org.organization_id}...</div>`;

  const params = new URLSearchParams({
    model_key: state.activeModel,
    category: state.category,
  });
  if (state.anchorItemId) params.set("anchor_item_id", state.anchorItemId);

  const data = await api(`/storefront/${encodeURIComponent(state.org.organization_id)}?${params}`);
  $("eligible-counter").textContent = `${data.eligible_catalogue_count}/${data.total_catalogue_count} Contract Eligible`;

  const itemsMap = {};
  [...data.recommended_for_you, ...data.buy_again, ...data.inspired_items].forEach((i) => {
    itemsMap[i.item_id] = i;
  });

  const subtitle = data.is_cold_start
    ? `Starter selection tailored for ${state.org.organization_type} • ${state.org.region}. Search, view, or add items to personalize immediately.`
    : `Personalized restocks & contract-verified recommendations for your ${state.org.size.toLowerCase()} ${state.org.region} ${state.org.organization_type.toLowerCase()}.`;

  let html = `
    <section class="hero-banner">
      <div>
        <h1>Welcome back, ${state.org.organization_type} ${state.org.organization_id}</h1>
        <p>${subtitle}</p>
      </div>
      <div class="hero-stats">
        <div class="hero-stat">
          <strong>${data.eligible_catalogue_count}</strong>
          <span>Eligible SKUs</span>
        </div>
        <div class="hero-stat">
          <strong>${state.org.authorized_user_id || "U_" + state.org.organization_id}</strong>
          <span>Account ID</span>
        </div>
      </div>
    </section>

    <div class="section-header">
      <h2>Recommended for your facility</h2>
      <span class="section-sub">Ranked for your procurement history &amp; contract rules</span>
    </div>
    ${
      data.recommended_for_you.length
        ? `<div class="product-grid" id="grid-recommended">${data.recommended_for_you.map((i) => productCardHTML(i, { showReason: true })).join("")}</div>`
        : `<div class="pdp-panel"><p class="muted" style="margin:0;">No eligible products match the current category and procurement contract rules (${data.eligible_catalogue_count} eligible SKUs). Adjust category filters or contract settings (⚙) to view supplies.</p></div>`
    }
  `;

  if (data.buy_again.length > 0) {
    html += `
      <div class="section-header">
        <h2>Buy it again</h2>
        <span class="section-sub">Fast reorder from previous facility purchases</span>
      </div>
      <div class="product-grid" id="grid-buyagain">
        ${data.buy_again.map((i) => productCardHTML(i, { showReason: false })).join("")}
      </div>
    `;
  }

  if (data.inspired_anchor && data.inspired_items.length > 0) {
    html += `
      <div class="section-header">
        <h2>Inspired by your recent activity on ${data.inspired_anchor.item_name} (${data.inspired_anchor.item_id})</h2>
        <span class="section-sub">Similar contract-eligible supplies</span>
      </div>
      <div class="product-grid" id="grid-inspired">
        ${data.inspired_items.map((i) => productCardHTML(i, { showReason: false })).join("")}
      </div>
    `;
  }

  main.innerHTML = html;
  bindCardEvents(main, itemsMap);
}

// ── Search View ────────────────────────────────────────────────────────────
async function loadSearch() {
  state.view = "search";
  const main = $("main-content");
  const params = new URLSearchParams({
    q: state.searchQuery,
    category: state.category,
    limit: "24",
  });
  const data = await api(`/catalog?${params}`);
  const itemsMap = {};
  data.items.forEach((i) => (itemsMap[i.item_id] = i));

  main.innerHTML = `
    <div class="section-header">
      <h2>Search results ${state.searchQuery ? `for "${state.searchQuery}"` : ""}</h2>
      <span class="section-sub">${data.total_matches} eligible supplies matched</span>
    </div>
    ${
      data.items.length
        ? `<div class="product-grid">${data.items.map((i) => productCardHTML(i, { showReason: false, fromSearch: true })).join("")}</div>`
        : `<div class="pdp-panel"><p class="muted">No eligible supplies matched your query. Try searching <code>Packaging</code>, <code>Cleaning</code>, or an SKU like <code>I0500</code>.</p></div>`
    }
  `;
  bindCardEvents(main, itemsMap);
}

// ── Product Detail View ────────────────────────────────────────────────────
async function openProductDetail(itemId, fromSearch = false) {
  state.view = "product";
  state.selectedSku = itemId;
  state.anchorItemId = itemId;

  // Log real-time interaction event immediately
  await api("/events", {
    method: "POST",
    body: JSON.stringify({
      organization_id: state.org.organization_id,
      item_id: itemId,
      event_type: fromSearch ? "search_result_click" : "view",
      quantity: 1,
    }),
  });

  const data = await api(
    `/product/${encodeURIComponent(itemId)}?organization_id=${encodeURIComponent(state.org.organization_id)}`
  );
  const p = data.product;
  const itemsMap = { [p.item_id]: p };
  data.related_products.forEach((r) => (itemsMap[r.item_id] = r));
  data.approved_alternatives.forEach((a) => (itemsMap[a.item_id] = a));

  const main = $("main-content");
  main.innerHTML = `
    <button id="back-home-btn" class="btn btn-secondary btn-sm" type="button">← Back to Storefront</button>

    <div class="pdp-layout">
      <div class="pdp-panel">
        <span class="cat-tag">${p.category}</span>
        <h1 style="margin:12px 0 8px; font-size:1.55rem;">${p.item_name}</h1>
        <p class="muted">Verified GraphiteRx contract supply item. Eligibility and supplier compliance validated in real time for <strong>${state.org.organization_id}</strong>.</p>

        <div class="pdp-spec-grid">
          <div class="spec-box"><span>Catalog SKU</span><strong>${p.item_id}</strong></div>
          <div class="spec-box"><span>Authorized Supplier</span><strong>${p.supplier_id}</strong></div>
          <div class="spec-box"><span>Category</span><strong>${p.category}</strong></div>
          <div class="spec-box"><span>Specification Tier</span><strong>${p.price_tier}</strong></div>
        </div>
      </div>

      <div class="pdp-panel">
        <div class="muted" style="margin-bottom:2px;">Contract Unit Price</div>
        <div class="buy-box-price">${money(p.reference_price_usd)}</div>
        <div style="margin-bottom:16px;">
          ${
            p.is_eligible
              ? `<span class="eligible-tag">✓ In Stock &amp; Approved for ${state.org.organization_id}</span>`
              : `<span style="color:var(--danger);font-weight:700;font-size:0.85rem;">⚠ Restricted under active contract policy</span>`
          }
        </div>
        <label class="field-label" for="pdp-qty">Order Quantity</label>
        <input id="pdp-qty" class="input" type="number" min="1" max="500" value="5" style="margin-bottom:14px;" />
        <button id="pdp-add-cart" class="btn btn-primary btn-block" type="button" style="margin-bottom:10px;" ${!p.is_eligible ? "disabled" : ""}>
          Add to Cart
        </button>
        <button id="pdp-buy-now" class="btn btn-amber btn-block" type="button" ${!p.is_eligible ? "disabled" : ""}>
          1-Click Place Order
        </button>
      </div>
    </div>

    <div class="section-header">
      <h2>Related &amp; frequently co-viewed supplies</h2>
      <span class="section-sub">Similar contract-eligible supplies based on interactions &amp; specifications</span>
    </div>
    <div class="product-grid">
      ${data.related_products.map((i) => productCardHTML(i, { showReason: false })).join("")}
    </div>

    ${
      data.approved_alternatives.length
        ? `
      <div class="section-header">
        <h2>Approved Contract Alternatives</h2>
        <span class="section-sub">Exact Category &amp; Price Tier match (strictly separated from similarity)</span>
      </div>
      <div class="product-grid">
        ${data.approved_alternatives.map((i) => productCardHTML(i, { showReason: false })).join("")}
      </div>
    `
        : ""
    }
  `;

  $("back-home-btn").addEventListener("click", () => loadHome());
  $("pdp-add-cart").addEventListener("click", async () => {
    const qty = Math.max(1, Number($("pdp-qty").value || 1));
    await addToCart(p, qty);
  });
  $("pdp-buy-now").addEventListener("click", async () => {
    const qty = Math.max(1, Number($("pdp-qty").value || 1));
    await api("/checkout", {
      method: "POST",
      body: JSON.stringify({
        organization_id: state.org.organization_id,
        items: [{ item_id: p.item_id, quantity: qty }],
      }),
    });
    showToast(`Order placed for ${p.item_id} (×${qty})! Storefront updated.`);
    loadHome();
  });
  bindCardEvents(main, itemsMap);
}

// ── Orders View ────────────────────────────────────────────────────────────
async function loadOrders() {
  state.view = "orders";
  const data = await api(`/orders/${encodeURIComponent(state.org.organization_id)}`);
  const main = $("main-content");

  if (!data.orders.length) {
    main.innerHTML = `
      <div class="section-header"><h2>Your Facility Orders (${state.org.organization_id})</h2></div>
      <div class="pdp-panel"><p class="muted">No orders placed yet for this facility.</p></div>
    `;
    return;
  }

  main.innerHTML = `
    <div class="section-header">
      <h2>Your Facility Orders (${state.org.organization_id})</h2>
      <span class="section-sub">Recent contracted procurement history</span>
    </div>
    <div class="table-card">
      <table>
        <thead>
          <tr>
            <th>Date</th>
            <th>SKU</th>
            <th>Product</th>
            <th>Category</th>
            <th>Supplier</th>
            <th>Qty</th>
            <th>Unit Price</th>
          </tr>
        </thead>
        <tbody>
          ${data.orders
            .map(
              (o) => `
            <tr>
              <td>${o.date}</td>
              <td><code>${o.item_id}</code></td>
              <td><strong>${o.item_name}</strong></td>
              <td>${o.category}</td>
              <td>${o.supplier_id}</td>
              <td>${o.quantity || 1}</td>
              <td><strong>${money(o.reference_price_usd)}</strong></td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

// ── Cart Logic ─────────────────────────────────────────────────────────────
function updateCartBadge() {
  const totalQty = Object.values(state.cart).reduce((acc, entry) => acc + entry.qty, 0);
  $("cart-badge").textContent = String(totalQty);
}

async function addToCart(item, qty = 1) {
  const existing = state.cart[item.item_id];
  state.cart[item.item_id] = { item, qty: (existing ? existing.qty : 0) + qty };
  state.anchorItemId = item.item_id;
  updateCartBadge();

  await api("/events", {
    method: "POST",
    body: JSON.stringify({
      organization_id: state.org.organization_id,
      item_id: item.item_id,
      event_type: "cart_add",
      quantity: qty,
    }),
  });
  showToast(`Added ${item.item_id} (×${qty}) to cart`);
}

function openCartDrawer() {
  renderCartDrawer();
  $("cart-backdrop").classList.remove("hidden");
  $("cart-drawer").classList.remove("hidden");
}

function closeCartDrawer() {
  $("cart-backdrop").classList.add("hidden");
  $("cart-drawer").classList.add("hidden");
}

function renderCartDrawer() {
  const entries = Object.values(state.cart);
  const body = $("cart-items");
  if (!entries.length) {
    body.innerHTML = `<p class="muted">Your procurement cart is empty.</p>`;
    $("cart-subtotal").textContent = "$0.00";
    $("place-order-btn").disabled = true;
    return;
  }

  $("place-order-btn").disabled = false;
  let subtotal = 0;
  body.innerHTML = entries
    .map(({ item, qty }) => {
      const line = Number(item.reference_price_usd) * qty;
      subtotal += line;
      return `
        <div class="cart-item">
          <div class="cart-item-top">
            <div>
              <strong>${item.item_name}</strong>
              <div class="muted" style="margin:2px 0 0;">${item.item_id} • ${item.supplier_id}</div>
            </div>
            <strong>${money(line)}</strong>
          </div>
          <div class="cart-item-controls">
            <div class="qty-stepper">
              <button type="button" class="qty-btn" data-cart-dec="${item.item_id}">-</button>
              <span>${qty}</span>
              <button type="button" class="qty-btn" data-cart-inc="${item.item_id}">+</button>
            </div>
            <button type="button" class="btn btn-ghost btn-sm" data-cart-rm="${item.item_id}">Remove</button>
          </div>
        </div>
      `;
    })
    .join("");
  $("cart-subtotal").textContent = money(subtotal);

  body.querySelectorAll("[data-cart-inc]").forEach((b) =>
    b.addEventListener("click", () => {
      state.cart[b.dataset.cartInc].qty += 1;
      updateCartBadge();
      renderCartDrawer();
    })
  );
  body.querySelectorAll("[data-cart-dec]").forEach((b) =>
    b.addEventListener("click", () => {
      const sku = b.dataset.cartDec;
      if (state.cart[sku].qty > 1) state.cart[sku].qty -= 1;
      else delete state.cart[sku];
      updateCartBadge();
      renderCartDrawer();
    })
  );
  body.querySelectorAll("[data-cart-rm]").forEach((b) =>
    b.addEventListener("click", () => {
      delete state.cart[b.dataset.cartRm];
      updateCartBadge();
      renderCartDrawer();
    })
  );
}

// ── Event Listeners ────────────────────────────────────────────────────────
$("tab-signin").addEventListener("click", () => {
  $("tab-signin").classList.add("active");
  $("tab-register").classList.remove("active");
  $("signin-form").classList.remove("hidden");
  $("register-form").classList.add("hidden");
});

$("tab-register").addEventListener("click", () => {
  $("tab-register").classList.add("active");
  $("tab-signin").classList.remove("active");
  $("register-form").classList.remove("hidden");
  $("signin-form").classList.add("hidden");
});

document.querySelectorAll("[data-quick-id]").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("login-id-input").value = btn.dataset.quickId;
  });
});

$("signin-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("signin-error").classList.add("hidden");
  try {
    const res = await api("/auth/login", {
      method: "POST",
      body: JSON.stringify({ user_or_org_id: $("login-id-input").value }),
    });
    enterMarketplace(res.organization);
  } catch (err) {
    $("signin-error").textContent = err.message;
    $("signin-error").classList.remove("hidden");
  }
});

$("register-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("register-error").classList.add("hidden");
  const cats = Array.from(document.querySelectorAll("input[name='reg-cat']:checked")).map((c) => c.value);
  try {
    const res = await api("/auth/register", {
      method: "POST",
      body: JSON.stringify({
        organization_id: $("reg-org-id").value,
        organization_type: $("reg-type").value,
        region: $("reg-region").value,
        size: $("reg-size").value,
        preferred_categories: cats,
      }),
    });
    enterMarketplace(res.organization);
    showToast(`Facility ${res.organization.organization_id} created! Sign back in anytime with ${res.organization.authorized_user_id}.`);
  } catch (err) {
    $("register-error").textContent = err.message;
    $("register-error").classList.remove("hidden");
  }
});

$("nav-logo").addEventListener("click", () => {
  state.searchQuery = "";
  $("search-input").value = "";
  state.category = "All";
  renderCategoryPills();
  loadHome();
});

$("search-form").addEventListener("submit", (e) => {
  e.preventDefault();
  state.searchQuery = $("search-input").value.trim();
  if (!state.searchQuery) loadHome();
  else loadSearch();
});

$("nav-orders").addEventListener("click", () => loadOrders());
$("nav-cart").addEventListener("click", () => openCartDrawer());
$("close-cart").addEventListener("click", () => closeCartDrawer());
$("cart-backdrop").addEventListener("click", () => closeCartDrawer());

$("place-order-btn").addEventListener("click", async () => {
  const entries = Object.values(state.cart);
  if (!entries.length) return;
  await api("/checkout", {
    method: "POST",
    body: JSON.stringify({
      organization_id: state.org.organization_id,
      items: entries.map(({ item, qty }) => ({ item_id: item.item_id, quantity: qty })),
    }),
  });
  state.anchorItemId = entries[entries.length - 1].item.item_id;
  state.cart = {};
  updateCartBadge();
  closeCartDrawer();
  showToast("Procurement order placed! Personalized recommendations refreshed.");
  loadHome();
});

$("nav-signout").addEventListener("click", async () => {
  localStorage.removeItem("grx_org_id");
  state.org = null;
  state.cart = {};
  try {
    state.metadata = await api("/metadata");
    $("reg-org-id").value = state.metadata.next_suggested_org_id || "O0501";
  } catch {
    // ignore refresh failure
  }
  showAuthView();
});

$("nav-settings").addEventListener("click", async () => {
  try {
    state.policy = await api("/rules");
  } catch {
    // keep current state.policy
  }
  renderSupplierCheckboxes();
  $("settings-modal").classList.remove("hidden");
});
$("close-settings").addEventListener("click", () => $("settings-modal").classList.add("hidden"));

$("reset-policy-btn").addEventListener("click", async () => {
  const emptyPolicy = {
    blocked_suppliers: [],
    restricted_categories: [],
    out_of_stock_items: [],
    max_unit_price_usd: null,
    allowed_suppliers_only: null,
  };
  await api("/rules", { method: "PUT", body: JSON.stringify(emptyPolicy) });
  state.policy = emptyPolicy;
  renderSupplierCheckboxes();
  $("settings-modal").classList.add("hidden");
  showToast("Contract rules reset.");
  loadHome();
});

$("save-settings-btn").addEventListener("click", async () => {
  state.activeModel = $("model-select").value;
  localStorage.setItem("grx_active_model", state.activeModel);
  const blocked = Array.from(document.querySelectorAll("input[name='blk-sup']:checked")).map((c) => c.value);
  const updatedPolicy = {
    ...state.policy,
    blocked_suppliers: blocked,
  };
  await api("/rules", {
    method: "PUT",
    body: JSON.stringify(updatedPolicy),
  });
  state.policy = updatedPolicy;
  $("settings-modal").classList.add("hidden");
  showToast("Updated engine & contract rules.");
  loadHome();
});

bootstrap().catch((err) => {
  console.error(err);
  showToast("Failed to connect to GraphiteRx API");
});
