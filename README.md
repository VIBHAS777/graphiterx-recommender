# GraphiteRx — Three-Generation Recommendation System

**Live Deployment:** https://graphiterx-web-production.up.railway.app

Prototype implementation and marketplace web UI for the GraphiteRx Technical Design Playbook (Approaches A, B, and C), excluding Section 7 (computational optimization/compression) as requested.

## Architecture Implemented

- **Data Contract & Preprocessing (`src/data_contract.py`, `src/features.py`)**:
  - Cleans and deduplicates `graphiterx_master_dataset.csv` (300,000 events, 500 organizations, 1,000 SKUs, 2020–2026).
  - Enforces strict chronological splits (`Train: 2020–2024`, `Validation: 2025`, `Test: 2026`) with zero future leakage.
  - Builds time-decayed weighted sparse `organization × SKU` interaction matrices (`view=1`, `search_result_click=2`, `cart_add=3`, `purchase=5`), 30d/90d/all-time purchase frequencies, recency, category/supplier affinities, and item popularity.
- **Business & Safety Rules (`src/rules.py`)**:
  - Server-enforced contractual supplier restrictions, category restrictions, out-of-stock SKU filtering, and optional unit price caps (0 eligibility violations).
  - Keeps **Related Items** (similarity) strictly separate from **Approved Alternatives** (exact structured `category` and `price_tier` matching).
- **Three Recommendation Generations (`src/models/`)**:
  - **Baseline**: Eligible Popularity + organization-type cold-start fallback (`popularity.py`).
  - **Approach A1 — Traditional Hybrid** (`approach_a_hybrid.py`): Item-to-item collaborative filtering (with min co-occurrence support) + content-based filtering (one-hot category/supplier + scaled price + TF-IDF) + recency affinity (`0.5*CF + 0.3*Content + 0.2*Recency`).
  - **Approach A2 — LightGBM LambdaMART Ranker** (`approach_a_lgbm.py`): Multi-source candidate retrieval + chronological `LGBMRanker` (`purchase=3`, `cart_add=2`, `click/view=1`, non-engaged=0).
  - **Approach B1 — LightGCN** (`approach_b_graph.py`): PyTorch 3-layer bipartite graph neural network trained with BPR loss and L2 regularization.
  - **Approach B2 — Two-Tower Retrieval** (`approach_b_graph.py`): Dual neural encoders over organization metadata/affinities and product attributes.
  - **Approach C — OneRec Generative Recommender** (`approach_c_gen.py`): 3-level Residual K-Means + collision-resolved 4-token Semantic Product IDs with a Prefix Trie and an encoder-decoder Transformer decoded via constrained beam search.
- **Serving Pipeline, Persistence & API (`src/pipeline.py`, `src/storage.py`, `api/main.py`)**:
  - FastAPI REST endpoints (`/auth/login`, `/auth/register`, `/storefront/{id}`, `/product/{id}`, `/catalog`, `/checkout`, `/orders/{id}`, `/recommend`, `/events`, `/feedback`, `/rules`, `/impressions`, `/benchmark`, `/health`) backed by SQLite (`data/runtime.db`) for live interaction logging and continuous personalization.
- **GraphiteRx Marketplace Web UI (`frontend/`, `ui/app.py`)**:
  - Bespoke GraphiteRx procurement marketplace UI (`frontend/index.html`, `frontend/styles.css`, `frontend/app.js`) served directly at `/` by FastAPI, supporting existing and newly registered facility sign-in, personalized homepage recommendations, live search, product detail pages (with separate approved alternatives), cart/checkout, order history, and real-time personalization.

## Running Locally

1. **Train & Benchmark All Models** (creates `artifacts/models.pkl` and `artifacts/benchmark_results.json`):
   ```bash
   python3 -m src.train_all
   ```
2. **Launch GraphiteRx Marketplace UI & FastAPI Backend** (`http://localhost:8000`, API docs at `http://localhost:8000/docs`):
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```
3. **Run Automated Tests**:
   ```bash
   python3 -m pytest -v
   ```
