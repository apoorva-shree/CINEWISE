# CINEWISE — Hybrid Movie Recommendation Platform

An end-to-end, production-oriented movie recommendation platform powered by **MovieLens 32M**, combining **Item-Based Collaborative Filtering**, **confidence-gated TF-IDF Content Filtering**, and **Bayesian Popularity Baselines** behind a **FastAPI + PostgreSQL + SQLAlchemy + Streamlit** stack.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline ML Pipeline (MovieLens 32M)"]
        Raw["Raw CSVs<br/>(32M ratings, 2M tags, 87.5K movies)"] --> Prep["build_dataset.py<br/>Per-user chronological split<br/>+ tag leakage removal"]
        Prep --> Feat["TF-IDF Content Matrix<br/>(genres + tags + titles)"]
        Prep --> CSR["Sparse CSR Matrices<br/>(train / val / test)"]
        Feat --> Train["train_models.py &<br/>evaluate_hybrid.py"]
        CSR --> Train
        Train --> Artifacts["Compact Artifacts (~19 MB)<br/>item_cf.npz · content_neighbors.npz<br/>popularity_*.joblib · hybrid_config.json"]
    end

    subgraph Online["Online Serving Stack"]
        UI["Streamlit Frontend<br/>(5 Dark-Cinematic Pages)"] -->|REST + JWT| API["FastAPI Backend<br/>(/api/v1)"]
        API --> DB[("PostgreSQL<br/>users · movies · ratings<br/>watchlist · interactions")]
        API --> Engine["HybridRecommender<br/>(Live preference updates,<br/>no retraining per rating)"]
        Artifacts --> Engine
    end
```

### Core Engineering Design
- **Offline vs. Online Data Separation:** The 32M historical ratings live strictly in compact offline Parquet/CSR files (`data/processed/`). PostgreSQL stores application **users**, the **87,585-movie catalog**, live **ratings**, **watchlists**, and **interactions**.
- **Memory-Bounded Sparse Math:** Avoids dense user–item (~68 GB) and item–item (~31 GB) matrices. Uses chunked matrix multiplication and stores only top-50 neighbors (`models/` totals **19.16 MB** on disk).
- **Immediate Feedback Without Retraining:** New ratings, likes, and dislikes persist to PostgreSQL and immediately update the user's live hybrid scoring vector and dislike suppression. Full offline retraining is an explicit script (`scripts/retrain.py`).
- **Grounded Explanations & Cold-Start Routing:** Every recommendation reports which strategy fired (`personalized_hybrid`, `warm_start_hybrid`, `cold_start_genre`, `cold_start_popularity`, `content_cold_item`) and factual evidence (seed movie, shared genres/tags, or vote statistics).

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| ML & Data | Python 3.12, NumPy, Pandas, SciPy (CSR), Scikit-learn (TF-IDF), PyArrow, Joblib |
| Backend | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| Database & Auth | PostgreSQL 16, SQLAlchemy 2.0, `psycopg3`, Argon2id (`pwdlib`), JWT (`pyjwt`) |
| Frontend | Streamlit, Plotly, Requests (optional TMDB poster lookup with fallback) |
| Testing & Infra | Pytest, FastAPI `TestClient`, Docker, Docker Compose |

---

## Dataset & Attribution

Uses the **MovieLens 32M** dataset (GroupLens Research, generated Oct 13, 2023):
- `32,000,204` ratings across `200,948` users and `84,432` rated movies (`0.1886%` density / `99.8114%` sparsity)
- `87,585` total catalog movies (`3,153` tagged-only cold-start items with 0 ratings)
- `2,000,072` tag applications (`51.53%` singletons; filtered with `min_df=5` and val/test `(user, movie)` leakage removal)

> **Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

Raw dataset files are excluded from Git and Docker images.

---

## Evaluation Methodology & Actual Results

- **Split:** Deterministic **per-user chronological split** (`80% train / 10% val / 10% test`), enforcing `max(train_ts) ≤ min(val_ts) ≤ min(test_ts)` per user with zero pair overlap.
- **Leakage prevention:** Popularity stats, Item-CF similarities, and TF-IDF tags (with `371,035` held-out `(user, movie)` tag entries removed) fit strictly on **train**.
- **Protocol:** **Full-catalog ranking** across all **87,585** movies (no sampled-negative shortcut). Hyperparameters tuned strictly on validation; final test metrics measured **once** with `train ∪ val` masked (`5,000` fixed-seed users, relevance `rating >= 4.0`).

### Held-Out Test Results (`K=10`)

| Model | P@10 | R@10 | NDCG@10 | Coverage (Unique) | Diversity@10 | ms/user |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity (Bayesian WR, `m=1000`) | 0.0211 | 0.0345 | 0.0335 | 0.0009 (76) | 0.8244 | 1.00 |
| Popularity (Most Rated) | 0.0301 | 0.0495 | 0.0477 | 0.0017 (150) | 0.7972 | 1.05 |
| Content TF-IDF (Raw) | 0.0000 | 0.0000 | 0.0000 | 0.0446 (3,910) | 0.1457 | 5.21 |
| Content TF-IDF (Conf-Gated, `m=500`) | 0.0199 | 0.0345 | 0.0332 | 0.0112 (982) | 0.5715 | 5.51 |
| Item-Based CF (Shrunk Cosine) | 0.0494 | 0.0837 | 0.0795 | 0.0101 (882) | 0.8136 | 1.28 |
| **Hybrid (`0.85 CF + 0.15 Conf-Content`)** | **0.0510** | **0.0873** | **0.0818** | **0.0104 (908)** | **0.8026** | **7.23** |

See [reports/eda_report.md](reports/eda_report.md) and [reports/model_comparison.md](reports/model_comparison.md) for plots, cold-start simulations, and the L2-norm content diagnostic.

---

## REST API Overview (`/api/v1`)

Interactive OpenAPI docs available at `http://localhost:8000/docs`.

- **System:** `GET /health`
- **Auth:** `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`, `PUT /api/v1/auth/preferences`
- **Movies:** `GET /api/v1/movies` (search/genre/year/votes/sort/pagination), `GET /api/v1/movies/genres`, `GET /api/v1/movies/{movie_id}`, `GET /api/v1/movies/{movie_id}/similar`
- **Recommendations:** `GET /api/v1/recommendations/popular`, `GET /api/v1/recommendations/personalized`, `POST /api/v1/recommendations/feedback`
- **Interactions:** `POST/GET/DELETE /api/v1/ratings`, `POST/GET/DELETE /api/v1/watchlist`, `GET /api/v1/history`
- **Analytics:** `GET /api/v1/analytics/me`, `GET /api/v1/analytics/model-metrics`

---

## Running Locally (Without Docker)

```bash
# 1. Create Python 3.12 environment & install dependencies
uv venv .venv --python 3.12
uv pip install -r requirements.txt --python .venv/Scripts/python.exe

# 2. Configure environment
cp .env.example .env

# 3. (Optional if artifacts already exist) Run ML pipeline
.venv/Scripts/python.exe scripts/run_eda.py
.venv/Scripts/python.exe scripts/build_dataset.py
.venv/Scripts/python.exe scripts/train_models.py
.venv/Scripts/python.exe scripts/evaluate_hybrid.py

# 4. Run tests
.venv/Scripts/pytest.exe -v

# 5. Seed DB (SQLite example for quick local run, or set DATABASE_URL to PostgreSQL)
# Windows PowerShell:
$env:DATABASE_URL="sqlite:///./data/cinewise_dev.db"
.venv/Scripts/python.exe scripts/seed_db.py

# 6. Start backend & frontend (two terminals)
.venv/Scripts/uvicorn.exe app.backend.main:app --reload --port 8000
.venv/Scripts/streamlit.exe run app/frontend/Home.py --server.port 8501
```

## Running With Docker Compose

Requires prebuilt `models/` and `data/processed/movies.parquet` + `data/processed/content/` (already generated by step 3 above).

```bash
cp .env.example .env
# Edit .env and set a strong POSTGRES_PASSWORD and JWT_SECRET_KEY
docker compose up --build
```

- **Frontend:** `http://localhost:8501`
- **Backend API & Docs:** `http://localhost:8000/docs`
- **PostgreSQL:** `localhost:5432` (persisted in `postgres_data` Docker volume)

---

## Explicit Retraining Workflow

To rebuild offline artifacts on new/updated data:
```bash
.venv/Scripts/python.exe scripts/retrain.py
# Or reuse existing data/processed/ splits:
.venv/Scripts/python.exe scripts/retrain.py --skip-preprocess
```

---

## Known Limitations & Future Improvements

- **Item-CF cold items:** `16,260` movies have no train ratings and `Item-CF` indexes `19,574` movies with `≥20` ratings; cold items fall back to TF-IDF content similarity.
- **Matrix factorization deferred:** `TruncatedSVD` / `ALS` were intentionally skipped per scope simplicity; exploring lightweight implicit ALS is a natural next benchmark if higher recall on sparse users is needed.
- **Tag timestamp snapshot:** Tags were filtered per held-out `(user, movie)` pair; production retraining should snapshot all external metadata at a strict global cutoff.
- **Auth scope:** Standard stateless JWT tokens (no server-side revocation blacklist/refresh-token rotation).
