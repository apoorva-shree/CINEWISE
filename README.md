# CINEWISE — Movie Recommendation System

A full-stack movie recommendation platform built using **MovieLens 32M**, combining collaborative filtering, content-based filtering, and popularity-based recommendations to deliver personalized movie suggestions.

CINEWISE includes an offline ML training and evaluation pipeline, a FastAPI backend, and a Streamlit frontend.

## Features

- **Personalized Recommendations:** Combines item-based collaborative filtering with content-based recommendations.
- **Hybrid Recommendation Engine:** Uses an 85% collaborative filtering and 15% confidence-gated content weighting strategy.
- **Content-Based Filtering:** Uses TF-IDF representations of movie tags to identify similar movies.
- **Popularity Baselines:** Includes Bayesian popularity and most-rated recommendation strategies.
- **Live User Preferences:** Supports ratings, watchlists, and user interaction tracking.
- **Recommendation Insights:** Provides visibility into recommendation behavior and model performance.
- **REST API:** Backend endpoints for authentication, movies, recommendations, ratings, watchlists, and analytics.

## Tech Stack

| Area | Technologies |
|---|---|
| Language | Python 3.12+ |
| Data Processing | NumPy, Pandas, SciPy, PyArrow |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL, SQLAlchemy, Psycopg |
| Authentication | JWT, Argon2 password hashing |
| Frontend | Streamlit |
| Testing | Pytest, HTTPX |
| Visualization | Matplotlib, Plotly |

## Recommendation Models

CINEWISE implements and evaluates multiple recommendation strategies.

### 1. Popularity-Based Filtering

Provides non-personalized recommendations using movie popularity.

Includes:
- Most Rated
- Bayesian Weighted Rating

### 2. Content-Based Filtering

Uses TF-IDF vectorization on movie tags to represent movie content.

Cosine similarity identifies movies with similar tag profiles.

A confidence-gating mechanism prevents unreliable content recommendations from dominating the results.

### 3. Item-Based Collaborative Filtering

Uses user-item rating interactions to calculate movie similarities.

The model uses a sparse interaction matrix and shrunk cosine similarity to reduce the influence of weakly supported similarities.

### 4. Hybrid Recommendation System

Combines collaborative and content-based recommendations.

The current configuration uses:

- 85% Item-Based Collaborative Filtering
- 15% Confidence-Gated Content-Based Filtering

The hybrid system falls back to alternative recommendation strategies when personalized signals are insufficient.

## Dataset

CINEWISE uses the **MovieLens 32M dataset**.

| Dataset statistic | Value |
|---|---:|
| Ratings | 32,000,204 |
| Users | 200,948 |
| Rated movies | 84,432 |
| Total movie catalog | 87,585 |
| Tags | 2,000,072 |
| Catalog-only movies | 3,153 |
| Matrix sparsity | 99.8114% |

The dataset is processed into sparse matrices and structured Parquet files to support efficient model training and evaluation.

Dataset source: https://grouplens.org/datasets/movielens/32m/

## Model Evaluation

Models are evaluated using a chronological per-user 80/10/10 train-validation-test split.

Evaluation uses:
- 5,000 held-out test users
- Full-catalog ranking
- Top-10 recommendations
- Ratings of 4 or higher as relevant items
- Validation-based model selection

### Final Test Results

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|
| Bayesian Popularity | 0.0211 | 0.0345 | 0.0335 | 76 |
| Most Rated | 0.0301 | 0.0495 | 0.0477 | 150 |
| Confidence-Gated Content | 0.0199 | 0.0345 | 0.0332 | 982 |
| Item-Based CF | 0.0494 | 0.0837 | 0.0795 | 882 |
| **Hybrid** | **0.0510** | **0.0873** | **0.0818** | **908** |

The hybrid model achieves the strongest Precision@10, Recall@10, and NDCG@10 among the evaluated models.

*Coverage represents the number of distinct movies recommended across the evaluation users.*

## Project Structure

```text
CINEWISE/
│
├── app/
│   ├── backend/
│   │   ├── main.py
│   │   └── routes/
│   │       ├── analytics.py
│   │       ├── auth.py
│   │       ├── interactions.py
│   │       ├── movies.py
│   │       └── recommendations.py
│   │
│   └── frontend/
│       ├── client.py
│       ├── Home.py
│       └── pages/
│           ├── 1_Discover_Movies.py
│           ├── 2_Movie_Details.py
│           ├── 3_Watchlist_and_Ratings.py
│           └── 4_Recommendation_Insights.py
│
├── data/
│   ├── raw/
│   │   └── ml-32m/
│   └── processed/
│
├── models/
│   ├── item_cf.npz
│   ├── content_neighbors.npz
│   ├── popularity_count.joblib
│   ├── popularity_wr.joblib
│   └── hybrid_config.json
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── reports/
│   ├── eda_report.md
│   ├── model_comparison.md
│   └── final_evaluation.json
│
├── scripts/
│   ├── build_dataset.py
│   ├── evaluate_hybrid.py
│   ├── retrain.py
│   ├── run_eda.py
│   ├── seed_db.py
│   └── train_models.py
│
├── src/
│   └── cinewise/
│       ├── auth.py
│       ├── config.py
│       ├── data.py
│       ├── db.py
│       ├── evaluation.py
│       ├── features.py
│       ├── personalization.py
│       └── recommenders/
│
├── tests/
│   ├── test_api.py
│   ├── test_data_pipeline.py
│   ├── test_hybrid.py
│   └── test_recommenders.py
│
├── pyproject.toml
└── requirements.txt
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd CINEWISE
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using the environment variable names expected by the application.

Configure your database connection and authentication secrets before starting the backend.

### 5. Start the backend

```bash
uvicorn app.backend.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the frontend

In a separate terminal:

```bash
streamlit run app/frontend/Home.py
```

*The database must be configured and initialized before using database-backed features.*

## Training and Evaluation

To rebuild the processed dataset:

```bash
python scripts/build_dataset.py
```

To train the recommendation models:

```bash
python scripts/train_models.py
```

To evaluate the hybrid model:

```bash
python scripts/evaluate_hybrid.py
```

These commands assume the MovieLens data is available in the expected raw-data directory.

## Current Limitations and Future Scope

- Improve recommendations for users with very few ratings.
- Improve recommendations for catalog-only and newly added movies.
- Explore matrix factorization approaches such as ALS.
- Improve recommendation explanations and personalization.
- Add production deployment, monitoring, and model versioning.
- Improve authentication lifecycle management, including token revocation and refresh-token rotation.

## Project Objective

CINEWISE explores how different recommendation algorithms can be combined into a practical, full-stack application.

The project focuses on building, evaluating, and integrating recommendation models rather than relying on a single recommendation algorithm.